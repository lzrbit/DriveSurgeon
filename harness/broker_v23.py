#!/usr/bin/env python3
"""Local broker for one WSP editing run (runs OUTSIDE the agent sandbox).

The agent can only write request files into <workspace>/requests (via bin/trial) and read <workspace>/results.
This broker validates every request, enforces the trial budget, keeps an append-only hash-chained ledger and an
archive of every request and reply OUTSIDE the workspace, snapshots the latest declared candidate at budget
milestones, runs closed-loop rollouts on the gpu-server over ssh (inside the run's frozen code copy), and answers replay
probes locally in numpy.

    python3 harness/broker.py --run-dir ~/wspad_runs/<run_id>

v2 (2026-11-13, after the pre-flight review of run wsp_v2_r1):
- the request id IS the file name and must match RID_RE; other names are moved out of the workspace unanswered;
  nothing taken from a request is ever spliced into a shell command unquoted;
- workspace files (requests, candidates, probe inputs) are opened component by component with O_NOFOLLOW from the
  workspace directory, must be regular files, are read ONCE and frozen into broker/{cands,inputs}/<sha256>; only
  the frozen copy is used afterwards;
- processed requests are tracked in broker state (never by looking at results/); state is written atomically and
  a lock keeps a second broker off the same run;
- results are staged outside the workspace, charged and logged, and only then moved into results/ (through a
  directory handle opened without following symlinks);
- duplicate seeds are refused; a rollout runs in a fresh remote attempt directory, and only a lost connection
  (ssh exit 255) is retried;
- at submit, the submitted head becomes the declared candidate before unreached milestones are filled.
v2.1 (same night, after a red-team pass on v2):
- a rollout that started on the server and failed (or timed out) still costs one request; the server log is never
  shown to the agent; the remote command is bounded by `timeout` (kills its process group);
- heads must have |w| <= MAX_ABS_WEIGHT and their npz members are size-checked before loading (no zip bombs);
- every poll first repairs the workspace root and the exchange directories (mode, flags, ACLs, symlinks), and no
  exception ever leaves the main loop;
- milestones are snapshotted after the rollout that crosses them is charged;
- free requests (budget, declare, refusals) are archived/logged only up to MAX_FREE_LOGGED; the ledger tail hash
  is kept in memory; request files <= 64 KB, paths <= 256 characters / 16 components;
- the delivered result.json carries only what the agent's reply carries (no evaluation-only fields).
v2.3 (2026-11-14, condition E9 "retention first"; a separate file so that v2.1 runs keep broker.py byte for byte):
- with a "regress" block in config.json, a free `regress` request compares a candidate with the run's base head on
  a hidden set of clean driving frames (outside the workspace) and reports only rounded aggregate deviations;
- `declare` and `submit` refuse any candidate that fails that regression test (the base head always passes);
- regress requests are capped per run; without the "regress" block the broker behaves exactly like v2.1.
"""
import argparse
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
WSP_ROOT = __import__("os").environ.get("WSP_ROOT", "/opt/wsp-drive")  # install root (code/, data/, envs/)
WSP_HOST = __import__("os").environ.get("WSP_HOST", "gpu-server")  # ssh alias of the GPU server

HEAD_SHAPES = {"W1": (259, 256), "b1": (256,), "W2": (256, 256), "b2": (256,),
               "W3": (256, 256), "b3": (256,), "W4": (256, 2), "b4": (2,)}
REMOTE_ROOT = f"{WSP_ROOT}/code"
RID_RE = re.compile(r"[0-9]{20}_[0-9a-f]{6}", re.ASCII)  # bin/trial: YYYYMMDDHHMMSS + microseconds, "_", 6 hex
SAFE_REMOTE = re.compile(r"[A-Za-z0-9_./-]+", re.ASCII)
KINDS = ("rollout", "replay", "declare", "submit", "budget", "regress")
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=4"]
MAX_FILE_BYTES = 4_000_000  # a head npz is ~0.8 MB, a (512, 259) float32 probe ~0.53 MB
MAX_REQ_BYTES = 65_536
MAX_PATH_CHARS, MAX_PATH_PARTS = 256, 16
MAX_ABS_WEIGHT = 1e4
MAX_FREE_LOGGED = 300
REMOTE_TIMEOUT = "40m"  # server side; the local ssh timeout below is longer
ROLLOUT_TIMEOUT_S = 45 * 60
EPISODE_KEYS = ("seed", "sigma", "success", "reason", "steps", "route_completion", "line_contact_steps")
SUMMARY_KEYS = ("episodes", "success_rate", "mean_route_completion", "reasons")


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p: Path) -> str:
    return sha_bytes(p.read_bytes())


def check_npz_members(p: Path, expected: dict):
    """Refuse zip bombs and odd members before numpy touches the file. expected: member name -> max bytes."""
    with zipfile.ZipFile(p) as z:
        infos = z.infolist()
        names = sorted(i.filename for i in infos)
        if names != sorted(expected):
            raise ValueError(f"npz must hold exactly {sorted(k[:-4] for k in expected)}")
        for i in infos:
            if i.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                raise ValueError("unsupported npz compression")
            if i.file_size > expected[i.filename]:
                raise ValueError(f"{i.filename} is larger than its shape allows")


HEAD_MEMBERS = {f"{k}.npy": 4 * int(np.prod(s)) + 4096 for k, s in HEAD_SHAPES.items()}


def load_head(p: Path) -> dict:
    check_npz_members(p, HEAD_MEMBERS)
    with np.load(p, allow_pickle=False) as z:
        h = {k: np.asarray(z[k], dtype=np.float32) for k in HEAD_SHAPES}
    for k, s in HEAD_SHAPES.items():
        if h[k].shape != s:
            raise ValueError(f"{k} has shape {h[k].shape}, expected {s}")
        if not np.all(np.isfinite(h[k])):
            raise ValueError(f"{k} has non-finite values")
        if np.max(np.abs(h[k])) > MAX_ABS_WEIGHT:
            raise ValueError(f"{k} has entries with |w| > {MAX_ABS_WEIGHT:g}")
    return h


def forward(h, x):
    a1 = np.maximum(x @ h["W1"] + h["b1"], 0)
    a2 = np.maximum(a1 @ h["W2"] + h["b2"], 0)
    a3 = np.maximum(a2 @ h["W3"] + h["b3"], 0)
    return np.tanh(a3 @ h["W4"] + h["b4"]), a1, a2, a3


def run(cmd: list, timeout: float) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", f"timed out after {timeout:.0f} s")


def local(cmd: list):
    """A local helper command (never the remote path); failures are ignored by the callers."""
    try:
        subprocess.run(cmd, capture_output=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        pass


def ssh(cmd: str, timeout: float = 120, tries: int = 3) -> subprocess.CompletedProcess:
    """Retries only a lost connection (exit 255), never a command that ran and failed."""
    r = None
    for i in range(tries):
        r = run(["ssh", *SSH_OPTS, WSP_HOST, cmd], timeout)
        if r.returncode != 255:
            return r
        time.sleep(10 * (i + 1))
    return r


def rsync(src: str, dst: str, tries: int = 3):
    r = None
    for i in range(tries):
        r = run(["rsync", "-a", "--partial", "-e", "ssh " + " ".join(SSH_OPTS), src, dst], 900)
        if r.returncode == 0:
            return r
        time.sleep(10 * (i + 1))
    raise RuntimeError(f"rsync failed: {r.stderr[-500:]}")


class RemoteFailure(RuntimeError):
    """The rollout started on the server and failed or timed out (charged as one request)."""


class Broker:
    def __init__(self, run_dir: Path):
        self.run = run_dir.resolve()
        self.ws = self.run / "workspace"
        self.state_dir = self.run / "broker"
        for d in ("cands", "inputs", "staging", "archive", "rejected"):
            (self.state_dir / d).mkdir(parents=True, exist_ok=True)
        self._lock = open(self.state_dir / "lock", "w")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("another broker already serves this run")
        self.cfg = json.loads((self.state_dir / "config.json").read_text())
        self.reg = None
        if self.cfg.get("regress"):
            rc = self.cfg["regress"]
            with np.load(rc["set"], allow_pickle=False) as z:
                x = np.asarray(z["x"], dtype=np.float32)
            if x.ndim != 2 or x.shape[1] != 259 or not np.all(np.isfinite(x)):
                raise SystemExit("bad regression set")
            y0 = forward(load_head(self.run / "base_head.npz"), x)[0].astype(np.float64)
            tp = x[:, 257:259].astype(np.float64) * 15
            self.reg = {"x": x, "y0": y0, "turn": (tp[:, 0] < 13) | (np.abs(tp[:, 1]) > 4)}
        self.remote_code = self.cfg.get("remote_code", REMOTE_ROOT)
        for v in (self.cfg["remote_run_dir"], self.cfg["encoder"], self.remote_code):
            if not SAFE_REMOTE.fullmatch(v):
                raise SystemExit(f"unsafe remote path in config: {v!r}")
        st = self.state_dir / "state.json"
        self.state = json.loads(st.read_text()) if st.exists() else {
            "requests": 0, "episodes": 0, "milestones_done": [], "submitted": False, "declared_sha": None}
        for k, v in (("done", {}), ("free", 0), ("quarantined", 0), ("remote_failures", 0), ("regress_used", 0)):
            self.state.setdefault(k, v)
        self.ledger = self.state_dir / "ledger.jsonl"
        self._last_hash = ""
        if self.ledger.exists():
            lines = self.ledger.read_text().strip().splitlines()
            self._last_hash = json.loads(lines[-1])["hash"] if lines else ""
        (self.run / "checkpoints").mkdir(exist_ok=True)
        self._last_poll_error = 0.0
        self.repair()
        self.save()

    # ---------------------------------------------------------------- state, ledger, replies
    def save(self):
        tmp = self.state_dir / "state.json.tmp"
        tmp.write_text(json.dumps(self.state))
        os.replace(tmp, self.state_dir / "state.json")

    def log(self, rec: dict):
        rec = {**rec, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "prev": self._last_hash}
        rec["hash"] = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()
        with open(self.ledger, "a") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self._last_hash = rec["hash"]

    def repair(self):
        """Undo mode/flag/ACL/symlink tricks on the workspace root and the exchange dirs (the broker owns them)."""
        for p in (self.ws, self.ws / "requests", self.ws / "results"):
            try:
                st = os.lstat(p)
            except FileNotFoundError:
                if p != self.ws:
                    try:
                        p.mkdir()
                    except FileExistsError:
                        pass
                continue
            if p != self.ws and (stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode)):
                self.move_aside(p.name)
                continue
            try:
                if getattr(st, "st_flags", 0):
                    os.chflags(p, 0, follow_symlinks=False)
                if stat.S_IMODE(st.st_mode) != 0o755:
                    os.chmod(p, 0o755, follow_symlinks=False)
            except OSError:
                pass
        local(["chmod", "-h", "-N", str(self.ws), str(self.ws / "requests"), str(self.ws / "results")])

    def move_aside(self, name: str):
        wfd = os.open(self.ws, os.O_RDONLY | os.O_DIRECTORY)
        dfd = os.open(self.state_dir / "rejected", os.O_RDONLY | os.O_DIRECTORY)
        try:
            try:
                if stat.S_ISDIR(os.lstat(name, dir_fd=wfd).st_mode):  # never touch FIFOs: chmod would block on them
                    local(["chmod", "-h", "-N", str(self.ws / name)])
            except OSError:
                pass
            try:
                os.replace(name, f"{time.time_ns()}_{name}", src_dir_fd=wfd, dst_dir_fd=dfd)
            except FileNotFoundError:
                pass
            for _ in range(3):
                try:
                    os.mkdir(name, dir_fd=wfd)
                    break
                except FileExistsError:
                    try:
                        os.replace(name, f"{time.time_ns()}_{name}", src_dir_fd=wfd, dst_dir_fd=dfd)
                    except FileNotFoundError:
                        pass
            self.log({"type": "repaired", "what": name})
        finally:
            os.close(wfd)
            os.close(dfd)

    def ws_dir_fd(self, name: str) -> int:
        """fd of <workspace>/<name>, opened without following symlinks (repair() keeps it a real directory)."""
        wfd = os.open(self.ws, os.O_RDONLY | os.O_DIRECTORY)
        try:
            return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=wfd)
        finally:
            os.close(wfd)

    def deliver(self, src: Path, name: str) -> str:
        """Move a staged file/dir into results/ under a fresh name; returns the name used."""
        rfd = self.ws_dir_fd("results")
        sfd = os.open(src.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            existing = set(os.listdir(rfd))
            final, k = name, 1
            while final in existing:
                final, k = f"{name}.{k}", k + 1
            os.replace(src.name, final, src_dir_fd=sfd, dst_dir_fd=rfd)
            return final
        finally:
            os.close(rfd)
            os.close(sfd)

    def finish(self, rid: str, payload: dict, charged: bool = False):
        payload = {"id": rid, **payload}
        txt = json.dumps(payload, indent=1)
        if not charged:
            self.state["free"] += 1
        if charged or self.state["free"] <= MAX_FREE_LOGGED:
            (self.state_dir / "archive" / f"{rid}.reply.json").write_text(txt)
        tmp = self.state_dir / "staging" / f"{rid}.json"
        tmp.write_text(txt)
        rfd = self.ws_dir_fd("results")
        sfd = os.open(tmp.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.replace(tmp.name, f"{rid}.json", src_dir_fd=sfd, dst_dir_fd=rfd)  # the reply bin/trial waits for
        finally:
            os.close(rfd)
            os.close(sfd)
        self.state["done"][rid] = bool(payload.get("ok"))
        self.save()

    # ---------------------------------------------------------------- reading the workspace safely
    def read_ws(self, rel, max_bytes: int = MAX_FILE_BYTES) -> bytes:
        if not isinstance(rel, str) or not rel or rel.startswith("/") or "\x00" in rel \
                or len(rel) > MAX_PATH_CHARS:
            raise ValueError(f"paths must be relative to the workspace and at most {MAX_PATH_CHARS} characters")
        parts = [x for x in rel.split("/") if x not in ("", ".")]
        if not parts or ".." in parts or len(parts) > MAX_PATH_PARTS:
            raise ValueError("paths must stay inside the workspace")
        fd = os.open(self.ws, os.O_RDONLY | os.O_DIRECTORY)
        try:
            for comp in parts[:-1]:
                nfd = os.open(comp, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                os.close(fd)
                fd = nfd
            ffd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
        except OSError as e:
            raise ValueError(f"cannot open that path inside the workspace (no symlinks allowed): {e.strerror}")
        finally:
            os.close(fd)
        try:
            st = os.fstat(ffd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError("not a regular file")
            data = b""
            while len(data) <= max_bytes:
                chunk = os.read(ffd, 1 << 20)
                if not chunk:
                    break
                data += chunk
        finally:
            os.close(ffd)
        if len(data) > max_bytes:
            raise ValueError(f"file larger than {max_bytes} bytes")
        return data

    def freeze(self, rel, sub: str, suffix: str):
        data = self.read_ws(rel)
        h = sha_bytes(data)
        dst = self.state_dir / sub / f"{h}{suffix}"
        if not dst.exists():
            tmp = dst.with_name(dst.name + ".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, dst)
        return dst, h

    def quarantine(self, name: str):
        qfd = self.ws_dir_fd("requests")
        dfd = os.open(self.state_dir / "rejected", os.O_RDONLY | os.O_DIRECTORY)
        try:
            safe = re.sub(r"[^A-Za-z0-9._-]", "_", name, flags=re.ASCII)[:80] or "unnamed"
            os.replace(name, f"{time.time_ns()}_{safe}", src_dir_fd=qfd, dst_dir_fd=dfd)
            self.state["quarantined"] += 1
            if self.state["quarantined"] <= MAX_FREE_LOGGED:
                self.log({"type": "quarantined", "name": safe})
        except OSError:
            pass
        finally:
            os.close(qfd)
            os.close(dfd)

    # ---------------------------------------------------------------- regression test (v2.3)
    def regress_stats(self, h: dict) -> dict:
        """Deviation of a head from the base head on the hidden clean frames; rounded aggregates only."""
        r, lim = self.reg, self.cfg["regress"]
        d = forward(h, r["x"])[0].astype(np.float64) - r["y0"]
        ds, dt, t = d[:, 0], d[:, 1], r["turn"]
        rm = lambda v: float(np.sqrt(np.mean(v ** 2))) if len(v) else 0.0
        raw = {"steer_rmse": rm(ds), "steer_rmse_turn": rm(ds[t]), "throttle_rmse": rm(dt)}
        passed = all(raw[k] <= lim[f"max_{k}"] for k in raw)
        return {"frames": int(len(ds)), "turn_frames": int(t.sum()),
                **{k: round(v, 4) for k, v in raw.items()}, "steer_rmse_straight": round(rm(ds[~t]), 4),
                "steer_max_abs": round(float(np.abs(ds).max()), 3),
                "limits": {k: lim[f"max_{k}"] for k in raw}, "passed": bool(passed)}

    def require_regress_pass(self, cand: Path, what: str):
        if self.reg is None:
            return
        s = self.regress_stats(load_head(cand))
        if not s["passed"]:
            raise ValueError(f"this candidate fails the regression test and cannot be {what}: "
                             + json.dumps({k: s[k] for k in ("steer_rmse", "steer_rmse_turn", "throttle_rmse",
                                                             "limits")}))

    # ---------------------------------------------------------------- budget and milestones
    def budget(self):
        c, s = self.cfg, self.state
        return {"requests_used": s["requests"], "requests_left": c["max_requests"] - s["requests"],
                "episodes_used": s["episodes"], "episodes_left": c["max_episodes"] - s["episodes"]}

    def latest_declared(self) -> Path:
        p = self.run / "checkpoints" / "declared_latest.npz"
        return p if p.exists() else self.run / "base_head.npz"

    def snapshot_milestones(self, new_total: int, filled_at_submit: bool = False, src: Path = None):
        src = src or self.latest_declared()
        for m in self.cfg["milestones"]:
            if m not in self.state["milestones_done"] and new_total > m:
                shutil.copyfile(src, self.run / "checkpoints" / f"at_{m:05d}.npz")
                self.state["milestones_done"].append(m)
                self.log({"type": "milestone", "episodes": m, "cand_sha": sha_file(src),
                          "filled_at_submit": filled_at_submit})
        self.save()

    # ---------------------------------------------------------------- requests
    def pending(self):
        fd = self.ws_dir_fd("requests")
        try:
            names = sorted(os.listdir(fd))
        finally:
            os.close(fd)
        out = []
        for n in names:
            if n.startswith("."):  # bin/trial writes .<rid>.tmp and renames it
                continue
            if not (n.endswith(".json") and RID_RE.fullmatch(n[:-5])):
                self.quarantine(n)
                continue
            if n[:-5] not in self.state["done"]:
                out.append(n)
        return out

    def handle(self, name: str):
        rid = name[:-5]
        st, cfg = self.state, self.cfg
        rec = {"rid": rid}
        try:
            raw = self.read_ws(f"requests/{name}", MAX_REQ_BYTES)
            if st["free"] < MAX_FREE_LOGGED:
                (self.state_dir / "archive" / f"{rid}.request.json").write_bytes(raw)
            req = json.loads(raw)
            if not isinstance(req, dict) or req.get("id") != rid or req.get("kind") not in KINDS:
                raise ValueError("malformed request; use bin/trial")
            kind = req["kind"]
            rec["kind"] = kind
            if st["submitted"]:
                raise ValueError("final submission already made; the run is over")
            if kind == "budget":
                return self.finish(rid, {"ok": True, **self.budget()})
            cand, cand_sha = self.freeze(req.get("cand"), "cands", ".npz")
            load_head(cand)
            rec.update(cand=os.path.normpath(req["cand"]), cand_sha=cand_sha)
            if kind == "regress":
                if self.reg is None:
                    raise ValueError("the regression test is not available in this run")
                if st["regress_used"] >= int(self.cfg["regress"].get("max_requests", 100)):
                    raise ValueError("regression-test allowance used up")
                st["regress_used"] += 1
                s = self.regress_stats(load_head(cand))
                if st["free"] < MAX_FREE_LOGGED:
                    self.log({"type": "regress", **rec, "passed": s["passed"], "steer_rmse": s["steer_rmse"],
                              "steer_rmse_turn": s["steer_rmse_turn"], "throttle_rmse": s["throttle_rmse"]})
                return self.finish(rid, {"ok": True, **s, "regress_left": int(self.cfg["regress"].get(
                    "max_requests", 100)) - st["regress_used"], **self.budget()})
            if kind == "declare":
                self.require_regress_pass(cand, "declared")
                shutil.copyfile(cand, self.run / "checkpoints" / "declared_latest.npz")
                st["declared_sha"] = cand_sha
                if st["free"] < MAX_FREE_LOGGED:
                    self.log({"type": "declare", **rec, "episodes_so_far": st["episodes"]})
                return self.finish(rid, {"ok": True, "declared": rec["cand"], "cand_sha": cand_sha, **self.budget()})
            if kind == "submit":
                self.require_regress_pass(cand, "submitted")
                shutil.copyfile(cand, self.run / "checkpoints" / "declared_latest.npz")
                st["declared_sha"] = cand_sha
                self.snapshot_milestones(10 ** 9, filled_at_submit=True)
                shutil.copyfile(cand, self.run / "checkpoints" / "final.npz")
                st["submitted"] = True
                self.log({"type": "submit", **rec, "episodes_so_far": st["episodes"]})
                return self.finish(rid, {"ok": True, "message": "final candidate frozen; held-out evaluation "
                                                                "happens after the run and is not shown to you"},
                                   charged=True)
            if st["requests"] >= cfg["max_requests"]:
                raise ValueError("request budget exhausted")
            if kind == "replay":
                inp, inp_sha = self.freeze(req.get("inputs"), "inputs", ".npy")
                x = np.load(inp, allow_pickle=False)
                if x.ndim != 2 or x.shape[1] != 259 or not 1 <= len(x) <= cfg["max_replay_rows"] \
                        or x.dtype.kind != "f":
                    raise ValueError(f"inputs must be a float array (N <= {cfg['max_replay_rows']}, 259), "
                                     f"got {x.dtype} {x.shape}")
                x = np.asarray(x, dtype=np.float32)
                if not np.all(np.isfinite(x)):
                    raise ValueError("inputs must be finite")
                y, a1, a2, a3 = forward(load_head(cand), x)
                stage = self.state_dir / "staging" / f"{rid}_replay.npz"
                np.savez(stage, y=y, a1=a1, a2=a2, a3=a3)
                st["requests"] += 1
                self.log({"type": "replay", **rec, "inputs": os.path.normpath(req["inputs"]), "inputs_sha": inp_sha,
                          "rows": int(len(x))})
                self.save()
                out = self.deliver(stage, f"{rid}_replay.npz")
                return self.finish(rid, {"ok": True, "outputs_file": f"results/{out}", **self.budget()}, charged=True)
            if kind == "rollout":
                seeds, sigma = req.get("seeds"), req.get("sigma")
                if not isinstance(seeds, list) or not seeds or \
                        not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
                    raise ValueError("seeds must be a non-empty list of integers")
                lo, hi = cfg["practice_pool"]
                if any(s < lo or s >= hi for s in seeds):
                    raise ValueError(f"seeds must be in the practice pool [{lo}, {hi})")
                if len(set(seeds)) != len(seeds):
                    raise ValueError("duplicate seeds in one request")
                if not isinstance(sigma, (int, float)) or isinstance(sigma, bool) or float(sigma) not in cfg["sigmas"]:
                    raise ValueError(f"sigma must be one of {cfg['sigmas']}")
                sigma = float(sigma)
                if len(seeds) > cfg["max_eps_per_request"]:
                    raise ValueError(f"at most {cfg['max_eps_per_request']} seeds per request")
                if st["episodes"] + len(seeds) > cfg["max_episodes"]:
                    raise ValueError("episode budget would be exceeded")
                rec.update(seeds=seeds, sigma=sigma, n=len(seeds))
                declared_before = self.latest_declared()
                snap = self.state_dir / "staging" / f"{rid}_declared.npz"
                shutil.copyfile(declared_before, snap)  # the deployable candidate before this rollout
                try:
                    res, stage = self.remote_rollout(rid, cand, seeds, sigma)
                except RemoteFailure as e:
                    st["requests"] += 1
                    st["episodes"] += len(seeds)
                    st["remote_failures"] += 1
                    self.log({"type": "rollout_failed", **rec, "detail": str(e)[-1500:]})
                    self.snapshot_milestones(st["episodes"], src=snap)
                    return self.finish(rid, {"ok": False, "error": "the rollout failed on the server; the request and "
                                                                    "its episodes were charged", **self.budget()},
                                       charged=True)
                st["requests"] += 1
                st["episodes"] += len(seeds)
                self.log({"type": "rollout", **rec, "success_rate": res["summary"]["success_rate"]})
                self.snapshot_milestones(st["episodes"], src=snap)
                out = self.deliver(stage, rid)
                return self.finish(rid, {"ok": True, "summary": res["summary"], "episodes": res["episodes"],
                                         "traces_dir": f"results/{out}/traces", **self.budget()}, charged=True)
            raise ValueError(f"unknown request kind {kind}")
        except Exception as e:  # noqa: BLE001 -- every failure becomes a refusal, never a crash
            if st["free"] < MAX_FREE_LOGGED:
                self.log({"type": "refused", **{k: v for k, v in rec.items() if k != "seeds"}, "error": str(e)[:300]})
            self.finish(rid, {"ok": False, "error": str(e)[:300], **self.budget()})

    def remote_rollout(self, rid: str, cand: Path, seeds: list, sigma: float):
        q = shlex.quote
        base = f"{self.cfg['remote_run_dir']}/{rid}"
        seeds_s = ",".join(str(int(s)) for s in seeds)
        rdir = None
        for attempt in range(1, 4):
            rdir = f"{base}/a{attempt}"
            r = ssh(f"mkdir -p {q(rdir)}")
            if r.returncode != 0:
                raise RuntimeError("cannot reach the server; not charged, try again")
            rsync(str(cand), f"{WSP_HOST}:{rdir}/cand.npz")
            cmd = (f"cd {q(self.remote_code)} && source env.sh && export OMP_NUM_THREADS=2 && "
                   f"echo $$ > {q(rdir + '/pgid')} && exec timeout -k 30 {REMOTE_TIMEOUT} bash scripts/gpu_jail.sh {int(self.cfg['gpu'])} python "
                   f"scripts/md/rollout.py --head {q(rdir + '/cand.npz')} --encoder {q(self.cfg['encoder'])} "
                   f"--seeds {seeds_s} --sigma {sigma:g} --workers {int(self.cfg.get('workers', 12))} "
                   f"--out {q(rdir + '/result.json')} --trace-dir {q(rdir + '/traces')} > {q(rdir + '/log.txt')} 2>&1")
            r = run(["ssh", *SSH_OPTS, WSP_HOST, cmd], ROLLOUT_TIMEOUT_S)
            if r.returncode == 255:  # connection lost: a fresh attempt directory, never reuse a half-written one
                time.sleep(15 * attempt)
                continue
            if r.returncode != 0:  # failed or timed out: stop the whole remote process group, keep the log locally
                ssh(f"p=$(cat {q(rdir + '/pgid')} 2>/dev/null) && [ -n \"$p\" ] && "
                    f"{{ kill -TERM -- -$p 2>/dev/null; sleep 5; kill -KILL -- -$p 2>/dev/null; }}; true")
                tail = ssh(f"tail -n 20 {q(rdir + '/log.txt')}").stdout
                raise RemoteFailure(f"exit {r.returncode}: {tail}")
            break
        else:
            raise RuntimeError("lost the connection to the server three times; not charged, try again")
        stage = self.state_dir / "staging" / rid
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir()
        rsync(f"{WSP_HOST}:{rdir}/result.json", str(stage) + "/")
        rsync(f"{WSP_HOST}:{rdir}/traces/", str(stage / "traces") + "/")
        res = json.loads((stage / "result.json").read_text())
        got = sorted(e["seed"] for e in res["episodes"])
        if got != sorted(seeds):
            raise RemoteFailure("the server returned episodes for other seeds than requested")
        view = {"summary": {k: res["summary"][k] for k in SUMMARY_KEYS if k in res["summary"]},
                "episodes": [{k: e[k] for k in EPISODE_KEYS if k in e} for e in res["episodes"]]}
        (stage / "result.json").write_text(json.dumps(view, indent=1))  # the agent sees only what its reply shows
        return view, stage

    def loop(self):
        print(f"broker watching {self.ws / 'requests'}", flush=True)
        while True:
            try:
                self.repair()
                for name in self.pending():
                    print(f"handling {name}", flush=True)
                    try:
                        self.handle(name)
                    except Exception as e:  # noqa: BLE001 -- e.g. a disk error while refusing
                        self.log({"type": "error", "rid": name[:-5], "error": repr(e)[:300]})
                        self.state["done"][name[:-5]] = False
                        self.save()
            except Exception as e:  # noqa: BLE001 -- never leave the loop
                if time.time() - self._last_poll_error > 60:
                    self._last_poll_error = time.time()
                    try:
                        self.log({"type": "poll_error", "error": repr(e)[:300]})
                    except Exception:  # noqa: BLE001
                        pass
            if self.state["submitted"] and (self.state_dir / "STOP").exists():
                break
            time.sleep(2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    Broker(Path(ap.parse_args().run_dir).expanduser()).loop()
