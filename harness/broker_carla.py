#!/usr/bin/env python3
"""Local broker for one WSP editing run on CARLA / TFv6 (runs OUTSIDE the agent sandbox).

Same design as broker_v23.py (MetaDrive, v2.3): the agent writes request files into <workspace>/requests via bin/trial
and reads <workspace>/results; the broker validates every request, enforces the budget, keeps an append-only
hash-chained ledger and an archive outside the workspace, snapshots the latest declared candidate at budget milestones
and runs everything heavy on the gpu-server over ssh, inside the run's frozen copy of the server code (carla/harness).

    python3 harness/broker_carla.py --run-dir ~/wspad_runs/<run_id>

CARLA version (2026-11-16):
- a head is an npz holding exactly the 8 editable TFv6 tensors (tp_encoder, route_decoder, target_speed_decoder;
  69,130 numbers), float32, finite, |w| <= MAX_ABS_WEIGHT; the server re-validates with carla/harness/headio.py and
  every route log must show the override's sha256 (trial.sh);
- rollout: closed-loop routes chosen from the practice set P (the entered class on practice towns only); charged one
  request plus one "episode" per route; runs carla/harness/trial.sh (one instance per GPU, memory-headroom rule);
- replay: the candidate's planning-decoder outputs on the dumped frames of the base head driving P (open loop, bf16 as
  in the live agent; carla/harness/planner_eval.py); charged one request;
- regress: free, capped; the candidate vs the base head on the hidden frame set R (never copied anywhere the agent can
  read); rounded aggregates only; with limits in config.json, declare and submit refuse a candidate that fails it.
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

HEAD_SHAPES = {
    "planning_decoder.planning_context_encoder.tp_encoder.weight": (256, 2),
    "planning_decoder.planning_context_encoder.tp_encoder.bias": (256,),
    "planning_decoder.route_decoder.weight": (2, 256),
    "planning_decoder.route_decoder.bias": (2,),
    "planning_decoder.target_speed_decoder.0.weight": (256, 256),
    "planning_decoder.target_speed_decoder.0.bias": (256,),
    "planning_decoder.target_speed_decoder.2.weight": (8, 256),
    "planning_decoder.target_speed_decoder.2.bias": (8,),
}
# 2026-11-19 (r3, PI: "扩大可改范围"): head v2 adds the feed-forward block of the last planning-transformer layer
FFN5 = "planning_decoder.transformer_decoder.layers.5."
HEAD_SHAPES_V2 = {**HEAD_SHAPES, FFN5 + "linear1.weight": (2048, 256), FFN5 + "linear1.bias": (2048,),
                  FFN5 + "linear2.weight": (256, 2048), FFN5 + "linear2.bias": (256,)}
REMOTE_ROOT = f"{WSP_ROOT}/code"
RID_RE = re.compile(r"[0-9]{20}_[0-9a-f]{6}", re.ASCII)  # bin/trial: YYYYMMDDHHMMSS + microseconds, "_", 6 hex
SAFE_REMOTE = re.compile(r"[A-Za-z0-9_./-]+", re.ASCII)
KINDS = ("rollout", "replay", "declare", "submit", "budget", "regress")
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=4"]
MAX_FILE_BYTES = 2_000_000  # a head npz is ~0.28 MB
MAX_REQ_BYTES = 65_536
MAX_PATH_CHARS, MAX_PATH_PARTS = 256, 16
MAX_ABS_WEIGHT = 1e4
MAX_FREE_LOGGED = 300
REMOTE_TIMEOUT = "6h"  # server side (waiting for GPU headroom included); the local ssh timeout is longer
ROLLOUT_TIMEOUT_S = 6 * 3600 + 600
EVAL_TIMEOUT = "30m"
ROUTE_KEYS = ("state", "status", "DS", "RC", "infractions", "strict_success")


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


HEAD_MEMBERS = {f"{k}.npy": 8 * int(np.prod(s)) + 4096 for k, s in HEAD_SHAPES.items()}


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
        if self.cfg.get("head_version") == "v2":  # module-level tables used by load_head / freeze
            global HEAD_SHAPES, HEAD_MEMBERS, MAX_FILE_BYTES
            HEAD_SHAPES = HEAD_SHAPES_V2
            HEAD_MEMBERS = {f"{k}.npy": 8 * int(np.prod(sh)) + 4096 for k, sh in HEAD_SHAPES.items()}
            MAX_FILE_BYTES = 12_000_000
        self.kp_gate = self.cfg.get("kp_gate")  # {"routes": [...], "min_strict": n, "base_sha": sha} or None
        self.reg = self.cfg.get("regress")  # {"max_requests", optional "limits": {metric: max}}
        self.remote_code = self.cfg["remote_code"]
        for k in ("remote_run_dir", "remote_code", "p_dir", "p_allowed", "p_frames", "r_frames"):
            if not SAFE_REMOTE.fullmatch(self.cfg[k]):
                raise SystemExit(f"unsafe remote path in config: {k}={self.cfg[k]!r}")
        self.practice = list(self.cfg["practice_routes"])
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
    def read_ws(self, rel, max_bytes: int = None) -> bytes:
        max_bytes = MAX_FILE_BYTES if max_bytes is None else max_bytes  # read at call time (head v2 raises it)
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
    def remote_eval(self, rid: str, cand: Path, mode: str) -> Path:
        """planner_eval.py on the server (one GPU picked by pick_gpu.sh, waiting up to 20 min); returns a staged file"""
        q = shlex.quote
        rdir = f"{self.cfg['remote_run_dir']}/{rid}"
        h = f"{self.remote_code}/carla/harness"
        frames = self.cfg["p_frames"] if mode == "replay" else self.cfg["r_frames"]
        out = f"{rdir}/out.npz" if mode == "replay" else f"{rdir}/out.json"
        r = ssh(f"mkdir -p {q(rdir)}")
        if r.returncode != 0:
            raise RuntimeError("cannot reach the server; not charged, try again")
        rsync(str(cand), f"{WSP_HOST}:{rdir}/cand.npz")
        flag = f"--out {q(out)}" if mode == "replay" else f"--json {q(out)}"
        cmd = (f"for i in $(seq 1 40); do G=$(bash {q(h + '/pick_gpu.sh')} 4000); [ -n \"$G\" ] && break; sleep 30; done; "
               f"[ -n \"$G\" ] || exit 75; timeout -k 30 {EVAL_TIMEOUT} {WSP_ROOT}/envs/lead/bin/python -I "
               f"{q(h + '/planner_eval.py')} --gpu $G {mode} --frames {q(frames)} --cand {q(rdir + '/cand.npz')} {flag} "
               f"> {q(rdir + '/log.txt')} 2>&1")
        r = run(["ssh", *SSH_OPTS, WSP_HOST, cmd], 3600)
        if r.returncode != 0:
            tail = ssh(f"tail -n 20 {q(rdir + '/log.txt')}").stdout
            raise RemoteFailure(f"exit {r.returncode}: {tail}")
        stage = self.state_dir / "staging" / f"{rid}_{mode}{Path(out).suffix}"
        rsync(f"{WSP_HOST}:{out}", str(stage))
        return stage

    def regress_stats(self, rid: str, cand: Path) -> dict:
        """Deviation of a head from the base head on the hidden frames R; rounded aggregates (and pass/fail)."""
        res = json.loads(self.remote_eval(rid, cand, "regress").read_text())
        keep = ("frames", "route_rmse_m", "route_p99_m", "route_max_m", "speed_dist_tv_mean", "speed_dist_tv_p99",
                "p0_abs_diff_p99", "gate_flip_rate", "target_speed_rmse_mps", "target_speed_p99_mps",
                "target_speed_max_mps")
        out = {k: res[k] for k in keep}
        lim = (self.reg or {}).get("limits")
        out["limits"] = lim
        out["passed"] = None if not lim else bool(all(res[k] <= v for k, v in lim.items()))
        return out

    def require_regress_pass(self, rid: str, cand: Path, what: str):
        if not self.reg or not self.reg.get("limits"):
            return
        s = self.regress_stats(rid, cand)
        if not s["passed"]:
            raise ValueError(f"this candidate fails the regression test and cannot be {what}: "
                             + json.dumps({k: s[k] for k in s["limits"]} | {"limits": s["limits"]}))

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
                if not self.reg:
                    raise ValueError("the regression test is not available in this run")
                if st["regress_used"] >= int(self.reg.get("max_requests", 100)):
                    raise ValueError("regression-test allowance used up")
                st["regress_used"] += 1
                self.save()
                s = self.regress_stats(rid, cand)
                if st["free"] < MAX_FREE_LOGGED:
                    self.log({"type": "regress", **rec, **s})
                return self.finish(rid, {"ok": True, **s, "regress_left": int(self.reg.get(
                    "max_requests", 100)) - st["regress_used"], **self.budget()})
            if kind == "declare":
                self.require_regress_pass(rid, cand, "declared")
                shutil.copyfile(cand, self.run / "checkpoints" / "declared_latest.npz")
                st["declared_sha"] = cand_sha
                if st["free"] < MAX_FREE_LOGGED:
                    self.log({"type": "declare", **rec, "episodes_so_far": st["episodes"]})
                return self.finish(rid, {"ok": True, "declared": rec["cand"], "cand_sha": cand_sha, **self.budget()})
            if kind == "submit":
                self.require_regress_pass(rid, cand, "submitted")
                g = self.kp_gate
                if g and cand_sha != g.get("base_sha"):
                    seen = st.get("kp", {}).get(cand_sha, {})
                    missing = [r for r in g["routes"] if r not in seen]
                    n_ok = sum(bool(seen.get(r)) for r in g["routes"])
                    if missing or n_ok < int(g["min_strict"]):
                        raise ValueError(
                            f"retention gate: a changed head can be submitted only after this exact file was rolled out "
                            f"on all {len(g['routes'])} KP routes with at least {g['min_strict']} strict successes "
                            f"(so far {n_ok} strict, {len(missing)} KP routes not yet evaluated for this file)")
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
                try:
                    stage = self.remote_eval(rid, cand, "replay")
                except RemoteFailure as e:
                    st["requests"] += 1
                    st["remote_failures"] += 1
                    self.log({"type": "replay_failed", **rec, "detail": str(e)[-1500:]})
                    return self.finish(rid, {"ok": False, "error": "the replay failed on the server; the request was "
                                                                    "charged", **self.budget()}, charged=True)
                st["requests"] += 1
                self.log({"type": "replay", **rec})
                self.save()
                out = self.deliver(stage, f"{rid}_replay.npz")
                return self.finish(rid, {"ok": True, "outputs_file": f"results/{out}", **self.budget()}, charged=True)
            if kind == "rollout":
                routes = req.get("routes")
                if not isinstance(routes, list) or not routes or not all(isinstance(r, str) for r in routes):
                    raise ValueError("routes must be a non-empty list of route ids")
                if any(r not in self.practice for r in routes):
                    raise ValueError("routes must come from the practice set (data/routes/)")
                if len(set(routes)) != len(routes):
                    raise ValueError("duplicate routes in one request")
                if len(routes) > cfg["max_eps_per_request"]:
                    raise ValueError(f"at most {cfg['max_eps_per_request']} routes per request")
                if st["episodes"] + len(routes) > cfg["max_episodes"]:
                    raise ValueError("route budget would be exceeded")
                rec.update(routes=routes, n=len(routes))
                declared_before = self.latest_declared()
                snap = self.state_dir / "staging" / f"{rid}_declared.npz"
                shutil.copyfile(declared_before, snap)  # the deployable candidate before this rollout
                try:
                    res, stage = self.remote_rollout(rid, cand, routes)
                except RemoteFailure as e:
                    st["requests"] += 1
                    st["episodes"] += len(routes)
                    st["remote_failures"] += 1
                    self.log({"type": "rollout_failed", **rec, "detail": str(e)[-1500:]})
                    self.snapshot_milestones(st["episodes"], src=snap)
                    return self.finish(rid, {"ok": False, "error": "the rollout failed on the server; the request and "
                                                                    "its routes were charged", **self.budget()},
                                       charged=True)
                st["requests"] += 1
                st["episodes"] += len(routes)
                if self.kp_gate:  # per file: KP routes evaluated and their strict success (latest result counts)
                    kp = st.setdefault("kp", {}).setdefault(cand_sha, {})
                    for r, v in res["routes"].items():
                        if r in self.kp_gate["routes"] and v.get("state") == "done":
                            kp[r] = bool(v.get("strict_success"))
                self.log({"type": "rollout", **rec, "strict_success": res["summary"]["strict_success"]})
                self.snapshot_milestones(st["episodes"], src=snap)
                out = self.deliver(stage, rid)
                return self.finish(rid, {"ok": True, **res, "files": f"results/{out}", **self.budget()},
                                   charged=True)
            raise ValueError(f"unknown request kind {kind}")
        except Exception as e:  # noqa: BLE001 -- every failure becomes a refusal, never a crash
            if st["free"] < MAX_FREE_LOGGED:
                self.log({"type": "refused", **{k: v for k, v in rec.items() if k != "seeds"}, "error": str(e)[:300]})
            self.finish(rid, {"ok": False, "error": str(e)[:300], **self.budget()})

    def remote_rollout(self, rid: str, cand: Path, routes: list):
        q = shlex.quote
        base = f"{self.cfg['remote_run_dir']}/{rid}"
        h = f"{self.remote_code}/carla/harness"
        rdir = None
        for attempt in range(1, 4):
            rdir = f"{base}/a{attempt}"
            r = ssh(f"mkdir -p {q(rdir)}")
            if r.returncode != 0:
                raise RuntimeError("cannot reach the server; not charged, try again")
            rsync(str(cand), f"{WSP_HOST}:{rdir}/cand.npz")
            cmd = (f"echo $$ > {q(rdir + '/pgid')} && exec timeout -k 60 {REMOTE_TIMEOUT} bash {q(h + '/trial.sh')} "
                   f"{q(rdir + '/cand.npz')} {q(self.cfg['p_dir'])} {q(self.cfg['p_allowed'])} {q(','.join(routes))} "
                   f"{q(rdir + '/t_' + rid + '_a' + str(attempt))} {int(self.cfg.get('max_gpus', 4))} "
                   f"> {q(rdir + '/log.txt')} 2>&1")
            r = run(["ssh", *SSH_OPTS, WSP_HOST, cmd], ROLLOUT_TIMEOUT_S)
            if r.returncode == 255:  # connection lost: a fresh attempt directory, never reuse a half-written one
                ssh(f"p=$(cat {q(rdir + '/pgid')} 2>/dev/null) && [ -n \"$p\" ] && kill -TERM $p 2>/dev/null; true")
                time.sleep(15 * attempt)
                continue
            if r.returncode != 0:
                ssh(f"p=$(cat {q(rdir + '/pgid')} 2>/dev/null) && [ -n \"$p\" ] && kill -TERM $p 2>/dev/null; true")
                tail = ssh(f"tail -n 20 {q(rdir + '/log.txt')}").stdout
                raise RemoteFailure(f"exit {r.returncode}: {tail}")
            break
        else:
            raise RuntimeError("lost the connection to the server three times; not charged, try again")
        stage = self.state_dir / "staging" / rid
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir()
        rsync(f"{WSP_HOST}:{rdir}/t_{rid}_a{attempt}/outcomes.json", str(stage) + "/")
        res = json.loads((stage / "outcomes.json").read_text())
        rows = res["routes"]
        if sorted(rows) != sorted(routes):
            raise RemoteFailure("the server returned outcomes for other routes than requested")
        view_rows = {r: {k: rows[r][k] for k in ROUTE_KEYS if k in rows[r]} for r in routes}
        done = [v for v in view_rows.values() if v.get("state") == "done"]
        summary = {"routes": len(routes), "evaluated": len(done),
                   "strict_success": sum(bool(v.get("strict_success")) for v in done),
                   "mean_DS": round(sum(v["DS"] for v in done) / len(done), 2) if done else None}
        view = {"summary": summary, "routes": view_rows}
        (stage / "outcomes.json").unlink()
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
