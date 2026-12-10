#!/usr/bin/env python3
"""Unattended overnight batch (2026-11-13/14): WSP runs one after another, evaluations through the server queue.

    mkdir -p ~/wspad_runs/_overnight
    nohup caffeinate -dimsu /opt/miniconda3/bin/python3 harness/overnight.py > ~/wspad_runs/_overnight/stdout.log 2>&1 &
    python3 harness/overnight.py --status          (current state)
    python3 harness/overnight.py --dry             (plumbing test: no Codex, no GPU; uses ~/wspad_runs/_overnight_dry)

Plan (in order; an item starts only when eligible):
  E2  wsp_v2_r2 .. wsp_v2_r5      hardened protocol (harness v2.1), base v2, same model/effort/budget as r1
  E6  wsp_v2nd_r1 .. r3         base trained without target-point dropout; only after the E6 gate passed
  E2+ wsp_v2_r6, wsp_v2_r7        extra replicates if time remains
Server queue (scripts/queue_runner.sh, one job at a time beside the live agent): E5 random-edit floor on r1,
E6 train/calibrate/prepare/baselines, then the sealed-test evaluation of every finished run.
Rules: one agent at a time; no new agent after DEADLINE; a run that died on a usage limit or an agent error is
sealed, excluded from analysis, and retried as a fresh run (suffix _bN) after a wait, at most MAX_RETRIES times.
Restartable: the state file records what is done.
"""
import argparse
import json
import os
import re
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

import sys
WSP_ROOT = __import__("os").environ.get("WSP_ROOT", "/opt/wsp-drive")  # install root (code/, data/, envs/)
WSP_HOST = __import__("os").environ.get("WSP_HOST", "gpu-server")  # ssh alias of the GPU server
WSP_RUNS = __import__("os").environ.get("WSP_RUNS") or str(__import__("pathlib").Path.home() / "wspad_runs")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import credits_guard as cg  # noqa: E402  (shared with new_run.sh's per-run watcher)

HERE = Path(__file__).resolve().parent
ROOT = Path(WSP_RUNS)
GPU = None                           # set by --gpu (required unless --dry): an idle GPU 0-7, never 2 or 3
MODEL, EFFORT = "gpt-6-astra", "high"
DEADLINE = datetime(2026, 11, 14, 10, 0)  # no new agent run after this (local time)
AGENT_MAX_S = 3 * 3600
QUOTA_WAIT_S, ERROR_WAIT_S, MAX_RETRIES = 30 * 60, 10 * 60, 6
BACKOFF_MIN = [10, 20, 40, 60]       # global hold after consecutive invalid runs (minutes)
QUOTA_CAP = 100.0                    # PI 2026-11-14: do not cap by the weekly Codex window (override: <OUT>/quota_cap)
# In-run credits guard (2026-11-15). On 11-14 the weekly window hit 100% in the middle of E8 r2/r3 and about 110
# purchased credits were spent, because the balance was read only before each launch. A running agent is now stopped
# as soon as the weekly window is exhausted (past it, usage draws on credits) or the credits balance moves at all.
# The per-run watcher started by new_run.sh (credits_guard.py watch) is the first layer; this loop is the second.
GUARD_EVERY_S = 30
DRAIN_CUTOFF = datetime(2026, 11, 14, 13, 30)  # stop waiting for the server queue at this time
Q = f"{WSP_ROOT}/data/queue"
Q_SESSION, Q_RUNNER = "wspad-queue", f"bash {WSP_ROOT}/code/scripts/queue_runner.sh"
PLAN = [
    {"id": "wsp_v2_r2", "tag": "v2", "exp": "E2"},
    {"id": "wsp_v2_r3", "tag": "v2", "exp": "E2"},
    {"id": "wsp_v2_r4", "tag": "v2", "exp": "E2"},
    {"id": "wsp_v2_r5", "tag": "v2", "exp": "E2"},
    {"id": "wsp_v2nd_r1", "tag": "v2nd", "exp": "E6", "gate": "e6"},
    {"id": "wsp_v2nd_r2", "tag": "v2nd", "exp": "E6", "gate": "e6"},
    {"id": "wsp_v2nd_r3", "tag": "v2nd", "exp": "E6", "gate": "e6"},
    {"id": "wsp_v2_r6", "tag": "v2", "exp": "E2+"},
    {"id": "wsp_v2_r7", "tag": "v2", "exp": "E2+"},
]
QUOTA_RE = re.compile(r"usage limit|usage_limit_reached|exceeded retry limit, last status: 429|rate_limit_reached", re.I)
DRY = False
OUT = ROOT / "_overnight"


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    line = f"{now()} {msg}"
    print(line, flush=True)
    with open(OUT / "log.txt", "a") as f:
        f.write(line + "\n")


def all_items():
    """The built-in PLAN plus any items appended to <OUT>/extra_plan.json (a JSON list; re-read every loop)."""
    extra = []
    f = OUT / "extra_plan.json"
    if f.exists():
        try:
            extra = [p for p in json.loads(f.read_text()) if isinstance(p, dict) and p.get("id") and p.get("tag")]
        except json.JSONDecodeError:
            log("extra_plan.json is not valid JSON; ignored")
    ids = {p["id"] for p in PLAN}
    return PLAN + [p for p in extra if p["id"] not in ids]


def load_state():
    if (OUT / "state.json").exists():
        return json.loads((OUT / "state.json").read_text())
    return {"items": {p["id"]: {"status": "pending", "attempts": 0, "runs": []} for p in PLAN},
            "queued": {}, "gate": {"e6": "unknown"}, "started": now()}


def save_state(st):
    tmp = OUT / "state.json.tmp"
    tmp.write_text(json.dumps(st, indent=1))
    os.replace(tmp, OUT / "state.json")
    lines = [f"# Overnight batch status ({now()})", "", "| item | exp | status | runs |", "|---|---|---|---|"]
    for p in all_items():
        it = st["items"].setdefault(p["id"], {"status": "pending", "attempts": 0, "runs": []})
        runs = ", ".join(f"{r['id']}: {r['outcome']}" for r in it["runs"])
        lines.append(f"| {p['id']} | {p['exp']} | {it['status']} | {runs} |")
    lines += ["", f"queued server jobs: {', '.join(st['queued']) or '-'}", f"E6 gate: {st['gate']['e6']}"]
    (OUT / "STATUS.md").write_text("\n".join(lines) + "\n")


def sh(cmd, timeout=600, env=None, inp=None):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, input=inp)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", "timeout")


def ssh(cmd, timeout=120, inp=None):
    return sh(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", WSP_HOST, cmd], timeout, inp=inp)


def last_line(r):
    text = (r.stdout + r.stderr).strip()
    return text.splitlines()[-1] if text else "?"


def codex_usage():
    """(used % of the weekly window, credits balance) as the shared guard reads them; (None, None) if unknown."""
    s = cg.account_state()
    return s["used"], (s["newest"][1]["bal"] if s["newest"] else None)


def quota_cap():
    f = OUT / "quota_cap"
    try:
        return float(f.read_text().strip()) if f.exists() else QUOTA_CAP
    except ValueError:
        return QUOTA_CAP


def ensure_queue_runner():
    r = ssh(f"tmux has-session -t {Q_SESSION} 2>/dev/null && echo up || echo down")
    if r.returncode == 0 and "down" in r.stdout:
        ssh(f"tmux new-session -d -s {Q_SESSION} '{Q_RUNNER}'")
        log(f"started the server queue runner (tmux {Q_SESSION})")


def enqueue(st, name, body):
    if name in st["queued"]:
        return
    job = f"{datetime.now():%Y%m%d%H%M%S}_{name}"
    script = f"#!/usr/bin/env bash\nset -uo pipefail\n{body}\n"
    r = ssh(f"mkdir -p {Q}/pending && cat > {Q}/pending/.{job}.tmp && mv {Q}/pending/.{job}.tmp {Q}/pending/{job}.sh",
            timeout=60, inp=script)
    if r.returncode == 0:
        st["queued"][name] = job
        save_state(st)
        log(f"queued server job {job}")
    else:
        log(f"could not queue {name}: {r.stderr[-300:]}")


def check_gate(st):
    if st["gate"]["e6"] in ("open", "failed") or DRY or not any(p.get("gate") for p in all_items()):
        return
    r = ssh(f"cat {WSP_ROOT}/data/outputs/e6_v2nd/GATE 2>/dev/null; "
            f"test -f {WSP_ROOT}/data/outputs/e6_v2nd/READY && echo READY; true")
    if r.returncode != 0:  # only ssh itself failed (255): decide next round
        return
    if "FAIL" in r.stdout:
        st["gate"]["e6"] = "failed"
        log(f"E6 gate failed: {r.stdout.strip()[:200]}")
    elif "READY" in r.stdout:
        f = sh(["bash", str(HERE / "fetch_shared.sh"), "v2nd"], timeout=900)
        if f.returncode == 0 and (ROOT / "_shared" / "v2nd" / "head_base.npz").exists():
            st["gate"]["e6"] = "open"
            log(f"E6 gate passed ({r.stdout.splitlines()[0][:120]}); shared inputs v2nd fetched")
        else:
            log(f"E6 ready but fetching v2nd failed: {f.stderr[-300:]}")
    save_state(st)


def eligible(st):
    if time.time() < st.get("hold_until", 0):
        return None
    for p in all_items():
        it = st["items"].setdefault(p["id"], {"status": "pending", "attempts": 0, "runs": []})
        if it["status"] not in ("pending", "retry"):
            continue
        if p.get("gate"):
            g = st["gate"][p["gate"]]
            if g == "failed":
                it["status"] = "skipped (gate failed)"
                save_state(st)
                continue
            if g != "open":
                continue
        if it["status"] == "retry" and time.time() < it.get("not_before", 0):
            continue
        return p
    return None


def pending_left(st):
    return [p for p in all_items() if st["items"].get(p["id"], {"status": "pending"})["status"] in ("pending", "retry")]


def classify(run: Path) -> str:
    state = run / "broker" / "state.json"
    if state.exists() and json.loads(state.read_text()).get("submitted"):
        return "submitted"
    text = (run / "agent_stderr.log").read_text(errors="replace")[-20000:] if (run / "agent_stderr.log").exists() else ""
    completed = False
    ev = run / "agent_events.jsonl"
    if ev.exists():
        for line in ev.read_text(errors="replace").splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("type") in ("error", "turn.failed"):
                text += json.dumps(e)
            if e.get("type") == "turn.completed":
                completed = True
    if completed:
        return "no_submit"  # valid run, scored on its last declaration
    return "quota" if QUOTA_RE.search(text) else "agent_error"


def dry_agent(rid: str):
    """--dry: act as the agent (declare + submit from inside the sandbox) and leave a dead pid behind."""
    ws = ROOT / rid / "workspace"
    prof = ('{":minimal"="read", ":workspace_roots"="write", "/opt/miniconda3"="read", ":slash_tmp"="deny", '
            '"/private/tmp"="deny"}')
    for args in (["declare", "--cand", "head_base.npz"], ["submit", "--cand", "head_base.npz"]):
        sh(["codex", "sandbox", "-C", str(ws), "-c", 'default_permissions="wspadagent"', "-c",
            f"permissions.wspadagent.filesystem={prof}", "-c", "permissions.wspadagent.network={enabled=false}",
            "-P", "wspadagent", "--", "./bin/trial", *args], timeout=120,
           env={**os.environ, "TMPDIR": str(ws / ".tmp")})
    (ROOT / rid / "agent_pid").write_text("999999\n")
    (ROOT / rid / "agent_events.jsonl").write_text('{"type": "turn.completed"}\n')


def run_item(st, p):
    it = st["items"][p["id"]]
    n = it.get("launches", it["attempts"])     # every launch gets a fresh run id; only real failures count
    rid = p["id"] if n == 0 else f"{p['id']}_b{n}"
    it["launches"] = n + 1
    # condition switches come only from the plan item (never inherited from the orchestrator's environment)
    env = {k: v for k, v in os.environ.items() if not k.startswith("WSPAD_")}
    env.update(WSPAD_TAG=p["tag"], WSPAD_GPU=GPU)
    norm = lambda v: "1" if v is True else "0" if v is False or v is None else str(v)
    env.update({k: norm(v) for k, v in p.get("env", {}).items()})
    if DRY:
        env["WSPAD_DRY"] = "1"
    it["status"] = f"running {rid}"
    save_state(st)
    log(f"launch {rid} ({p['exp']}, tag {p['tag']})")
    r = sh(["bash", str(HERE / "new_run.sh"), rid, MODEL, EFFORT], timeout=900, env=env)
    run = ROOT / rid
    if DRY and r.returncode == 0:
        dry_agent(rid)
    if r.returncode != 0 or not (run / "agent_pid").exists():
        out = r.stdout + r.stderr
        log(f"launch of {rid} failed: {out[-400:]}")
        it["runs"].append({"id": rid, "outcome": "launch_failed"})
        it["attempts"] += 1  # a fresh run id next time (the failed one may have left a directory)
        it["status"] = "retry" if it["attempts"] <= 3 * MAX_RETRIES else "failed"
        hold(st, "launch failed")
        if "not logged in" in out:
            log("codex is not logged in; no further launches")
            for q in pending_left(st):
                st["items"][q["id"]]["status"] = "skipped (codex login)"
        save_state(st)
        return
    wait_and_finish(st, p, rid, int((run / "agent_pid").read_text()), time.time())


def wait_and_finish(st, p, rid, pid, t0):
    it = st["items"][p["id"]]
    run = ROOT / rid
    timed_out = False
    guarded = None
    errors = watcher_missing = gone = 0
    while True:
        try:   # pid is new_run.sh's supervisor, the leader of the agent's own process group
            alive = cg.group_alive(pid) or bool(cg.codex_procs(run))
        except Exception as e:
            alive = True
            log(f"{rid}: process check failed: {e!r}")
        gone = gone + 1 if not alive else 0
        if gone >= 2:
            break
        if time.time() - t0 > AGENT_MAX_S:
            log(f"{rid}: agent ran over {AGENT_MAX_S // 3600} h; stopping it")
            cg.stop_run(pid, run, "3 h cap", log, marker=False)
            timed_out = True
            break
        if not DRY and alive:
            unverified = False
            try:
                guarded = cg.account_reason()
                errors = 0
                wf = run / "credits_guard.pid"
                wpid = int(wf.read_text().strip()) if wf.exists() else None
                ok = wpid is not None and f"credits_guard.py watch --pid {pid} " in cg.cmdline(wpid) + " "
                watcher_missing = 0 if ok else watcher_missing + 1
                if guarded is None and watcher_missing >= 2:
                    guarded, unverified = "the per-run credits watcher is not running", True
            except Exception as e:  # fail closed: the guard must not stop guarding silently
                errors += 1
                log(f"{rid}: credits check failed ({errors}/{cg.ERRORS_MAX}): {e!r}")
                if errors >= cg.ERRORS_MAX:
                    guarded, unverified = f"credits check failing repeatedly ({e!r})", True
            if guarded:
                log(f"{rid}: {guarded}; stopping the agent now")
                cg.stop_run(pid, run, guarded, log, unverified=unverified)
                save_state(st)
                break
        time.sleep(GUARD_EVERY_S)
    marker = run / "STOPPED_BY_GUARD"
    if not guarded and marker.exists():                    # stopped by the per-run watcher
        guarded = marker.read_text().strip()
        log(f"{rid}: stopped by the per-run credits watcher: {guarded}")
    outcome = classify(run)
    if timed_out and outcome != "submitted":
        outcome = "timeout"  # valid run, scored on its last declaration (pre-registered: 3 h cap)
    if guarded:
        st["guard_stop"] = f"{rid}: {guarded}"   # no further launches in this batch (see main)
    if guarded and outcome not in ("submitted", "no_submit"):
        outcome = "stopped_by_credits_guard"  # invalid: sealed and excluded
    minutes = round((time.time() - t0) / 60, 1)
    log(f"{rid}: agent exited after {minutes} min -> {outcome}")
    log(f"{rid}: {last_line(sh(['bash', str(HERE / 'seal_run.sh'), rid], timeout=600))}")
    it["runs"].append({"id": rid, "outcome": outcome, "minutes": minutes})
    if outcome in ("submitted", "no_submit", "timeout"):
        st["consecutive_invalid"] = 0
        st.setdefault("evals", {})[rid] = "pending"
        queue_eval(st, rid)
        it["status"] = "done"
    else:
        quick = minutes < 5
        if not quick:
            it["attempts"] += 1
        it["status"] = "retry" if it["attempts"] <= MAX_RETRIES else "failed"
        log(f"{rid}: excluded ({outcome}{', within 5 min' if quick else ''})")
        hold(st, outcome)
    save_state(st)


def hold(st, why):
    """Back off the whole batch after an invalid run (systemic failures must not burn through every item)."""
    n = st.get("consecutive_invalid", 0)
    st["consecutive_invalid"] = n + 1
    minutes = BACKOFF_MIN[min(n, len(BACKOFF_MIN) - 1)]
    st["hold_until"] = time.time() + minutes * 60
    log(f"holding all launches for {minutes} min ({why}; {n + 1} invalid in a row)")


def queue_eval(st, rid):
    if DRY:
        enqueue(st, f"dry_eval_{rid}", f"echo dry eval of {rid}; sleep 5")
        st["evals"][rid] = "queued"
        return
    ev = sh(["bash", str(HERE / "eval_run.sh"), rid], timeout=1800,
            env={**os.environ, "WSPAD_EVAL_QUEUE": "1", "WSPAD_GPU": GPU, "WSPAD_EVAL_QUEUE_DIR": Q})
    ok = ev.returncode == 0 and "queued" in ev.stdout
    st["evals"][rid] = "queued" if ok else "pending"
    log(f"{rid}: eval -> {last_line(ev)}" + ("" if ok else " (will retry)"))


def main():
    global DRY, OUT, PLAN, DEADLINE, DRAIN_CUTOFF
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--plan", help="JSON list of items {id, tag, exp, env?, gate?} replacing the built-in plan")
    ap.add_argument("--out", help="state directory of this batch (default ~/wspad_runs/_overnight)")
    ap.add_argument("--deadline", help="no new agent run after this local time, 'YYYY-mm-dd HH:MM'")
    ap.add_argument("--skip-setup", action="store_true", help="do not queue the E5/E6 server jobs")
    ap.add_argument("--gpu", help="the GPU for this batch's rollouts and evaluations (an idle one, 0-7, not 2 or 3)")
    ap.add_argument("--lane", help="run this batch's evaluations in its own server queue queue_<lane> (parallel batches)")
    a = ap.parse_args()
    global Q, Q_SESSION, Q_RUNNER
    if a.lane:
        if not re.fullmatch(r"[A-Za-z0-9-]{1,20}", a.lane):
            raise SystemExit("--lane: letters, digits and '-' only")
        Q = f"{WSP_ROOT}/data/queue_{a.lane}"
        Q_SESSION = f"wspad-queue-{a.lane}"
        Q_RUNNER = f"bash {WSP_ROOT}/code/scripts/queue_runner_lane.sh {Q}"
    global GPU
    GPU = a.gpu if a.gpu is not None else ("7" if a.dry or a.status else None)
    if GPU is None or not re.fullmatch(r"[0-7]", GPU) or GPU in ("2", "3"):
        raise SystemExit("give --gpu <an idle GPU 0-7, not 2 or 3>")
    if a.plan:
        PLAN = json.load(open(a.plan))
    if a.out:
        OUT = Path(a.out).expanduser()
    if a.deadline:
        DEADLINE = datetime.strptime(a.deadline, "%Y-%m-%d %H:%M")
        DRAIN_CUTOFF = DEADLINE + timedelta(hours=4)
    if a.dry:
        DRY, OUT = True, ROOT / "_overnight_dry"
        stamp = datetime.now().strftime("%H%M%S")
        PLAN = [{"id": f"_dry_{stamp}_a", "tag": "v2", "exp": "dry"}, {"id": f"_dry_{stamp}_b", "tag": "v2", "exp": "dry"}]
        DEADLINE = datetime.now() + timedelta(hours=1)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.status:
        print((OUT / "STATUS.md").read_text() if (OUT / "STATUS.md").exists() else "no status yet")
        return
    st = load_state()
    for p in all_items():
        st["items"].setdefault(p["id"], {"status": "pending", "attempts": 0, "runs": []})
    save_state(st)
    log(f"batch start (gpu {GPU}, deadline {DEADLINE:%Y-%m-%d %H:%M}, dry={DRY})")
    ensure_queue_runner()
    for p in all_items():
        it = st["items"].get(p["id"], {})
        if str(it.get("status", "")).startswith("running "):
            rid = it["status"].split(" ", 1)[1]
            pidf = ROOT / rid / "agent_pid"
            pid = int(pidf.read_text()) if pidf.exists() else 999999
            if f"-C {ROOT / rid / 'workspace'}" not in cg.cmdline(pid):
                pid = 999999   # exited (the pid may have been reused by another process)
            t0 = time.time()
            try:
                t0 = datetime.strptime(json.loads((ROOT / rid / "run_meta.json").read_text())["started"],
                                       "%Y-%m-%d %H:%M:%S").timestamp()
            except (OSError, KeyError, ValueError):
                pass
            log(f"resuming {rid} left running by a previous orchestrator (agent pid {pid})")
            wait_and_finish(st, p, rid, pid, t0)
    if not DRY and not a.skip_setup:
        enqueue(st, "e5_r1", f"G={GPU} bash {WSP_ROOT}/code/scripts/e5_random_edits.sh wsp_v2_r1 10")
        enqueue(st, "e6_v2nd", f"G={GPU} bash {WSP_ROOT}/code/scripts/e6_base_nodrop.sh")
    while True:
        check_gate(st)
        if datetime.now() > DEADLINE:
            for q in pending_left(st):
                st["items"][q["id"]]["status"] = "skipped (deadline)"
            save_state(st)
            log("deadline reached; no more agent runs")
            break
        for rid, s_ in list(st.get("evals", {}).items()):
            if s_ == "pending":
                queue_eval(st, rid)
        save_state(st)
        p = eligible(st)
        if p is None:
            if not pending_left(st):
                break
            time.sleep(120)
            continue
        try:
            stop = st.get("guard_stop") or cg.check_reason()   # the same rules as new_run.sh's check
            used, bal = codex_usage()
        except Exception as e:
            stop, used, bal = f"credits check failed ({e!r})", None, None
        if used is not None:
            log(f"codex weekly usage {used:.0f}% (cap {min(quota_cap(), cg.QUOTA_STOP):.0f}%), credits {bal}")
        if stop is None and used is not None and used >= min(quota_cap(), cg.QUOTA_STOP):
            stop = f"weekly Codex usage {used:.0f}% >= cap {min(quota_cap(), cg.QUOTA_STOP):.0f}%"
        if stop and not DRY:
            for q in pending_left(st):
                st["items"][q["id"]]["status"] = f"skipped ({stop})"
            save_state(st)
            log(f"no more agent runs: {stop}")
            break
        ensure_queue_runner()
        try:
            run_item(st, p)
        except Exception as e:
            log(f"orchestrator error while running {p['id']}: {e!r}; stopping this batch's agents")
            for q in all_items():
                status = str(st["items"].get(q["id"], {}).get("status", ""))
                if status.startswith("running "):
                    r_ = ROOT / status.split(" ", 1)[1]
                    try:
                        cg.stop_run(int((r_ / "agent_pid").read_text()), r_, f"orchestrator error {e!r}", log,
                                    unverified=True)
                    except Exception:
                        pass
            raise
    log("all agent runs finished; waiting for the server queue to drain")
    left = "?"
    while datetime.now() < DRAIN_CUTOFF or DRY:
        for rid, s_ in list(st.get("evals", {}).items()):
            if s_ == "pending":
                queue_eval(st, rid)
        save_state(st)
        ensure_queue_runner()
        r = ssh(f"ls {Q}/pending/*.sh {Q}/running/*.sh 2>/dev/null | wc -l; true")
        left = r.stdout.strip() if r.returncode == 0 else "?"
        if left == "0" and all(v == "queued" for v in st.get("evals", {}).values()):
            break
        time.sleep(60 if DRY else 300)
    note = "" if left == "0" else f" (cutoff reached; {left} server jobs unfinished)"
    (OUT / "ALL_DONE").write_text(now() + note + "\n")
    log("ALL DONE" + note)


if __name__ == "__main__":
    main()
