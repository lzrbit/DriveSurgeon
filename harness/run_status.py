#!/usr/bin/env python3
"""One-screen status of an editing run: budget, broker liveness, ledger (practice-pool trials), agent state.

    python3 harness/run_status.py <run_id>
Everything the agent can influence (file names, error texts, NOTES.md) is printed with control characters escaped.
"""
import json
import os
import re
import sys
import time
from pathlib import Path
WSP_RUNS = __import__("os").environ.get("WSP_RUNS") or str(__import__("pathlib").Path.home() / "wspad_runs")

CTRL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def safe(s, n=200) -> str:
    return CTRL.sub("?", str(s))[:n]


def alive(pid_file: Path) -> str:
    try:
        os.kill(int(pid_file.read_text()), 0)
        return "running"
    except (OSError, ValueError):
        return "not running"


run = Path(WSP_RUNS) / sys.argv[1]
st = json.loads((run / "broker" / "state.json").read_text()) if (run / "broker" / "state.json").exists() else {}
cfg = json.loads((run / "broker" / "config.json").read_text())
print(f"run {run.name}: requests {st.get('requests', 0)}/{cfg['max_requests']}, "
      f"episodes {st.get('episodes', 0)}/{cfg['max_episodes']}, submitted={st.get('submitted', False)}, "
      f"free requests {st.get('free', 0)}, remote failures {st.get('remote_failures', 0)}, "
      f"quarantined {st.get('quarantined', 0)}")
blog = run / "broker" / "broker.log"
age = (time.time() - blog.stat().st_mtime) / 60 if blog.exists() else float("nan")
print(f"broker process: {alive(run / 'broker' / 'pid')} (log last written {age:.1f} min ago)")
led = run / "broker" / "ledger.jsonl"
rows = []
if led.exists():
    for line in led.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            rows.append({"type": "unparseable", "time": "????-??-?? ??:??:??"})
for r in rows:
    t, tm = r.get("type"), safe(r.get("time", ""))[11:]
    sha = safe(r.get("cand_sha", ""))[:8]
    if t == "rollout":
        print(f"  {tm} rollout n={r.get('n', 0):3d} sigma={r.get('sigma', 0):.0f} "
              f"success={r.get('success_rate', float('nan')):.2f} cand={sha}")
    elif t == "replay":
        print(f"  {tm} replay rows={r.get('rows')} cand={sha}")
    elif t == "milestone":
        tag = " (filled at submit)" if r.get("filled_at_submit") else ""
        print(f"  {tm} milestone {r.get('episodes')} cand={sha}{tag}")
    elif t in ("declare", "submit"):
        print(f"  {tm} {t} cand={sha} episodes_so_far={r.get('episodes_so_far')}")
    else:
        print(f"  {tm} {safe(t, 30)} {safe(r.get('error') or r.get('detail') or r.get('name') or r.get('what') or '', 160)}")
ev = run / "agent_events.jsonl"
if ev.exists():
    lines = ev.read_text().splitlines()
    eage = (time.time() - ev.stat().st_mtime) / 60
    print(f"agent events: {len(lines)} lines, last write {eage:.1f} min ago")
    for line in lines[-200:]:
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("type") in ("turn.completed", "turn.failed", "error"):
            print("  ", safe(json.dumps(e), 300))
if (run / "agent_pid").exists():
    print(f"agent process: {alive(run / 'agent_pid')}")
notes = run / "workspace" / "NOTES.md"
if notes.exists():
    print("NOTES.md tail:")
    for line in notes.read_text(errors="replace").splitlines()[-12:]:
        print("  " + safe(line, 300))
