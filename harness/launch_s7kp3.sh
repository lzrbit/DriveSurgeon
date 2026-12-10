#!/usr/bin/env bash
# wsp-drive 2026-11-23: start a WSP run with exactly the r3 setting (S7 + KP practice, head v2 + features, KP gate 19/20,
# 160 routes). Written after r4 was first started without WSPAD_TAG and so ran on the old S3 task.
#   bash harness/launch_s7kp3.sh <run_id> [model] [effort]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WSPAD_HEAD_V2=1 WSPAD_KP_GATE=19 WSPAD_MAX_ROUTES=160 WSPAD_TAG=carla_s7kp3 WSPAD_TEMPLATE=template_carla_s7kp3 \
  bash "$HERE/new_run_carla.sh" "$1" "${2:-gpt-6.1-sol}" "${3:-high}"
R=${WSP_RUNS:-$HOME/wspad_runs}/$1
python3 - "$R" <<'PY'
import json, sys
c = json.load(open(sys.argv[1] + "/broker/config.json"))
ok = c.get("head_version") == "v2" and c.get("kp_gate") and c.get("max_episodes") == 160 and "_P_S7KP" in c.get("p_dir", "")
print("config check:", "OK" if ok else "MISMATCH", c.get("head_version"), c.get("max_episodes"), c.get("p_dir"))
sys.exit(0 if ok else 1)
PY
