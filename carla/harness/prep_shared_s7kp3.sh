#!/usr/bin/env bash
# wsp-drive (2026-11-19, r3: head v2 + features + KP frames; copy of prep_shared_s7kp.sh): build the agent's shared inputs for CARLA WSP runs (class S7,
# practice set P = the 14 expert-solvable S7 practice routes) on the server:
#   $DATA_ROOT/outputs/carla_shared/<tag>/{head_base.npz, base_outcomes.json, base_replay.npz, routes/*.xml,
#   practice_routes.txt, server_paths.json, SHA256SUMS}
# P = the S3 routes that entered at step 1 (sims/step1_select_practice_final.json); base outcomes come from the step-1
# base runs; base_replay = the base head replayed (planner_eval, bf16) on the frames dumped while it drove P.
# Nothing from F, K or R goes in here. The Mac copies it with harness/fetch_shared_carla.sh.
#   bash prep_shared.sh [tag=carla_s3]
set -euo pipefail
# combined frame dir: S7 practice frames + KP frames (symlinks, built once)
F3=${WSP_ROOT:-/opt/wsp-drive}/data/outputs/p_frames/s7kp3
if [ ! -d $F3 ]; then mkdir -p $F3; for d in ${WSP_ROOT:-/opt/wsp-drive}/data/outputs/p_frames/base_s7/* ${WSP_ROOT:-/opt/wsp-drive}/data/outputs/p_frames/base_kp/*; do ln -s $d $F3/$(basename $d); done; fi
TAG=${1:-carla_s7kp3}; H=$(dirname "$(readlink -f "$0")"); PYL=${WSP_ROOT:-/opt/wsp-drive}/envs/lead/bin/python
S=${WSP_ROOT:-/opt/wsp-drive}/data/sims; O=${WSP_ROOT:-/opt/wsp-drive}/data/outputs/carla_shared/$TAG
P_DIR=$S/wspad_routes/_P_S7KP; P_FRAMES=${WSP_ROOT:-/opt/wsp-drive}/data/outputs/p_frames/s7kp3; R_FRAMES=${WSP_ROOT:-/opt/wsp-drive}/data/outputs/r_frames/base_step3
[ -e "$O" ] && { echo "$O exists"; exit 2; }
mkdir -p "$O/routes"
cp "$P_DIR/allowed.txt" "$O/practice_routes.txt"
for r in $(cat "$P_DIR/allowed.txt"); do
  cp "$(readlink -f "$P_DIR/$r.xml")" "$O/routes/$r.xml"
  [ -d "$P_FRAMES/$r" ] || { echo "no frames for $r"; exit 2; }
done
$PYL -I "$H/headio.py" base_npz_v2 "$O/head_base.npz" > /dev/null
$PYL -I - "$O" "$S" <<'PY'
import json, os, sys
sys.path.insert(0, __import__("os").environ.get("WSP_ROOT", "/opt/wsp-drive") + "/code/carla")
from summarize_batch import summarize
o, s = sys.argv[1:]
want = [l.strip() for l in open(os.path.join(o, "practice_routes.txt")) if l.strip()]
rows = {}
for d in ("clean_sel67_S7_practice", "clean_KP_cand"):
    for rid, r in summarize(os.path.join(s, "b2d", d))[1].items():
        if rid in want and rid not in rows and r.get("state") == "done":
            rows[rid] = {k: r[k] for k in ("status", "DS", "RC", "infractions", "strict_success")}
missing = [r for r in want if r not in rows]
assert not missing, missing
json.dump(rows, open(os.path.join(o, "base_outcomes.json"), "w"), indent=1)
print("base strict success on P: %d / %d" % (sum(r["strict_success"] for r in rows.values()), len(rows)))
PY
G=""; for i in $(seq 1 40); do G=$(bash "$H/pick_gpu.sh" 4000); [ -n "$G" ] && break; sleep 30; done
[ -n "$G" ] || { echo "no GPU with headroom"; exit 3; }
$PYL -I "$H/planner_eval.py" --gpu "$G" replay --frames "$P_FRAMES" --cand base --out "$O/base_replay.npz" | tail -1
$PYL -I "$H/planner_eval.py" --gpu "$G" features --frames "$P_FRAMES" --cand base --out "$O/features.npz" | tail -1
printf '{"p_dir": "%s", "p_allowed": "%s", "p_frames": "%s", "r_frames": "%s"}\n' \
  "$P_DIR" "$P_DIR/allowed.txt" "$P_FRAMES" "$R_FRAMES" > "$O/server_paths.json"
(cd "$O" && find . -type f ! -name SHA256SUMS | LC_ALL=C sort | xargs sha256sum > SHA256SUMS)
du -sh "$O"
