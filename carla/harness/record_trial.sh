#!/usr/bin/env bash
# DriveSurgeon (2026-11-26): recording variant of trial.sh, for figures and videos.
#   bash record_trial.sh <cand.npz|cand.pt|base> <routes_dir> <allowed_list> <route_ids_csv> <out_dir> [max_gpus=4]
# Runs exactly what trial.sh runs (it is derived from trial.sh at call time, so the two cannot drift apart) and adds:
#   - LEAD's demo video (third-person + bird's-eye view) and input video (what the policy sees) per route, written
#     next to the route's eval.log in sims/b2d/clean_trial_<name>/<route>/;
#   - the light per-step dump of patch_light_dump.py in <out_dir>/light/<route>/chunk_*.npz.
# trial.sh itself is not touched (its sha256 is part of every run's metadata).
set -uo pipefail
H=$(dirname "$(readlink -f "$0")")
[ $# -ge 5 ] || { sed -n '2,4p' "$0"; exit 2; }
grep -q WSPAD_DUMP_LIGHT ${WSP_ROOT:-/opt/wsp-drive}/data/sims/lead/lead/inference/open_loop_inference.py \
  || { echo "LEAD is not patched with patch_light_dump.py"; exit 2; }
V=$H/.trial_rec_$$.sh
trap 'rm -f "$V"' EXIT
LINE='unset WSPAD_DUMP_PLANNER WSPAD_HEAD_OVERRIDE WSPAD_TAG ROUTES_DIR'
grep -qxF "$LINE" "$H/trial.sh" || { echo "trial.sh changed: cannot derive the recording variant"; exit 2; }
awk -v line="$LINE" '{print} $0 == line {
  print "export LEAD_CLOSED_LOOP_CONFIG=\"produce_demo_video=true produce_input_video=true\""
  print "export WSPAD_DUMP_LIGHT=\"$OUTD/light\""
  print "export WSPAD_INST_MIB=${WSPAD_INST_MIB:-12000}  # a recording instance needs about 11 GB of GPU memory"
}' "$H/trial.sh" > "$V"
bash "$V" "$@"
