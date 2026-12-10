#!/usr/bin/env bash
# wsp-drive (2026-11-15): practice-rollout executor for the CARLA harness. Runs TFv6 (vision-only) with an optional
# head override on a route list, on a GPU that is idle right now (never a card in WSPAD_FORBIDDEN_GPUS), then writes per-route outcomes as JSON.
#   bash carla_trial.sh <override.pt|base> <routes_dir> <routes_list> <tag> [n_instances=3] [port_base=52000]
# Output: $DATA_ROOT/sims/b2d/clean_trial_<tag>/ and .../outcomes.json. One run per call (the harness counts calls).
set -uo pipefail
OV=${1:?override.pt or base}; RD=${2:?routes dir}; LIST=${3:?routes list}; TAG=${4:?tag}; N=${5:-3}; PB=${6:-52000}
SM=${WSP_ROOT:-/opt/wsp-drive}/data/sims/smoke; OUT=${WSP_ROOT:-/opt/wsp-drive}/data/sims/b2d/clean_trial_$TAG
[ -e "$OUT" ] && { echo "trial $TAG exists; refusing to overwrite"; exit 2; }
if [ "$OV" != base ]; then [ -f "$OV" ] || { echo "no override file $OV"; exit 2; }; export WSPAD_HEAD_OVERRIDE=$OV; fi
idle() { nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits \
  | awk -F', ' -v bad=" ${WSPAD_FORBIDDEN_GPUS:-} " 'index(bad, " " $1 " ") == 0 && $2<1000 && $3<10 {print $1}' | head -1; }
while true; do
  G=$(idle); [ -n "$G" ] || { sleep 60; continue; }
  ROUTES_DIR=$RD WSPAD_TAG=_trial_$TAG bash $SM/tfv6_batch3.sh $G $N $LIST clean $PB; rc=$?
  [ $rc -eq 3 ] && { sleep 30; continue; }
  break
done
${WSP_ROOT:-/opt/wsp-drive}/envs/lead/bin/python -I ${WSP_ROOT:-/opt/wsp-drive}/code/carla/summarize_batch.py $OUT --routes $LIST --json $OUT/outcomes.json
