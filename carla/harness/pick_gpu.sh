#!/usr/bin/env bash
# wsp-drive (2026-11-16): print one GPU for a short job of ours (planner_eval), or nothing. Rules (PI, 2026-11-15/16):
# never a card in WSPAD_FORBIDDEN_GPUS; may share a card with other people's jobs if free memory >= need + 10 GB margin; at most one job of ours
# per card (cards running one of our CARLA servers or planner_eval are skipped). Most free memory first.
#   G=$(bash pick_gpu.sh [need_mib=4000])
NEED=$(( ${1:-4000} + 10000 ))
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits \
  | awk -F', ' -v need=$NEED -v bad=" ${WSPAD_FORBIDDEN_GPUS:-} " 'index(bad, " " $1 " ") == 0 && ($3-$2)>=need {print $3-$2, $1}' | sort -rn | awk '{print $2}' \
  | while read g; do
      pgrep -f "^${WSP_ROOT:-/opt/wsp-drive}/data/sims/CARLA_0.9.15/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping .*-graphicsadapter=$g " >/dev/null && continue
      pgrep -f "planner_eval.py --gpu $g " >/dev/null && continue
      echo $g; break
    done
