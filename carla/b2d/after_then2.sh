#!/usr/bin/env bash
# wsp-drive (2026-11-15): wait for a tmux session (or "-"), then run a command on a GPU with enough free memory.
# A GPU qualifies if free memory >= N_INST*9000 + 10000 MiB, it is not in WSPAD_FORBIDDEN_GPUS, and it does not
# already run one of our CARLA servers (one job of ours per card). Other users' jobs may share the card. Picks the GPU
# with the most free memory (preferring $2 if it qualifies). A lock is held for 150 s after each launch so two of our
# chains do not read the same free memory and pile onto one GPU. The command gets WSPAD_SHARE=1 and {G}.
# Exit code 3 from the command means "the card no longer has room": wait and retry on another card.
#   bash after_then2.sh <session_to_wait_for|-> <preferred_gpu> <n_inst> '<command with {G}>'
set -uo pipefail
S=$1; PREF=$2; NI=$3; shift 3; CMDT="$*"
SIMS=${WSP_ROOT:-/opt/wsp-drive}/data/sims
LOCK=$SIMS/.wsp_gpu_pick.lock
[ "$S" != "-" ] && while tmux has-session -t "=$S" 2>/dev/null; do sleep 60; done
NEED=$(( NI * 9000 + 10000 ))
ok() { nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits \
  | awk -F', ' -v need=$NEED -v bad=" ${WSPAD_FORBIDDEN_GPUS:-} " 'index(bad, " " $1 " ") == 0 && ($3-$2)>=need {print $3-$2, $1}' \
  | sort -rn | awk '{print $2}' \
  | while read g; do pgrep -f "^$SIMS/CARLA_0.9.15/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping .*-graphicsadapter=$g " >/dev/null || echo $g; done; }
while true; do
  exec 9>"$LOCK"; flock -x 9
  L=$(ok)
  if [ -z "$L" ]; then flock -u 9; sleep 120; continue; fi
  G=$(echo "$L" | grep -x "$PREF" || echo "$L" | head -1)
  CMD=${CMDT//\{G\}/$G}
  echo "$(date '+%F %T') launching on GPU $G (free list: $(echo $L)): $CMD"
  WSPAD_SHARE=1 bash -c "$CMD" & pid=$!
  sleep 150; flock -u 9; exec 9>&-
  wait $pid; rc=$?
  if [ $rc -eq 3 ]; then echo "$(date '+%F %T') GPU $G no longer has room; retrying"; sleep 60; continue; fi
  echo "$(date '+%F %T') finished rc=$rc"; break
done
