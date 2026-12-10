#!/usr/bin/env bash
# wsp-drive 2026-11-16 (main session): final evaluation of a submitted head (CARLA, S3).
#   bash final_eval_carla.sh <cand.npz> <tag> [F|K|FK]
# F: the 12 S3 held-out routes (step-2 set F, base 3/12 strict success). K: the base head's strict successes among the
# 160 K candidates (prereg section 7, >= 150; list frozen in sims/wspad_routes/K_cand/K_final.txt the first time).
# Uses carla/harness/trial.sh (override sha checked per route); results in outputs/final_eval/<tag>_{F,K}/.
set -uo pipefail
CAND=$(readlink -f "$1"); TAG=$2; WHAT=${3:-FK}
S=${WSP_ROOT:-/opt/wsp-drive}/data/sims; W=$S/wspad_routes; O=${WSP_ROOT:-/opt/wsp-drive}/data/outputs/final_eval; mkdir -p $O
T=${WSP_ROOT:-/opt/wsp-drive}/code/carla/harness/trial.sh
if [[ $WHAT == *F* ]]; then
  FD=${F_DIR:-$W/_step2_heldout_S3}   # 2026-11-18: F_DIR=$W/_F_S7 for S7 (list = $FD/routes.txt without reserves)
  bash $T "$CAND" $FD $FD/routes.txt "$(grep -v _hr_ $FD/routes.txt | paste -sd,)" $O/${TAG}_F 6
fi
if [[ $WHAT == *K* ]]; then
  KL=$W/K_cand/K_final.txt
  if [ ! -s $KL ]; then
    [ "$(wc -l < $S/b2d/clean_K/.queue/todo)" = 0 ] || { echo "K base runs not finished"; exit 2; }
    ${WSP_ROOT:-/opt/wsp-drive}/envs/wspad/bin/python -I - "$S/b2d/clean_K" "$KL" <<'PY'
import sys; sys.path.insert(0, __import__("os").environ.get("WSP_ROOT", "/opt/wsp-drive") + "/code/carla")
from summarize_batch import summarize
d, out = sys.argv[1:]
rows = summarize(d)[1]
ok = sorted(r for r, x in rows.items() if x.get("state") == "done" and x.get("strict_success"))
open(out, "w").write("\n".join(ok) + "\n"); print("K strict successes:", len(ok), "of", len(rows))
PY
  fi
  bash $T "$CAND" $W/K_cand $KL "$(paste -sd, $KL)" $O/${TAG}_K 6
fi
