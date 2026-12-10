#!/usr/bin/env bash
# E6: base policy trained WITHOUT target-point dropout (tag v2nd); same data and schedule as v2 otherwise.
# Train -> calibrate (calib pool: clean, s2, s4) -> gate (clean >= 0.9 and mean drop >= 0.25) -> agent inputs
# (writes READY) -> baselines (F1 sweep, F3 K=10/50, K=400) and their sealed-test evaluation. One GPU ($G).
set -uo pipefail
cd ${WSP_ROOT:-/opt/wsp-drive}/code && source env.sh
export OMP_NUM_THREADS=2
G=${G:?set G to the project GPU}
T=v2nd; D=$DATA_ROOT; L=$D/outputs/e6_$T; mkdir -p $L
J="bash scripts/gpu_jail.sh $G python"
if [ ! -s $D/checkpoints/md_base_$T/head.npz ]; then
  timeout -k 60 1h $J scripts/md/train_bc.py --data $D/datasets/md_bc_v2 --out $D/checkpoints/md_base_$T --epochs 10 \
    --tp_drop 0 > $L/train.log 2>&1 || { echo "FAIL train" > $L/GATE; touch $L/READY; exit 1; }
fi
timeout -k 60 2h $J scripts/md/eval_heads.py --encoder $D/checkpoints/md_base_$T/encoder.pt --pool calib \
  --heads base_$T=$D/checkpoints/md_base_$T/head.npz --conditions clean,s2,s4 --workers 16 \
  --out-dir $D/outputs/calib_$T > $L/calib.log 2>&1 || { echo "FAIL calib" > $L/GATE; touch $L/READY; exit 1; }
python3 - "$D/outputs/calib_$T/table.json" "$L/GATE" <<'PY'
import json, sys
t = json.load(open(sys.argv[1]))["base_v2nd"]
c, s2, s4 = (t[k]["success_rate"] for k in ("clean", "s2", "s4"))
ok = c >= 0.9 and c - (s2 + s4) / 2 >= 0.25
open(sys.argv[2], "w").write(("PASS" if ok else "FAIL") + f" clean={c} s2={s2} s4={s4}\n")
PY
cat $L/GATE
grep -q PASS $L/GATE || { touch $L/READY; exit 0; }   # READY = the gate decision is final (PASS or FAIL)
W=12 G=$G bash scripts/prep_agent_inputs.sh $T > $L/prep.log 2>&1 || { echo "FAIL prep" >> $L/GATE; touch $L/READY; exit 1; }
touch $L/READY
G=$G W=12 timeout -k 60 3h bash scripts/run_baselines.sh $T > $L/baselines.log 2>&1
echo "E6 done"
