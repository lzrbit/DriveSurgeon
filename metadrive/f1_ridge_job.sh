#!/usr/bin/env bash
# F1-ridge (lenient-track no-LLM control): 9 scripted closed-form candidates (scripts/md/f1_ridge.py), each scored on
# the same 100 practice episodes (seeds 10000-10099, sigma 2/4 by parity; 900 episodes in all), the best evaluated on
# the sealed test pool (shift, clean, extrap). One GPU ($G); tag $T (default v2).
set -euo pipefail
cd ${WSP_ROOT:-/opt/wsp-drive}/code && source env.sh
export OMP_NUM_THREADS=2
G=${G:?set G to the project GPU}; T=${T:-v2}
D=$DATA_ROOT; B=$D/checkpoints/md_base_$T; O=$D/outputs/f1_ridge_$T
mkdir -p $O
python scripts/md/f1_ridge.py --head $B/head.npz --demos $D/datasets/agent_$T/source_demos.npz --out-dir $O > $O/build.log
for c in $O/cands/*.npz; do
  n=$(basename $c .npz)
  [ -s $O/practice_$n.json ] || timeout -k 60 30m bash scripts/gpu_jail.sh $G python scripts/md/rollout.py --head $c --encoder $B/encoder.pt \
    --seeds 10000:10100 --sigma 2,4 --workers 12 --out $O/practice_$n.json > $O/practice_$n.log 2>&1 || echo "practice rollout $n failed"
done
python3 - "$O" <<'PY'
import glob, json, os, sys
O = sys.argv[1]
meta = json.load(open(f"{O}/candidates.json"))
rows = []
for f in glob.glob(f"{O}/practice_*.json"):
    n = os.path.basename(f)[len("practice_"):-len(".json")]
    rows.append((json.load(open(f))["summary"]["success_rate"], -meta[n]["rel_change"], n))
rows.sort(reverse=True)
json.dump({"ranking": [{"cand": n, "practice_success": s, "rel_change": -c} for s, c, n in rows], "best": rows[0][2]},
          open(f"{O}/selection.json", "w"), indent=1)
print("best:", rows[0])
PY
BEST=$(python3 -c "import json;print(json.load(open('$O/selection.json'))['best'])")
cp $O/cands/$BEST.npz $O/f1_ridge_best.npz
timeout -k 60 2h bash scripts/gpu_jail.sh $G python scripts/md/eval_heads.py --encoder $B/encoder.pt --pool test --workers 16 \
  --out-dir $O/eval_test --heads f1_ridge=$O/f1_ridge_best.npz
echo "F1-ridge done ($BEST)"
