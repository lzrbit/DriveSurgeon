#!/usr/bin/env bash
# E5 (Tier-0 noise floor): N random edits with the same support and per-tensor Frobenius norm as a run's final edit,
# evaluated on the sealed test pool (shift and clean). One GPU ($G).
#   bash scripts/e5_random_edits.sh <run_id> [N=10]
set -euo pipefail
RUN_ID=${1:?run id}; N=${2:-10}
cd ${WSP_ROOT:-/opt/wsp-drive}/code && source env.sh
export OMP_NUM_THREADS=2
G=${G:?set G to the project GPU}
D=$DATA_ROOT; B=$D/checkpoints/md_base_v2
H=$D/outputs/runs/$RUN_ID/final_eval/heads/final.npz
O=$D/outputs/e5_random_edits/$RUN_ID
mkdir -p $O
python scripts/md/random_edits.py --base $B/head.npz --edited $H --n $N --seed 0 --out-dir $O/heads
HEADS=$(for i in $(seq -f %02g 0 $((N - 1))); do printf 'rand_%s=%s ' $i $O/heads/rand_$i.npz; done)
timeout -k 60 3h bash scripts/gpu_jail.sh $G python scripts/md/eval_heads.py --encoder $B/encoder.pt --pool test --conditions shift,clean \
  --workers 16 --out-dir $O --heads $HEADS
echo "E5 done"
