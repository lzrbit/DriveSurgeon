#!/usr/bin/env bash
# Baselines for one base policy (tag v2/v3), on ONE GPU ($G), then the sealed-test evaluation table.
#   tmux new -d -s wspad-base "bash scripts/run_baselines.sh v3"
# F3: K-demo head fine-tunes (K=10, 50 target episodes) and the oracle (all target episodes) -- gradient,
#     target-domain expert labels, i.e. more information than the WSP editor gets.
# F1: target-point attenuation sweep on the editor's practice pool (5 x 100 episodes), best alpha kept.
# Eval: base + baselines on the test pool: shift (300 eps, sigma 2/4), clean (100), extrap sigma 7 (100).
set -uo pipefail
TAG=${1:?usage: run_baselines.sh <tag>}
cd ${WSP_ROOT:-/opt/wsp-drive}/code && source env.sh
export OMP_NUM_THREADS=2
G=${G:-4}; W=${W:-12}
D=$DATA_ROOT; B=$D/checkpoints/md_base_$TAG; O=$D/outputs/baselines_$TAG
mkdir -p $O/heads
J="bash scripts/gpu_jail.sh $G python"
log() { echo "$(date '+%F %T') $*" | tee -a $O/baselines.log; }

for k in 10 50; do
  timeout -k 60 30m $J scripts/md/train_head.py --encoder $B/encoder.pt --init $B/head.npz --data $D/datasets/md_tgt_v2:$k \
    --epochs 20 --out $O/heads/ft_k$k.npz > $O/ft_k$k.log 2>&1
done
timeout -k 60 30m $J scripts/md/train_head.py --encoder $B/encoder.pt --init $B/head.npz --data $D/datasets/md_tgt_v2 \
  --epochs 20 --out $O/heads/oracle.npz > $O/oracle.log 2>&1
log "F3 heads: $(ls $O/heads | tr '\n' ' ')"

timeout -k 60 1h $J scripts/md/tp_sweep.py --head $B/head.npz --encoder $B/encoder.pt --out-dir $O/tp_sweep \
  --seeds 10000:10100 --sigma 2,4 --workers $W > $O/tp_sweep.log 2>&1
cp $O/tp_sweep/best.npz $O/heads/f1_tp_best.npz
log "F1 sweep: $(tail -1 $O/tp_sweep.log)"

timeout -k 60 3h $J scripts/md/eval_heads.py --encoder $B/encoder.pt --pool test --workers $W --out-dir $O/eval_test \
  --heads base=$B/head.npz f1_tp=$O/heads/f1_tp_best.npz ft_k10=$O/heads/ft_k10.npz \
          ft_k50=$O/heads/ft_k50.npz oracle=$O/heads/oracle.npz > $O/eval_test.log 2>&1
log "eval done"; cat $O/eval_test.log | tee -a $O/baselines.log
