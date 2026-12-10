#!/usr/bin/env bash
# Base-policy pipeline for the pilot (no traffic, route termination), all on ONE GPU ($G).
# Waits for the BC v2 collection, then: train v2 || collect target demos; calibrate v2 || DAgger round 1;
# train v3 on BC v2 + DAgger; calibrate v3. Logs to $DATA_ROOT/outputs/pipeline_v2/.
set -uo pipefail
cd ${WSP_ROOT:-/opt/wsp-drive}/code && source env.sh
export OMP_NUM_THREADS=2
G=${G:-4}
D=$DATA_ROOT
L=$D/outputs/pipeline_v2; mkdir -p $L
J="bash scripts/gpu_jail.sh $G python"
log() { echo "$(date '+%F %T') $*" | tee -a $L/pipeline.log; }

while [ ! -s $D/outputs/collect_bc_v2.log ]; do sleep 20; done
log "bc_v2 collection: $(tail -1 $D/outputs/collect_bc_v2.log)"

log "train v2 + collect target demos (5000:5400, sigma 2,4)"
$J scripts/md/train_bc.py --data $D/datasets/md_bc_v2 --out $D/checkpoints/md_base_v2 --epochs 10 > $L/train_v2.log 2>&1 &
P1=$!
mkdir -p $D/datasets/md_tgt_v2
$J scripts/md/collect.py --seeds 5000:5400 --workers 16 --noise 0.1 --steer-noise 0.1 --sigma 2,4 \
  --out $D/datasets/md_tgt_v2 > $L/collect_tgt_v2.log 2>&1 &
P2=$!
wait $P1; log "train v2 done: $(tail -2 $L/train_v2.log | head -1)"

log "calibrate v2 (calib pool: clean, s2, s4) + DAgger round 1 (1000:1400, beta 0.3)"
$J scripts/md/eval_heads.py --encoder $D/checkpoints/md_base_v2/encoder.pt --pool calib \
  --heads base_v2=$D/checkpoints/md_base_v2/head.npz --conditions clean,s2,s4 --workers 12 \
  --out-dir $D/outputs/calib_v2 > $L/calib_v2.log 2>&1 &
P3=$!
mkdir -p $D/datasets/md_dagger_v2_i1
$J scripts/md/dagger.py --encoder $D/checkpoints/md_base_v2/encoder.pt --head $D/checkpoints/md_base_v2/head.npz \
  --seeds 1000:1400 --beta 0.3 --workers 12 --out $D/datasets/md_dagger_v2_i1 > $L/dagger_i1.log 2>&1 &
P4=$!
wait $P2; log "target demos: $(tail -1 $L/collect_tgt_v2.log)"
wait $P4; log "dagger i1: $(tail -1 $L/dagger_i1.log)"

log "train v3 on bc_v2 + dagger_i1"
$J scripts/md/train_bc.py --data $D/datasets/md_bc_v2,$D/datasets/md_dagger_v2_i1 --out $D/checkpoints/md_base_v3 \
  --epochs 10 > $L/train_v3.log 2>&1
log "train v3 done: $(tail -2 $L/train_v3.log | head -1)"
wait $P3; log "calib v2: $(cat $L/calib_v2.log | tr '\n' ' ')"

log "calibrate v3"
$J scripts/md/eval_heads.py --encoder $D/checkpoints/md_base_v3/encoder.pt --pool calib \
  --heads base_v3=$D/checkpoints/md_base_v3/head.npz --conditions clean,s2,s4 --workers 20 \
  --out-dir $D/outputs/calib_v3 > $L/calib_v3.log 2>&1
log "calib v3: $(cat $L/calib_v3.log | tr '\n' ' ')"
log "PIPELINE DONE"
