#!/usr/bin/env bash
# Resume of pipeline_base_v2.sh after the CPU-training bug (2026-11-13 17:45). BC v2 (1000 eps) and target
# demos (400 eps) are already collected. Train v2 on the GPU; calibrate v2 || DAgger round 1; train v3 on
# BC v2 + DAgger; calibrate v3. ONE GPU ($G). Logs: $DATA_ROOT/outputs/pipeline_v2/.
set -uo pipefail
cd ${WSP_ROOT:-/opt/wsp-drive}/code && source env.sh
export OMP_NUM_THREADS=2
G=${G:-4}
D=$DATA_ROOT
L=$D/outputs/pipeline_v2; mkdir -p $L
J="bash scripts/gpu_jail.sh $G python"
log() { echo "$(date '+%F %T') $*" | tee -a $L/pipeline.log; }

log "RESUME (GPU training). target demos: $(tail -1 $L/collect_tgt_v2.log 2>/dev/null)"
$J scripts/md/train_bc.py --data $D/datasets/md_bc_v2 --out $D/checkpoints/md_base_v2 --epochs 10 \
  > $L/train_v2.log 2>&1 || { log "train v2 FAILED: $(tail -3 $L/train_v2.log)"; exit 1; }
log "train v2 done: $(grep epoch $L/train_v2.log | tail -1)"

log "calibrate v2 (calib pool: clean, s2, s4) || DAgger round 1 (1000:1400, beta 0.3)"
$J scripts/md/eval_heads.py --encoder $D/checkpoints/md_base_v2/encoder.pt --pool calib \
  --heads base_v2=$D/checkpoints/md_base_v2/head.npz --conditions clean,s2,s4 --workers 12 \
  --out-dir $D/outputs/calib_v2 > $L/calib_v2.log 2>&1 &
P3=$!
mkdir -p $D/datasets/md_dagger_v2_i1
$J scripts/md/dagger.py --encoder $D/checkpoints/md_base_v2/encoder.pt --head $D/checkpoints/md_base_v2/head.npz \
  --seeds 1000:1400 --beta 0.3 --workers 12 --out $D/datasets/md_dagger_v2_i1 > $L/dagger_i1.log 2>&1
log "dagger i1: $(tail -1 $L/dagger_i1.log)"

log "train v3 on bc_v2 + dagger_i1"
$J scripts/md/train_bc.py --data $D/datasets/md_bc_v2,$D/datasets/md_dagger_v2_i1 --out $D/checkpoints/md_base_v3 \
  --epochs 10 > $L/train_v3.log 2>&1 || { log "train v3 FAILED: $(tail -3 $L/train_v3.log)"; }
log "train v3 done: $(grep epoch $L/train_v3.log | tail -1)"
wait $P3; log "calib v2: $(cat $L/calib_v2.log | tr '\n' ' ')"

log "calibrate v3"
$J scripts/md/eval_heads.py --encoder $D/checkpoints/md_base_v3/encoder.pt --pool calib \
  --heads base_v3=$D/checkpoints/md_base_v3/head.npz --conditions clean,s2,s4 --workers 20 \
  --out-dir $D/outputs/calib_v3 > $L/calib_v3.log 2>&1
log "calib v3: $(cat $L/calib_v3.log | tr '\n' ' ')"
log "PIPELINE DONE"
