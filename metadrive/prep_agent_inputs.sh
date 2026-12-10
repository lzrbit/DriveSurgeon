#!/usr/bin/env bash
# Shared inputs for WSP editing runs on base policy <tag>: base-policy traces on 40 practice maps under the
# bias (sigma 2/4 by seed parity) and 200 source-domain expert demos as head inputs. ONE GPU ($G).
#   bash scripts/prep_agent_inputs.sh v3     then locally: harness/fetch_shared.sh v3
set -uo pipefail
TAG=${1:?usage: prep_agent_inputs.sh <tag>}
cd ${WSP_ROOT:-/opt/wsp-drive}/code && source env.sh
export OMP_NUM_THREADS=2
G=${G:-4}
D=$DATA_ROOT; B=$D/checkpoints/md_base_$TAG
J="bash scripts/gpu_jail.sh $G python"
mkdir -p $D/outputs/base_traces_$TAG/traces $D/datasets/agent_$TAG
timeout -k 60 1h $J scripts/md/rollout.py --head $B/head.npz --encoder $B/encoder.pt --seeds 10000:10040 --sigma 2,4 --workers ${W:-12} \
  --out $D/outputs/base_traces_$TAG/result.json --trace-dir $D/outputs/base_traces_$TAG/traces &
P=$!
rc=0
timeout -k 60 1h $J scripts/md/make_demos.py --data $D/datasets/md_bc_v2 --encoder $B/encoder.pt --episodes 200 --every 10 \
  --out $D/datasets/agent_$TAG/source_demos.npz || rc=1
wait $P || rc=1
[ -s $D/outputs/base_traces_$TAG/result.json ] && [ "$(ls $D/outputs/base_traces_$TAG/traces | wc -l)" -ge 30 ] \
  && [ -s $D/datasets/agent_$TAG/source_demos.npz ] || rc=1
echo "prep $TAG done rc=$rc"
exit $rc
