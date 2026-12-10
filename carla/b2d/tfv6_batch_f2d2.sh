#!/usr/bin/env bash
# Batch closed-loop evaluation of TFv6 (vision-only, single seed) on Bench2Drive routes, several CARLA instances on ONE
#   tfv6_batch4.sh = tfv6_batch3.sh + per-process CPU thread cap (2 threads) - 2026-11-15.
#   tfv6_batch5.sh (2026-11-15 18:30, after the code review): no --resume flag (Bench2Drive parses it with type=bool, so =False meant True); each instance pinned to 4 cores (taskset; the thread cap alone did not hold); no kill of a possibly reused PID; refuses an unreadable or empty route list.
# idle GPU. Workers claim routes from a shared list, so a slow route never blocks the others.
#   bash tfv6_batch.sh <gpu> <n_instances> <routes_list> <cond> <port_base> [agent_config_dir]
#   WSPAD_TAG (env, optional) is appended to the output dir name, e.g. _rep1 for a repeat of a condition.
#   tfv6_batch3 (2026-11-15): same as tfv6_batch2 plus env CARLA_DIR (server install, e.g. the Fail2Drive build), WALL_MIN (per-route wall cap, default 30) and LB_TIMEOUT (leaderboard client timeout, default 300).
#   ROUTES_DIR (env, optional): folder with <route_id>.xml files (default: LEAD bench2drive routes).
#   cond: clean | gnss<sigma> (e.g. gnss4: GNSS slow drift, OU sigma 4 m) | dyn_m<mass>_f<friction>_b<brake> (multipliers)
# Results: $DATA_ROOT/sims/b2d/<cond>/<route>/checkpoint_endpoint.json ; summary via b2d_summary.py
#   tfv6_batch6.sh (2026-11-16 16:10, main session): batch5 reused one CARLA server per worker for all routes, so after a
#   CARLA crash ("GameThread timed out waiting for RenderThread") every later route on that worker failed after the 300 s
#   client timeout. Now: CARLA log per GPU/port; before each route the server must be alive; after a route that ends with
#   "Failed to connect" the server is restarted and the route goes to $Q/retry (re-queued by hand). After 3 crashes in a
#   row the worker gives up (the card is probably starved) and writes $OUT/gave_up_G<g>_P<port>.
#   tfv6_batch7.sh (2026-11-16 18:40, for harness trials): a route that hit a CARLA crash goes back to the front of the
#   queue once (a second crash on the same route leaves it in $Q/retry), so a trial loses no route to one bad start.
#   tfv6_batch_f2d.sh (2026-11-17, main session): batch7 for the Fail2Drive benchmark (evaluation only, its Rule 1):
#   the Fail2Drive CARLA build, Fail2Drive's own leaderboard and scenario_runner (LEAD 730bc1a subset, unmodified),
#   IS_BENCH2DRIVE=0 as in LEAD's scripts/eval_fail2drive.sh, routes from lead/data/benchmark_routes/fail2drive.
#   (2026-11-17 18:30) a "time-out ... while waiting for the simulator" also counts as a CARLA crash (restart + re-queue once).
set -uo pipefail
# 2026-11-15 16:20: cap CPU threads per process (PyTorch/MKL/OpenBLAS default to all 96 cores; 3 instances per GPU overloaded the shared server)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
G=${1:?gpu}; N=${2:?instances}; LIST=${3:?routes list}; COND=${4:?cond}; PB=${5:?port base}
AGENT_CFG=${6:-${WSP_ROOT:-/opt/wsp-drive}/data/checkpoints/tfv6_visiononly}
case " ${WSPAD_FORBIDDEN_GPUS:-} " in *" $G "*) echo "GPU $G is off limits"; exit 1;; esac
# 2026-11-15 20:20 (PI): may share a GPU with others' jobs if enough memory stays free: WSPAD_SHARE=1 needs
# free >= N*WSPAD_INST_MIB (9000) + WSPAD_MARGIN_MIB (10000); otherwise the GPU must be idle
read MEM TOT UTIL < <(nvidia-smi -i $G --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits | tr -d ",")
NEED=$(( N * ${WSPAD_INST_MIB:-9000} + ${WSPAD_MARGIN_MIB:-10000} ))
if [ "${WSPAD_SHARE:-0}" = 1 ]; then
  [ $((TOT - MEM)) -ge $NEED ] || { echo "GPU $G: only $((TOT - MEM)) MiB free, need $NEED; not starting"; exit 3; }
else
  [ "$MEM" -lt 1000 ] && [ "$UTIL" -lt 10 ] || { echo "GPU $G busy (${MEM} MiB, ${UTIL}%); not starting"; exit 3; }
fi
LEAD=${WSP_ROOT:-/opt/wsp-drive}/data/sims/lead; CARLA=${CARLA_DIR:-${WSP_ROOT:-/opt/wsp-drive}/data/sims/fail2drive}; E=${WSP_ROOT:-/opt/wsp-drive}/envs/lead
OUT=${WSP_ROOT:-/opt/wsp-drive}/data/sims/b2d/${COND}${WSPAD_TAG:-}; mkdir -p $OUT; Q=$OUT/.queue; mkdir -p $Q
[ -f $Q/todo ] || cp "$LIST" $Q/todo || { echo "cannot read $LIST"; exit 2; }
[ -s $Q/todo ] || { echo "empty route list"; exit 2; }
SIGMA=0; DM=1; DF=1; DB=1
case "$COND" in gnss*) SIGMA=${COND#gnss};; clean) ;;
  dyn_m*_f*_b*) x=${COND#dyn_m}; DM=${x%%_f*}; x=${x#*_f}; DF=${x%%_b*}; DB=${x#*_b};;
  *) echo "unknown cond $COND"; exit 1;; esac
claim() { flock $Q/lock bash -c 'r=$(head -1 '"$Q"'/todo); [ -n "$r" ] && sed -i 1d '"$Q"'/todo; echo "$r"'; }
worker() {
  local k=$1 P=$((PB + 100 * $1)) C0=$(( (G * 12 + $1 * 4) % 96 )); local CORES=$C0-$((C0 + 3))
  local cpid fails=0
  start_carla() {
    pkill -KILL -f "^$CARLA/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping CarlaUE4 .*-carla-rpc-port=$P " 2>/dev/null; sleep 3
    (cd $CARLA && exec taskset -c $CORES unshare --user --map-user=1000 --map-group=1000 ./CarlaUE4.sh -RenderOffScreen -nosound \
       -graphicsadapter=$G -carla-rpc-port=$P -carla-streaming-port=$((P+1)) >> $OUT/carla_G${G}_P${P}.log 2>&1) &
    cpid=$!; sleep 30; }
  alive() { pgrep -f "^$CARLA/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping CarlaUE4 .*-carla-rpc-port=$P " >/dev/null; }
  start_carla
  while true; do
    alive || { echo "$(date '+%F %T') inst $k: CARLA on G$G P$P not running; restarting" >> $OUT/progress.log; start_carla; }
    local RID; RID=$(claim); [ -z "$RID" ] && break
    local D=$OUT/$RID; mkdir -p $D
    local T0=$(date +%s)
    ( cd $LEAD
      export PYTHONPATH=${WSP_ROOT:-/opt/wsp-drive}/data/sims/src/lead_730bc1a/3rd_party/fail2drive/leaderboard:${WSP_ROOT:-/opt/wsp-drive}/data/sims/src/lead_730bc1a/3rd_party/fail2drive/scenario_runner:$LEAD:$CARLA/PythonAPI/carla
      export SCENARIO_RUNNER_ROOT=${WSP_ROOT:-/opt/wsp-drive}/data/sims/src/lead_730bc1a/3rd_party/fail2drive/scenario_runner LEADERBOARD_ROOT=${WSP_ROOT:-/opt/wsp-drive}/data/sims/src/lead_730bc1a/3rd_party/fail2drive/leaderboard
      export IS_BENCH2DRIVE=0 PLANNER_TYPE=only_traj SAVE_PATH=$D/ PYTHONUNBUFFERED=1 LEAD_PROJECT_ROOT=$LEAD BENCHMARK_ROUTE_ID=$RID
      export HF_HOME=${WSP_ROOT:-/opt/wsp-drive}/data/sims/hf_home HF_HUB_OFFLINE=1 PATH=$E/bin:$PATH CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G
      export WSPAD_GNSS_SIGMA=$SIGMA WSPAD_GNSS_SALT=calib WSPAD_DYN_MASS=$DM WSPAD_DYN_FRICTION=$DF WSPAD_DYN_BRAKE=$DB
      timeout -k 30 ${WALL_MIN:-30}m taskset -c $CORES $E/bin/python ${WSP_ROOT:-/opt/wsp-drive}/data/sims/src/lead_730bc1a/3rd_party/fail2drive/leaderboard/leaderboard/leaderboard_evaluator.py \
        --routes=${ROUTES_DIR:-$LEAD/data/benchmark_routes/fail2drive}/$RID.xml --track=SENSORS --checkpoint=$D/checkpoint_endpoint.json \
        --agent=$LEAD/lead/inference/sensor_agent.py --agent-config=$AGENT_CFG --debug=0 --record=None \
        --port=$P --traffic-manager-port=$((P+50)) --timeout=${LB_TIMEOUT:-300} --traffic-manager-seed=0 --repetitions=1 > $D/eval.log 2>&1
      echo "EVAL_EXIT=$? WALL_S=$(( $(date +%s) - T0 )) GPU=$G INST=$k" >> $D/eval.log )
    echo "$(date '+%F %T') inst $k route $RID done in $(( $(date +%s) - T0 )) s" >> $OUT/progress.log
    if grep -qE "Failed to connect to CARLA server|time-out of [0-9]+ms while waiting for the simulator" $D/eval.log; then
      fails=$((fails + 1)); mv $D $OUT/.crashed_${RID}_$(date +%s)
      if grep -qxF "$RID" $Q/requeued 2>/dev/null; then echo "$RID" >> $Q/retry
      else echo "$RID" >> $Q/requeued; flock $Q/lock bash -c "sed -i \"1i $RID\" $Q/todo 2>/dev/null; [ -s $Q/todo ] || echo $RID > $Q/todo"; fi
      echo "$(date '+%F %T') inst $k: CARLA crash on $RID (G$G P$P, $fails in a row); restarting" >> $OUT/progress.log
      if [ $fails -ge 3 ]; then touch $OUT/gave_up_G${G}_P${P}; echo "$(date '+%F %T') inst $k gives up G$G" >> $OUT/progress.log; break; fi
      start_carla
    else fails=0; fi
  done
  pkill -TERM -f "^$CARLA/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping CarlaUE4 .*-carla-rpc-port=$P " 2>/dev/null; sleep 5
  pkill -KILL -f "^$CARLA/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping CarlaUE4 .*-carla-rpc-port=$P " 2>/dev/null
}
for k in $(seq 0 $((N - 1))); do worker $k & sleep 20; done
wait
echo "$(date '+%F %T') batch $COND on GPU $G finished" >> $OUT/progress.log
