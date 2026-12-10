#!/usr/bin/env bash
# wsp-drive: run a CARLA client script against our own CARLA 0.9.15 started with -nullrhi (no GPU, no rendering),
# then stop only that server (our install path + our port).   bash with_nullrhi_carla.sh <port> <script.py> [args...]
set -u
P=${1:?port}; shift
CARLA=${WSP_ROOT:-/opt/wsp-drive}/data/sims/CARLA_0.9.15; E=${WSP_ROOT:-/opt/wsp-drive}/envs/lead; LOG=${WSP_ROOT:-/opt/wsp-drive}/data/sims/nullrhi_$P.log
(cd $CARLA && exec unshare --user --map-user=1000 --map-group=1000 ./CarlaUE4.sh -nullrhi -nosound -carla-rpc-port=$P -carla-streaming-port=$((P+1)) > $LOG 2>&1) &
sleep 40
PYTHONPATH=$CARLA/PythonAPI/carla OMP_NUM_THREADS=2 $E/bin/python "$@" --port $P; rc=$?
pkill -TERM -f "^$CARLA/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping CarlaUE4 .*-carla-rpc-port=$P " ; sleep 5
pkill -KILL -f "^$CARLA/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping CarlaUE4 .*-carla-rpc-port=$P " 2>/dev/null
exit $rc
