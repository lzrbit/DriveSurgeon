#!/usr/bin/env bash
# wsp-drive (2026-11-16): closed-loop rollout executor of the CARLA harness (replaces carla/carla_trial.sh, fixing the
# review findings: batch5 with taskset, absolute paths, no inherited WSPAD_* variables, per-trial port slots, override
# sha checked in every route's log). Runs TFv6 with a head override (or the base head) on a subset of an allowed route
# list, spread over up to MAX_GPUS cards (one instance per card, cards picked by after_then2.sh: never a card in WSPAD_FORBIDDEN_GPUS, memory
# headroom), then writes outcomes.json (summarize_batch rows; a route whose log does not show the expected override
# sha256 is "not_evaluable").
#   bash trial.sh <cand.npz|cand.pt|base> <routes_dir> <allowed_list> <route_ids_csv> <out_dir> [max_gpus=4]
set -uo pipefail
CAND=${1:?cand}; RD=$(readlink -f "${2:?routes dir}"); ALLOWED=$(readlink -f "${3:?allowed list}")
IDS=${4:?route ids}; OUTD=${5:?out dir}; MAXG=${6:-4}
H=$(dirname "$(readlink -f "$0")"); SM=${WSPAD_B2D_SCRIPTS:-${WSP_ROOT:-/opt/wsp-drive}/data/sims/smoke}  # where carla/b2d/*.sh are installed
PYL=${WSP_ROOT:-/opt/wsp-drive}/envs/lead/bin/python
[ -e "$OUTD" ] && { echo "out dir exists: $OUTD"; exit 2; }
mkdir -p "$OUTD" && OUTD=$(readlink -f "$OUTD")
NAME=$(basename "$OUTD"); [[ "$NAME" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "bad out dir name"; exit 2; }
B2D=${WSP_ROOT:-/opt/wsp-drive}/data/sims/b2d/clean_trial_$NAME
[ -e "$B2D" ] && { echo "batch dir exists: $B2D"; exit 2; }
# routes: a non-empty, duplicate-free subset of the allowed list, each with its route file
echo "$IDS" | tr ',' '\n' | grep . > "$OUTD/routes.txt"
[ -s "$OUTD/routes.txt" ] || { echo "no routes"; exit 2; }
[ "$(sort "$OUTD/routes.txt" | uniq -d | wc -l)" = 0 ] || { echo "duplicate routes"; exit 2; }
while read r; do
  grep -qxF "$r" "$ALLOWED" || { echo "route $r not allowed"; exit 2; }
  [ -f "$RD/$r.xml" ] || { echo "no route file for $r"; exit 2; }
done < "$OUTD/routes.txt"
unset WSPAD_DUMP_PLANNER WSPAD_HEAD_OVERRIDE WSPAD_TAG ROUTES_DIR
if [ "$CAND" = base ]; then SHA=base
else
  case "$CAND" in *.npz) EXT=npz;; *.pt) EXT=pt;; *) echo "cand must be .npz or .pt"; exit 2;; esac
  cp "$(readlink -f "$CAND")" "$OUTD/cand.$EXT" || exit 2
  SHA=$($PYL -I $H/headio.py check "$OUTD/cand.$EXT" | awk '{print $1}') || { echo "invalid head"; exit 2; }
  [ ${#SHA} = 64 ] || { echo "invalid head"; exit 2; }
  export WSPAD_HEAD_OVERRIDE="$OUTD/cand.$EXT"
fi
# port slot: 20 slots of 1000 ports from 40000, claimed with mkdir (atomic), released at exit
SLOTS=${WSP_ROOT:-/opt/wsp-drive}/data/sims/.wspad_trial_slots; mkdir -p $SLOTS; SLOT=
for s in $(seq 0 19); do mkdir $SLOTS/$s 2>/dev/null && { SLOT=$s; break; }; done
[ -n "$SLOT" ] || { echo "no free port slot"; exit 2; }
echo "$NAME $$" > $SLOTS/$SLOT/owner
PIDS=()
CARLA_BIN=${WSP_ROOT:-/opt/wsp-drive}/data/sims/CARLA_0.9.15/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping
cleanup() {
  for p in "${PIDS[@]}"; do pkill -TERM -P $p 2>/dev/null; kill -TERM $p 2>/dev/null; done
  sleep 3
  for i in $(seq 0 $((MAXG - 1))); do  # our CARLA servers of this slot only (install path + port)
    pkill -KILL -f "^$CARLA_BIN CarlaUE4 .*-carla-rpc-port=$((40000 + SLOT * 1000 + i * 100)) " 2>/dev/null
  done
  rm -rf $SLOTS/$SLOT
}
trap cleanup EXIT
N=$(wc -l < "$OUTD/routes.txt"); M=$(( N < MAXG ? N : MAXG ))
echo "$(date '+%F %T') trial $NAME: $N routes, up to $M GPUs, cand $SHA, slot $SLOT" > "$OUTD/trial.log"
for i in $(seq 0 $((M - 1))); do
  PB=$((40000 + SLOT * 1000 + i * 100))
  ( cd $SM && exec bash after_then2.sh - x 1 "ROUTES_DIR=$RD WSPAD_TAG=_trial_$NAME bash tfv6_batch7.sh {G} 1 $OUTD/routes.txt clean $PB" ) \
    >> "$OUTD/picker_$i.log" 2>&1 &
  PIDS+=($!)
done
# done when every route has an EVAL_EXIT line (pickers still waiting for a card are then stopped)
while true; do
  k=0; while read r; do grep -q "^EVAL_EXIT=" "$B2D/$r/eval.log" 2>/dev/null && k=$((k + 1)); done < "$OUTD/routes.txt"
  [ $k -ge $N ] && break
  alive=0; for p in "${PIDS[@]}"; do kill -0 $p 2>/dev/null && alive=1; done
  [ $alive = 0 ] && { echo "all pickers ended with $k/$N routes done" >> "$OUTD/trial.log"; break; }
  sleep 20
done
$PYL -I $H/../summarize_batch.py "$B2D" --routes "$OUTD/routes.txt" --json "$OUTD/raw.json" > /dev/null
$PYL -I - "$OUTD" "$B2D" "$SHA" <<'PY'
import json, os, re, sys
outd, b2d, sha = sys.argv[1:]
rows = json.load(open(os.path.join(outd, "raw.json")))["routes"]
for rid, r in rows.items():
    log = os.path.join(b2d, rid, "eval.log")
    txt = open(log, errors="ignore").read() if os.path.exists(log) else ""
    m = re.findall(r"WSPAD_HEAD_OVERRIDE applied: (\d+) tensors from \S+ sha256 ([0-9a-f]{64})", txt)
    ok = (not m) if sha == "base" else (bool(m) and all(n in ("8", "12") and s == sha for n, s in m))  # 2026-11-19: head v1 (8) or v2 (12) tensors
    if not ok and r.get("state") == "done":
        r.update(state="not_evaluable", why="override not confirmed in the route log")
json.dump({"cand_sha256": sha, "routes": rows}, open(os.path.join(outd, "outcomes.json"), "w"), indent=1)
done = [r for r in rows.values() if r.get("state") == "done"]
print(json.dumps({"routes": len(rows), "done": len(done), "strict_success": sum(r["strict_success"] for r in done)}))
PY
echo "$(date '+%F %T') trial $NAME finished" >> "$OUTD/trial.log"
