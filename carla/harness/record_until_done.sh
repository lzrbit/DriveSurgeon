#!/usr/bin/env bash
# DriveSurgeon (2026-11-26): record_trial.sh, repeated on the routes that could not be evaluated (CARLA died, no
# connection) until every route has a result or MAX_ROUNDS is reached. Round k > 0 writes to <out_dir>_ne<k>.
#   bash record_until_done.sh <cand|base> <routes_dir> <allowed_list> <route_ids_csv> <out_dir> [max_gpus=4] [max_rounds=4]
set -uo pipefail
H=$(dirname "$(readlink -f "$0")"); PY=${WSP_ROOT:-/opt/wsp-drive}/envs/wspad/bin/python
CAND=$1; RD=$2; AL=$3; IDS=$4; OUT=$5; NG=${6:-4}; MAXR=${7:-4}
todo() {  # routes of $IDS without a "done" result in $OUT or $OUT_ne*
  $PY - "$OUT" "$IDS" <<'PY'
import glob, json, os, sys
out, ids = sys.argv[1], sys.argv[2].split(",")
done = set()
for d in [out] + sorted(glob.glob(out + "_ne*")):
    f = os.path.join(d, "outcomes.json")
    if os.path.exists(f) and os.path.getsize(f) > 2:
        done |= {k for k, v in json.load(open(f))["routes"].items() if v.get("state") == "done"}
print(",".join(r for r in ids if r not in done))
PY
}
for k in $(seq 0 $MAXR); do
  T=$(todo); [ -z "$T" ] && { echo "$(date '+%F %T') $(basename $OUT): all routes done"; exit 0; }
  D=$OUT; [ $k -gt 0 ] && D=${OUT}_ne$k
  [ -e "$D" ] && continue
  n=$(echo "$T" | tr ',' '\n' | wc -l); g=$(( n < NG ? n : NG ))
  echo "$(date '+%F %T') round $k: $n routes -> $(basename $D)"
  bash $H/record_trial.sh "$CAND" "$RD" "$AL" "$T" "$D" $g > "$D.log" 2>&1
  tail -1 "$D.log"
done
echo "$(date '+%F %T') $(basename $OUT): still missing: $(todo)"
