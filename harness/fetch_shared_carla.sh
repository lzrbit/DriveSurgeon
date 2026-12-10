#!/usr/bin/env bash
# Copy the agent's shared inputs for CARLA WSP runs from the server (built there by carla/harness/prep_shared.sh) to
# ~/wspad_runs/_shared/<tag> and verify them against the server's SHA256SUMS. A few MB only.
#   harness/fetch_shared_carla.sh [tag=carla_s3]
set -euo pipefail
TAG="${1:-carla_s3}"
SRC="${WSP_ROOT:-/opt/wsp-drive}/data/outputs/carla_shared/$TAG"
DST="${WSP_RUNS:-$HOME/wspad_runs}/_shared/$TAG"
[ -e "$DST" ] && { echo "$DST exists"; exit 1; }
mkdir -p "$DST"
rsync -a -e "ssh -o BatchMode=yes" "${WSP_HOST:-gpu-server}:$SRC/" "$DST/"
(cd "$DST" && shasum -a 256 -c SHA256SUMS --quiet) && echo "fetched and verified: $DST"
