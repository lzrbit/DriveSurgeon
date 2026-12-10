#!/usr/bin/env bash
# Copy the small files of the recorded re-runs from the GPU server (light per-step dumps, outcomes, infractions)
# into paper/data/rec/ of the current directory. Videos stay on the server.
#   WSP_HOST=<ssh alias> WSP_ROOT=<install root on the server> bash analysis/rec_sync.sh
set -euo pipefail
H=${WSP_HOST:-gpu-server}; RT=${WSP_ROOT:-/opt/wsp-drive}
R=$RT/data/outputs/recordings; B=$RT/data/sims/b2d
mkdir -p paper/data/rec
rsync -a --prune-empty-dirs --include='rec_*/' --include='rec_*/light/***' --include='rec_*/outcomes.json' \
  --include='rec_*/routes.txt' --exclude='*' "$H:$R/" paper/data/rec/
for d in paper/data/rec/rec_*; do t=$(basename "$d"); mkdir -p "$d/routes"
  rsync -a --prune-empty-dirs --include='*/' --include='infractions.json' --include='checkpoint_endpoint.json' \
    --exclude='*' "$H:$B/clean_trial_$t/" "$d/routes/" 2>/dev/null || true; done
# spawn line of the cut-in car per trial and route ("WSPAD S7: <model> at (x, y), ..."), used to identify it in the dumps
ssh "$H" "cd $B && for d in clean_trial_rec_*/S7_*; do l=\$(grep -m1 'WSPAD S7:' \$d/eval.log 2>/dev/null); \
  [ -n \"\$l\" ] && printf '%s\t%s\t%s\n' \"\${d%%/*}\" \"\${d##*/}\" \"\$l\"; done" > paper/data/rec/s7spawn.tsv
du -sh paper/data/rec; wc -l paper/data/rec/s7spawn.tsv
