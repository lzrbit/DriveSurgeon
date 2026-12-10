#!/usr/bin/env bash
# Evaluate one finished editing run on the sealed test pool: the final head and the milestone snapshots.
#   WSPAD_GPU=7 harness/eval_run.sh <run_id>                 (own tmux session on the server)
#   WSPAD_GPU=7 WSPAD_EVAL_QUEUE=1 harness/eval_run.sh <id>  (append a job to the server queue, scripts/queue_runner.sh)
#   WSPAD_GPU is required (an idle GPU 0-7, not 2 or 3): the GPU recorded in the run's config is only a hint, since
#   runs started before 2026-11-13 22:05 recorded GPU 4, which another user now has.
#   WSPAD_EVAL_QUEUE_DIR picks the queue (default ${WSP_ROOT:-/opt/wsp-drive}/data/queue; one queue per lane for parallel batches).
#   WORKERS (default 16): rollout workers of the evaluation.
# Heads with identical bytes are evaluated once (aliases.json records the duplicates, e.g. at_00800 = final).
# A run that never submitted is scored on its latest declared candidate as "final" (recorded in eval_meta.json).
set -euo pipefail
RUN_ID="${1:?usage: eval_run.sh <run_id>}"
RUN="${WSP_RUNS:-$HOME/wspad_runs}/$RUN_ID"
CFG="$RUN/broker/config.json"
PY=${WSP_PY_PREFIX:-/opt/miniconda3}/bin/python3
ENC=$($PY -c "import json;print(json.load(open('$CFG'))['encoder'])")
CFG_GPU=$($PY -c "import json;print(json.load(open('$CFG'))['gpu'])")
GPU="${WSPAD_GPU:-}"
[[ "$GPU" =~ ^[0-7]$ ]] || { echo "set WSPAD_GPU to an idle GPU 0-7, not 2 or 3 (the run was launched on $CFG_GPU)"; exit 1; }
case " ${WSPAD_FORBIDDEN_GPUS:-} " in *" $GPU "*) echo "GPU $GPU is off limits for this project"; exit 1 ;; esac
QDIR="${WSPAD_EVAL_QUEUE_DIR:-${WSP_ROOT:-/opt/wsp-drive}/data/queue}"
[[ "$QDIR" =~ ^${WSP_ROOT:-/opt/wsp-drive}/data/queue(_[A-Za-z0-9-]+)?$ ]] || { echo "bad WSPAD_EVAL_QUEUE_DIR: $QDIR"; exit 1; }
R=${WSP_ROOT:-/opt/wsp-drive}/data/outputs/runs/$RUN_ID/final_eval
retry() { local i; for i in 1 2 3 4 5; do "$@" && return 0; sleep 30; done; return 1; }
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=20 ${WSP_HOST:-gpu-server})
SEL=$(mktemp -d)
$PY - "$RUN/checkpoints" "$SEL" "$R" <<'EOF'
import hashlib, json, os, sys
ck, sel, R = sys.argv[1:]
names = [n for n in ("final.npz",) if os.path.exists(os.path.join(ck, n))]
final_from = "final.npz" if names else None
if not names and os.path.exists(os.path.join(ck, "declared_latest.npz")):
    names, final_from = ["declared_latest.npz"], "declared_latest.npz"
names += ["at_00000.npz"] if os.path.exists(os.path.join(ck, "at_00000.npz")) else []
names += sorted((n for n in os.listdir(ck) if n.startswith("at_") and n.endswith(".npz") and n != "at_00000.npz"),
                reverse=True)
seen, heads, aliases = {}, [], {}
for n in names:
    h = hashlib.sha256(open(os.path.join(ck, n), "rb").read()).hexdigest()
    label = "final" if n == final_from else n[:-4]
    if h in seen:
        aliases[label] = seen[h]
        continue
    seen[h] = label
    heads.append((label, n))
open(os.path.join(sel, "heads.txt"), "w").write(" ".join(f"{l}={R}/heads/{n}" for l, n in heads))
json.dump({"aliases": aliases, "final_from": final_from, "evaluated": [l for l, _ in heads]},
          open(os.path.join(sel, "aliases.json"), "w"), indent=1)
EOF
HEADS=$(cat "$SEL/heads.txt")
[ -n "${HEADS// /}" ] || { echo "no heads to evaluate in $RUN/checkpoints"; exit 1; }
echo "heads: $HEADS"
retry "${SSH[@]}" "mkdir -p $R/heads"
retry rsync -a "$RUN/checkpoints/" "${WSP_HOST:-gpu-server}:$R/heads/"
LIVE_SHA=$(retry "${SSH[@]}" "cd ${WSP_ROOT:-/opt/wsp-drive}/code && find . -type f \\( -name '*.py' -o -name '*.sh' \\) | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-64")
$PY - "$SEL/aliases.json" "$SEL/eval_meta.json" "$LIVE_SHA" <<'EOF'
import json, sys, time
m = json.load(open(sys.argv[1]))
m.update(live_code_sha256=sys.argv[3], prepared=time.strftime("%F %T"))
json.dump(m, open(sys.argv[2], "w"), indent=1)
EOF
retry rsync -a "$SEL/eval_meta.json" "${WSP_HOST:-gpu-server}:$R/eval_meta.json"
CMD="cd ${WSP_ROOT:-/opt/wsp-drive}/code && source env.sh && export OMP_NUM_THREADS=2 && timeout -k 60 3h bash scripts/gpu_jail.sh $GPU python scripts/md/eval_heads.py --encoder $ENC --pool test --workers ${WORKERS:-16} --out-dir $R --heads $HEADS > $R/eval.log 2>&1"
if [ -n "${WSPAD_EVAL_QUEUE:-}" ]; then
  printf '#!/usr/bin/env bash\nset -euo pipefail\n%s\n' "$CMD" > "$SEL/job.sh"
  JOB="$(date +%Y%m%d%H%M%S)_eval_$RUN_ID"
  retry "${SSH[@]}" "mkdir -p $QDIR/pending"
  retry rsync -a "$SEL/job.sh" "${WSP_HOST:-gpu-server}:$QDIR/pending/.$JOB.tmp"
  retry "${SSH[@]}" "[ ! -e $QDIR/pending/.$JOB.tmp ] || mv $QDIR/pending/.$JOB.tmp $QDIR/pending/$JOB.sh"
  echo "queued $JOB; results -> ${WSP_HOST:-gpu-server}:$R/table.json"
else
  ssh -o BatchMode=yes ${WSP_HOST:-gpu-server} "tmux new-session -d -s wspad-eval-$RUN_ID '$CMD'"
  echo "started; results -> ${WSP_HOST:-gpu-server}:$R/table.json"
fi
rm -rf "$SEL"
