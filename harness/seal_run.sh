#!/usr/bin/env bash
# Close a finished editing run for audit: stop its broker, copy the run's Codex session logs into <run>/audit,
# write a sha256 manifest of everything, and make the run directory read-only.
#   harness/seal_run.sh <run_id>
set -euo pipefail
RUN_ID="${1:?usage: seal_run.sh <run_id>}"
RUN="${WSP_RUNS:-$HOME/wspad_runs}/$RUN_ID"
[ -d "$RUN" ] || { echo "no run $RUN"; exit 1; }
LEFT=$(${WSP_PY_PREFIX:-/opt/miniconda3}/bin/python3 "$(cd "$(dirname "$0")" && pwd)/credits_guard.py" pids --run "$RUN" 2>&1) || LEFT="? ($LEFT)"
if { [ -f "$RUN/agent_pid" ] && kill -0 "$(cat "$RUN/agent_pid")" 2>/dev/null; } || [ -n "$LEFT" ]; then
  touch "$RUN/broker/STOP" 2>/dev/null || true
  echo "the agent (supervisor or codex: ${LEFT:-supervisor}) is still running; not sealing"; exit 1
fi
touch "$RUN/broker/STOP"
if ! grep -q '"submitted": true' "$RUN/broker/state.json" 2>/dev/null; then
  # an unsubmitted run may still have a rollout in flight on the server: stop only process groups whose command
  # line names this run (a pgid number alone could have been reused by someone else's process)
  RR=$(${WSP_PY_PREFIX:-/opt/miniconda3}/bin/python3 -c "import json;print(json.load(open('$RUN/broker/config.json'))['remote_run_dir'])")
  ssh -o BatchMode=yes -o ConnectTimeout=20 ${WSP_HOST:-gpu-server} "for f in $RR/*/a*/pgid; do p=\$(cat \$f 2>/dev/null); [ -n \"\$p\" ] && grep -qa 'outputs/runs/$RUN_ID/' /proc/\$p/cmdline 2>/dev/null && kill -TERM -- -\$p 2>/dev/null; done; true" || true
fi
BP=$(cat "$RUN/broker/pid" 2>/dev/null || true)
if [ -n "$BP" ] && kill -0 "$BP" 2>/dev/null; then
  grep -q '"submitted": true' "$RUN/broker/state.json" || { echo "run not submitted; stopping broker anyway"; kill "$BP"; }
  for _ in $(seq 1 10); do kill -0 "$BP" 2>/dev/null || break; sleep 1; done
  kill -0 "$BP" 2>/dev/null && kill "$BP"
fi
mkdir -p "$RUN/audit"
# Codex session logs of this run (they name the workspace as cwd).
find "$HOME/.codex/sessions" -name 'rollout-*.jsonl' -newer "$RUN/run_meta.json" -print0 2>/dev/null |
  while IFS= read -r -d '' f; do
    if head -c 20000 "$f" | grep -qF "$RUN/workspace"; then cp -p "$f" "$RUN/audit/"; echo "session log: $(basename "$f")"; fi
  done
chmod -R u+rX "$RUN" 2>/dev/null || true   # the agent may have chmod'ed its own files
(cd "$RUN" && find . -type f ! -path './audit/manifest.sha256' -print0 | LC_ALL=C sort -z | xargs -0 shasum -a 256) \
  > "$RUN/audit/manifest.sha256" || echo "warning: some files could not be hashed (see manifest)"
chmod -R a-w "$RUN"
echo "sealed $RUN ($(wc -l < "$RUN/audit/manifest.sha256") files in manifest)"
