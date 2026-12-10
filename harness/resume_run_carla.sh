#!/usr/bin/env bash
# Resume the Codex session of a CARLA WSP run that the credits guard stopped (2026-11-16: the PI allowed credits after
# r1 had started; r1's watcher still runs the old "never spend credits" rule and stops the agent at 100% of the window).
# Same agent args as new_run_carla.sh, same workspace, same broker (restarted if it is not running), new supervisor and
# watcher (guard v3.1, credit floor in ~/wspad_runs/_lanes/CREDITS_ALLOWED.json).
#   harness/resume_run_carla.sh <run_id> [model] [effort]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; PY=${WSP_PY_PREFIX:-/opt/miniconda3}/bin/python3
RUN_ID=${1:?run id}; MODEL="${2:-gpt-6.1-sol}"; EFFORT="${3:-high}"; RUN="${WSP_RUNS:-$HOME/wspad_runs}/$RUN_ID"
[ -d "$RUN/workspace" ] || { echo "no run $RUN"; exit 1; }
"$PY" -c "import json,sys; sys.exit(1 if json.load(open('$RUN/broker/state.json')).get('submitted') else 0)" || { echo "run already submitted"; exit 1; }
for v in OPENAI_API_KEY CODEX_API_KEY CODEX_ACCESS_TOKEN ANTHROPIC_API_KEY; do [ -n "${!v:-}" ] && { echo "$v set; refusing"; exit 1; }; done
codex login status 2>&1 | grep -q "ChatGPT" || { echo "codex is not logged in with ChatGPT"; exit 1; }
"$PY" "$HERE/credits_guard.py" pids --run "$RUN" | grep -q . && { echo "agent of $RUN_ID still running"; exit 1; }
SID=$(grep -o "agent session log: .*" "$RUN/credits_guard.log" | head -1 | grep -oE '[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}' | tail -1)
[ -n "$SID" ] || { echo "no session id in credits_guard.log"; exit 1; }
"$PY" "$HERE/credits_guard.py" check || { echo "credits guard refused"; exit 4; }
if ! kill -0 "$(cat "$RUN/broker/pid" 2>/dev/null)" 2>/dev/null; then
  nohup "$PY" "$HERE/broker_carla.py" --run-dir "$RUN" >> "$RUN/broker/broker.log" 2>&1 & echo $! > "$RUN/broker/pid"; sleep 3
fi
PROFILE_FS="{\":minimal\"=\"read\", \":workspace_roots\"=\"write\", \"${WSP_PY_PREFIX:-/opt/miniconda3}\"=\"read\", \":slash_tmp\"=\"deny\", \"/private/tmp\"=\"deny\", \"/private/var/tmp\"=\"deny\", \"/dev/ttys*\"=\"deny\", \"$RUN/workspace/.claude\"=\"read\"}"
CODEX_ARGS=(exec --skip-git-repo-check -C "$RUN/workspace"
  -m "$MODEL" -c model_reasoning_effort="$EFFORT" -c 'web_search="disabled"'
  -c 'default_permissions="wspadagent"' -c "permissions.wspadagent.filesystem=$PROFILE_FS"
  -c 'permissions.wspadagent.network={enabled=false}'
  -c 'mcp_servers.node_repl.enabled=false' -c 'shell_environment_policy.inherit="core"'
  -c "shell_environment_policy.set={TMPPREFIX=\"$RUN/workspace/.tmp/zsh\"}"
  --disable multi_agent --disable apps --disable browser_use --disable browser_use_external --disable computer_use
  --disable in_app_browser --disable plugins --disable image_generation --disable remote_plugin
  --color never --json -o "$RUN/agent_last.md" resume "$SID")
PROMPT="Your session was interrupted by the harness (not by anything you did) and is now resumed. Continue the task in TASK.md where you left off: check bin/trial budget and NOTES.md, then go on. Finish by submitting with bin/trial submit and writing REPORT.md."
N=$(ls "$RUN"/agent_events*.jsonl | wc -l | tr -d ' ')
echo "$(date '+%F %T') resume $N of session $SID (guard v3.1)" >> "$RUN/resume.log"
SUPERVISOR="$("$PY" "$HERE/credits_guard.py" supervisor)"
rm -f "$RUN/credits_guard.pid"  # 2026-11-23: a stale pid of the previous watcher made the supervisor refuse to start codex
nohup env -u OPENAI_API_KEY -u CODEX_API_KEY -u CODEX_ACCESS_TOKEN -u ANTHROPIC_API_KEY \
  TMPDIR="$RUN/workspace/.tmp" perl -e "$SUPERVISOR" "$RUN/credits_guard.pid" codex "${CODEX_ARGS[@]}" "$PROMPT" \
  < /dev/null > "$RUN/agent_events_resume$N.jsonl" 2> "$RUN/agent_stderr_resume$N.log" &
AGENT=$!; echo $AGENT > "$RUN/agent_pid"
nohup perl -e 'setpgrp(0, 0); exec @ARGV or die "exec: $!"' "$PY" "$HERE/credits_guard.py" watch --pid "$AGENT" --run "$RUN" \
  >> "$RUN/credits_guard.log" 2>&1 &
for _ in $(seq 1 20); do grep -q "watching agent pid $AGENT " "$RUN/credits_guard.log" 2>/dev/null && break; sleep 1; done
grep -q "watching agent pid $AGENT " "$RUN/credits_guard.log" || { echo "watcher did not start"; kill -KILL -- "-$AGENT" 2>/dev/null; exit 5; }
nohup caffeinate -dimsu -w "$AGENT" > /dev/null 2>&1 &
echo "resumed $RUN_ID: agent pid $AGENT"
