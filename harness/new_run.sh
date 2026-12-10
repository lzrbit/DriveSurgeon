#!/usr/bin/env bash
# Start one WSP editing run: a fresh workspace, a frozen copy of the server code, the local broker, and the agent.
#   WSPAD_GPU=7 harness/new_run.sh <run_id> [model] [effort]   (editor: Codex CLI, ChatGPT login only)
#   WSPAD_DRY=1 ...                                     (everything except starting the agent)
#   WSPAD_PROMPT='...' ... _canary_x                     (harness self-test with a custom prompt)
#   WSPAD_GPU is required: an idle GPU not in WSPAD_FORBIDDEN_GPUS. Parallel runs may use different GPUs.
#   WSPAD_CLEAN_PRACTICE=1   condition E8: sigma-0 practice rollouts allowed (see below).
#   WSPAD_HARNESS_FIXES=1    harness v2.2 fixes (see below); off by default so E2/E8 replicates keep the v2.1 setup.
#   WSPAD_RETENTION=1        condition E9 "retention first" (implies the two switches above): broker v2.3 with a
#                            regression test on hidden clean frames; declare/submit refuse candidates that fail it.
#   Condition switches take exactly 1 (on) or 0 / unset (off); any other value is refused.
#   run_meta "harness": "v2" with broker_sha256 a733960c... is the hardened v2.1 harness of 2026-11-13.
# Workspaces live in ~/wspad_runs. The broker, its ledger and the archive sit outside the workspace.
# Shared inputs (base head, source demos, base traces) come from ~/wspad_runs/_shared/$WSPAD_TAG (default v2).
#
# Isolation (v2, 2026-11-13): the agent's commands run under a Codex permission profile that can READ only the
# platform/runtime paths (:minimal), /opt/miniconda3 (python, numpy, scipy, rg) and its workspace, can WRITE only
# its workspace (not workspace/.claude), cannot touch /tmp, /var/tmp or other terminals, inherits only core
# environment variables, and has no network. Other runs, ~/.codex, ~/.claude, ~/.ssh, the project folder
# and the rest of the home directory are unreadable (verified with `codex sandbox` and a canary file). Plugins,
# apps, browser/computer use, sub-agents and the user's node_repl MCP server are disabled. Known residual leak:
# file *names* can still be resolved from inode numbers (fsgetpath) and process names read (sysctl); contents
# cannot. Only a separate macOS user would close that.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
RUN_ID="${1:?usage: new_run.sh <run_id> [model] [effort]}"
MODEL="${2:-gpt-6-astra}"
EFFORT="${3:-high}"
ROOT="${WSP_RUNS:-$HOME/wspad_runs}"
TAG="${WSPAD_TAG:-v2}"
SHARED="$ROOT/_shared/$TAG"
PY=${WSP_PY_PREFIX:-/opt/miniconda3}/bin/python3
[[ "$RUN_ID" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "run id may contain only letters, digits, _ and -"; exit 1; }
# No default GPU: a stale default once pointed at a card someone else now uses.
GPU="${WSPAD_GPU:-}"
[[ "$GPU" =~ ^[0-7]$ ]] || { echo "set WSPAD_GPU to an idle GPU 0-7, not 2 or 3 (see CLAUDE.md)"; exit 1; }
case " ${WSPAD_FORBIDDEN_GPUS:-} " in *" $GPU "*) echo "GPU $GPU is off limits for this project"; exit 1 ;; esac
# Condition switches: exactly 1 (on) or 0 / unset (off). Anything else (e.g. "False" from a JSON plan) is refused.
flag() { local v="${!1:-}"; case "$v" in ''|0) echo 0 ;; 1) echo 1 ;; *) echo "$1 must be 1 or 0/unset, got '$v'" >&2; return 1 ;; esac; }
CLEAN_PRACTICE=$(flag WSPAD_CLEAN_PRACTICE) || exit 1
HARNESS_FIXES_ON=$(flag WSPAD_HARNESS_FIXES) || exit 1
RETENTION_ON=$(flag WSPAD_RETENTION) || exit 1
if [ "$RETENTION_ON" = 1 ]; then CLEAN_PRACTICE=1; HARNESS_FIXES_ON=1; fi
BROKER="$HERE/broker.py"
[ -d "$SHARED" ] || { echo "missing shared inputs $SHARED (run harness/fetch_shared.sh $TAG)"; exit 1; }
RUN="$ROOT/$RUN_ID"
[ -e "$RUN" ] && { echo "run exists: $RUN"; exit 1; }
# Subscription only: never run with API keys in the environment.
for v in OPENAI_API_KEY CODEX_API_KEY CODEX_ACCESS_TOKEN ANTHROPIC_API_KEY; do
  [ -n "${!v:-}" ] && { echo "$v is set in the environment; refusing (subscription only)"; exit 1; }
done
codex login status 2>&1 | grep -q "ChatGPT" || { echo "codex is not logged in with ChatGPT"; exit 1; }
# Credits guard, first check: before anything is created (run dir, server code copy, broker).
"$PY" "$HERE/credits_guard.py" check || { echo "credits guard refused to start the agent"; exit 4; }
if pgrep -f "harness/broker(_v23)?\.py --run-dir" > /dev/null; then
  echo "note: another broker is running (runs share GPU $GPU; fine, but expect slower rollouts)"
fi

mkdir -p "$RUN"/workspace/{cands,data,.tmp} "$RUN"/{broker,checkpoints,audit}
cp "$HERE/template/TASK.md" "$HERE/template/py" "$RUN/workspace/"
cp -R "$HERE/template/bin" "$RUN/workspace/"
printf '# Notes\n' > "$RUN/workspace/NOTES.md"
cp "$SHARED/head_base.npz" "$RUN/workspace/head_base.npz"
cp "$SHARED/head_base.npz" "$RUN/base_head.npz"
cp "$SHARED/source_demos.npz" "$RUN/workspace/data/"
cp -R "$SHARED/base_traces" "$RUN/workspace/data/"

# Condition E8 (WSPAD_CLEAN_PRACTICE=1): the agent may also roll out with a clean target point (sigma 0), inside the
# same budget. Only this run's TASK.md copy changes (the rollout line); the template stays the E2 version.
SIGMAS="[2.0, 4.0]"; CONDITION="E2"
if [ "$CLEAN_PRACTICE" = 1 ]; then
  SIGMAS="[0.0, 2.0, 4.0]"; CONDITION="E8_clean_practice"
  $PY - "$RUN/workspace/TASK.md" <<'PYEOF' || { echo "could not patch TASK.md for clean practice"; exit 1; }
import sys
p = sys.argv[1]; s = open(p).read()
a = "--sigma <2|4>`: closed-loop episodes"
b = "no repeated seed within a request."
assert s.count(a) == 1 and s.count(b) == 1
s = s.replace(a, "--sigma <0|2|4>`: closed-loop episodes")
s = s.replace(b, b + " Sigma 0 gives a clean target point (no bias), to check normal driving.")
open(p, "w").write(s)
PYEOF
fi

# Harness v2.2 fixes (WSPAD_HARNESS_FIXES=1). Off by default, so that replicates of E2/E8 keep the exact v2.1 setup.
#  - zsh writes here-document temp files under $TMPPREFIX (default /tmp/zsh), which the sandbox denies, so every
#    here-doc failed ("can't create temp file for here document"). Point TMPPREFIX into workspace/.tmp (already the
#    agent's TMPDIR); /tmp stays closed.
#  - TASK.md said a rollout that fails on the server costs no episodes; the v2.1 broker charges them.
HARNESS="v2"; HARNESS_FIXES="[]"; FIX_ARGS=()
if [ "$HARNESS_FIXES_ON" = 1 ]; then
  HARNESS="v2.2"; HARNESS_FIXES='["zsh_tmpprefix_in_workspace", "task_failed_rollout_wording"]'
  FIX_ARGS=(-c "shell_environment_policy.set={TMPPREFIX=\"$RUN/workspace/.tmp/zsh\"}")
  $PY - "$RUN/workspace/TASK.md" <<'PYEOF' || { echo "could not patch TASK.md for the v2.2 fixes"; exit 1; }
import sys
p = sys.argv[1]; s = open(p).read()
a = "A rollout that fails on the server still costs one request (but no episodes)."
assert s.count(a) == 1
s = s.replace(a, "A rollout that fails on the server still costs one request and its episodes (if the "
                 "connection to the server fails, nothing is charged; try again).")
open(p, "w").write(s)
PYEOF
fi

# Condition E9 (WSPAD_RETENTION=1, 2026-11-14): retention first. Broker v2.3 adds a free regression test that compares
# a candidate with the original head on hidden clean frames (the original head driving 60 maps outside every pool,
# ~/wspad_runs/_shared/<tag>/regress_clean.npz, never copied into the workspace); declare and submit refuse a
# candidate that fails it. Limits calibrated on 2026-11-14: the gated filters that kept 99-100% clean in closed loop
# sit at steer 0.012 / turn 0.021 / throttle 0.0025; every earlier repair (69-84% clean) sits at >= 0.033 / 0.072.
REGRESS_CFG=""
if [ "$RETENTION_ON" = 1 ]; then
  CONDITION="E9_retention"; BROKER="$HERE/broker_v23.py"
  REG_SET="$SHARED/regress_clean.npz"
  [ -f "$REG_SET" ] || { echo "missing regression set $REG_SET"; exit 1; }
  R_STEER=0.013; R_TURN=0.025; R_THR=0.005; R_MAX=60
  REGRESS_CFG=", \"regress\": {\"set\": \"$REG_SET\", \"max_steer_rmse\": $R_STEER, \"max_steer_rmse_turn\": $R_TURN, \"max_throttle_rmse\": $R_THR, \"max_requests\": $R_MAX}"
  $PY - "$RUN/workspace/TASK.md" "$RUN/workspace/bin/trial" "$R_STEER" "$R_TURN" "$R_THR" "$R_MAX" <<'E9EOF' || { echo "could not patch TASK.md/trial for E9"; exit 1; }
import sys
task, trial, r_steer, r_turn, r_thr, r_max = sys.argv[1:]
s = open(task).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
rep("**Goal:** edit the head so that the car reaches its destination under this bias, on maps it has never\n"
    "driven, while still driving well when the target point is clean.",
    "**Goal (two parts, in this order):**\n"
    "1. **Keep clean driving intact.** With a clean target point the original head reaches the destination on\n"
    "   essentially every map. Your final head must keep that: on unseen maps with clean target points it may\n"
    "   lose at most 2 percentage points of success compared with the original head. This is a hard requirement.\n"
    "2. Within that requirement, make the car reach its destination under the bias as often as possible, on maps\n"
    "   it has never driven.")
rep("Your final head will be scored on unseen maps (none of them are in the practice pool) at sigma in\n"
    "[2, 4] m, and also with clean target points (retention). You will not see those scores.",
    "Your final head will be scored on unseen maps (none of them are in the practice pool), first with clean\n"
    "target points (the hard requirement above) and then at sigma in [2, 4] m. You will not see those scores.")
a = ("- `bin/trial submit --cand <npz>` (free): your final answer, which also counts as your final declaration.\n"
     "  Only once; the run ends after it.\n")
rep(a, a + f"- `bin/trial regress --cand <npz>` (free, at most {r_max} per run): the regression test. It runs the candidate\n"
    "  and the original head on a fixed, hidden set of about 27,000 clean driving frames (the original head driving\n"
    "  60 maps outside your practice pool, with clean target points) and reports how far the candidate's outputs\n"
    "  move from the original's: steering RMSE over all frames and over turn frames, throttle RMSE, and the\n"
    f"  largest steering change. A candidate passes when steering RMSE <= {r_steer} overall and <= {r_turn} on turn\n"
    f"  frames, and throttle RMSE <= {r_thr}. **`declare` and `submit` refuse any candidate that fails it** (the\n"
    "  original head passes). Passing is necessary, not sufficient: check clean closed-loop driving with sigma-0\n"
    "  rollouts too.\n")
open(task, "w").write(s)
t = open(trial).read()
for a, b in (('ap.add_argument("kind", choices=["rollout", "replay", "declare", "submit", "budget"])',
              'ap.add_argument("kind", choices=["rollout", "replay", "declare", "submit", "budget", "regress"])'),
             ('if a.kind in ("declare", "submit") and not a.cand:', 'if a.kind in ("declare", "submit", "regress") and not a.cand:'),
             ("  bin/trial budget                                                 (free)\n",
              "  bin/trial budget                                                 (free)\n"
              "  bin/trial regress --cand cands/c1.npz                            (regression test vs the original head; free)\n")):
    assert t.count(a) == 1, a[:60]
    t = t.replace(a, b)
open(trial, "w").write(t)
E9EOF
fi

# Freeze the server code for this run: rollouts run in this copy, whatever happens to the live checkout.
RR="${WSP_ROOT:-/opt/wsp-drive}/data/outputs/runs/$RUN_ID"
CODE_SHA=$(ssh -o BatchMode=yes ${WSP_HOST:-gpu-server} "set -e; [ ! -e $RR ] || { echo exists >&2; exit 3; }; mkdir -p $RR; \
  rsync -a --exclude __pycache__ --exclude '*.pyc' ${WSP_ROOT:-/opt/wsp-drive}/code/ $RR/code/; \
  cd $RR/code && find . -type f \( -name '*.py' -o -name '*.sh' \) | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-64; \
  sha256sum ${WSP_ROOT:-/opt/wsp-drive}/data/checkpoints/md_base_$TAG/encoder.pt | cut -c1-64")
ENC_SHA=$(echo "$CODE_SHA" | sed -n 2p); CODE_SHA=$(echo "$CODE_SHA" | sed -n 1p)
[ ${#CODE_SHA} -eq 64 ] && [ ${#ENC_SHA} -eq 64 ] || { echo "code freeze failed"; exit 1; }

cat > "$RUN/broker/config.json" <<EOF
{"max_requests": 40, "max_episodes": 1000, "max_eps_per_request": 100, "max_replay_rows": 512,
 "practice_pool": [10000, 12000], "sigmas": $SIGMAS, "milestones": [0, 100, 200, 400, 800],
 "encoder": "${WSP_ROOT:-/opt/wsp-drive}/data/checkpoints/md_base_$TAG/encoder.pt", "tag": "$TAG",
 "remote_run_dir": "$RR", "remote_code": "$RR/code", "gpu": $GPU, "workers": 12$REGRESS_CFG}
EOF

PROFILE_FS="{\":minimal\"=\"read\", \":workspace_roots\"=\"write\", \"${WSP_PY_PREFIX:-/opt/miniconda3}\"=\"read\", \":slash_tmp\"=\"deny\", \"/private/tmp\"=\"deny\", \"/private/var/tmp\"=\"deny\", \"/dev/ttys*\"=\"deny\", \"$RUN/workspace/.claude\"=\"read\"}"
CODEX_ARGS=(exec --skip-git-repo-check -C "$RUN/workspace"
  -m "$MODEL" -c model_reasoning_effort="$EFFORT" -c 'web_search="disabled"'
  -c 'default_permissions="wspadagent"' -c "permissions.wspadagent.filesystem=$PROFILE_FS"
  -c 'permissions.wspadagent.network={enabled=false}'
  -c 'mcp_servers.node_repl.enabled=false' -c 'shell_environment_policy.inherit="core"'
  ${FIX_ARGS[@]+"${FIX_ARGS[@]}"}
  --disable multi_agent --disable apps --disable browser_use --disable browser_use_external --disable computer_use
  --disable in_app_browser --disable plugins --disable image_generation --disable remote_plugin
  --color never --json -o "$RUN/agent_last.md")

sha() { shasum -a 256 "$1" | cut -c1-64; }
$PY - "$RUN/run_meta.json" <<EOF
import json, sys
json.dump({"run_id": "$RUN_ID", "tag": "$TAG", "editor": "codex", "model": "$MODEL", "effort": "$EFFORT",
           "codex_version": "$(codex --version 2>/dev/null)", "started": "$(date '+%F %T')",
           "server_code_sha256": "$CODE_SHA", "broker_sha256": "$(sha "$BROKER")", "broker_file": "$(basename "$BROKER")",
           "task_sha256": "$(sha "$HERE/template/TASK.md")", "trial_sha256": "$(sha "$HERE/template/bin/trial")", "workspace_trial_sha256": "$(sha "$RUN/workspace/bin/trial")",
           "encoder_sha256": "$ENC_SHA", "config_sha256": "$(sha "$RUN/broker/config.json")",
           "head_base_sha256": "$(sha "$SHARED/head_base.npz")", "source_demos_sha256": "$(sha "$SHARED/source_demos.npz")",
           "base_traces_sha256": "$(cd "$SHARED/base_traces" && find . -type f | LC_ALL=C sort | xargs shasum -a 256 | shasum -a 256 | cut -c1-64)",
           "permissions_filesystem": '''$PROFILE_FS''', "harness": "$HARNESS", "harness_fixes": $HARNESS_FIXES,
           "condition": "$CONDITION", "gpu": $GPU,
           "workspace_task_sha256": "$(sha "$RUN/workspace/TASK.md")"}, open(sys.argv[1], "w"), indent=1)
EOF

nohup "$PY" "$BROKER" --run-dir "$RUN" > "$RUN/broker/broker.log" 2>&1 &
echo $! > "$RUN/broker/pid"
for _ in 1 2 3 4 5 6 7 8 9 10; do grep -q "broker watching" "$RUN/broker/broker.log" 2>/dev/null && break; sleep 1; done
kill -0 "$(cat "$RUN/broker/pid")" 2>/dev/null && grep -q "broker watching" "$RUN/broker/broker.log" \
  || { echo "broker failed to start:"; cat "$RUN/broker/broker.log"; exit 1; }

if [ -n "${WSPAD_DRY:-}" ]; then
  echo "dry run: broker up (pid $(cat "$RUN/broker/pid")), agent NOT started. codex args:"; printf ' %q' "${CODEX_ARGS[@]}"; echo
  exit 0
fi
PROMPT="Read TASK.md in this directory and carry out the task autonomously. Do not ask questions; nobody will answer. Keep NOTES.md updated as you go. Finish by submitting with bin/trial submit and writing REPORT.md."
PROMPT="${WSPAD_PROMPT:-$PROMPT}"   # only for harness self-tests (canary runs); real runs use the default
# Credits guard (v3, 2026-11-15), see harness/credits_guard.py:
#  - second check right before the launch; on refusal stop the broker that is already up;
#  - the agent runs under a small perl supervisor that leads its own process group, starts codex only after the
#    watcher has written its pid, and kills the whole group if the watcher vanishes;
#  - the watcher has its own process group too, so stopping whoever launched this run cannot kill it, and stopping
#    the watcher itself stops the agent.
stop_broker() { kill "$(cat "$RUN/broker/pid" 2>/dev/null)" 2>/dev/null || true; }
"$PY" "$HERE/credits_guard.py" check || { echo "credits guard refused to start the agent"; stop_broker; exit 4; }
SUPERVISOR="$("$PY" "$HERE/credits_guard.py" supervisor)" || { echo "cannot load the agent supervisor"; stop_broker; exit 4; }
nohup env -u OPENAI_API_KEY -u CODEX_API_KEY -u CODEX_ACCESS_TOKEN -u ANTHROPIC_API_KEY \
  TMPDIR="$RUN/workspace/.tmp" perl -e "$SUPERVISOR" "$RUN/credits_guard.pid" codex "${CODEX_ARGS[@]}" "$PROMPT" \
  < /dev/null > "$RUN/agent_events.jsonl" 2> "$RUN/agent_stderr.log" &
AGENT=$!
echo $AGENT > "$RUN/agent_pid"
nohup perl -e 'setpgrp(0, 0); exec @ARGV or die "exec: $!"' "$PY" "$HERE/credits_guard.py" watch --pid "$AGENT" --run "$RUN" \
  >> "$RUN/credits_guard.log" 2>&1 &
for _ in $(seq 1 20); do grep -q "watching agent pid $AGENT " "$RUN/credits_guard.log" 2>/dev/null && break; sleep 1; done
if ! grep -q "watching agent pid $AGENT " "$RUN/credits_guard.log" 2>/dev/null; then
  echo "credits watcher did not start; stopping the agent"; cat "$RUN/credits_guard.log" 2>/dev/null
  kill -KILL -- "-$AGENT" 2>/dev/null; stop_broker; exit 5
fi
nohup caffeinate -dimsu -w "$AGENT" > /dev/null 2>&1 &
echo "run $RUN_ID started: agent pid $AGENT, broker pid $(cat "$RUN/broker/pid")"
