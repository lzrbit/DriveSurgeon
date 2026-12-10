#!/usr/bin/env bash
# Start one WSP editing run on CARLA / TFv6 (S3 practice routes): a fresh workspace, a frozen copy of the server code,
# the local broker (harness/broker_carla.py) and the agent (Codex CLI, ChatGPT login only). Written 2026-11-16 from
# harness/new_run.sh (MetaDrive); the agent isolation, the subscription-only checks and the credits guard v3
# (check before anything is created, check again right before launch, supervisor + watcher) are the same.
#   harness/new_run_carla.sh <run_id> [model] [effort]
#   WSPAD_DRY=1 ...            everything except starting the agent
#   WSPAD_PROMPT='...' ...     harness self-test with a custom prompt (canary runs)
#   WSPAD_HEAD_V2=1 WSPAD_KP_GATE=19 ...  r3 (2026-11-19): larger editable head; submit needs >=19 strict on all KP routes
# Budget (defaults, to be fixed with the PI before step 5): WSPAD_MAX_REQ (30), WSPAD_MAX_ROUTES (120 route runs),
# WSPAD_MAX_PER_REQ (20), WSPAD_MAX_GPUS (4 cards per rollout, one instance each, memory-headroom rule on the server).
# Regression limits: $SHARED/regress_limits.json (prereg section 7: fixed from the graded perturbation before any WSP
# run). Without it only WSPAD_DRY / WSPAD_PROMPT runs may start; the regress tool then reports numbers without limits.
# GPUs are never chosen here: trial.sh / pick_gpu.sh on the server pick cards (never a card in WSPAD_FORBIDDEN_GPUS, >= need + 10 GB free,
# one job of ours per card) for every request.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
RUN_ID="${1:?usage: new_run_carla.sh <run_id> [model] [effort]}"
MODEL="${2:-gpt-6.1-sol}"  # 2026-11-19 PI: cheaper model, not astra
EFFORT="${3:-high}"
ROOT="${WSP_RUNS:-$HOME/wspad_runs}"
TAG="${WSPAD_TAG:-carla_s3}"
SHARED="$ROOT/_shared/$TAG"
PY=${WSP_PY_PREFIX:-/opt/miniconda3}/bin/python3
BROKER="$HERE/broker_carla.py"; TEMPLATE="$HERE/${WSPAD_TEMPLATE:-template_carla}"  # 2026-11-18: template_carla_s7 for S7
[[ "$RUN_ID" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "run id may contain only letters, digits, _ and -"; exit 1; }
num() { local v="${!1:-$2}"; [[ "$v" =~ ^[0-9]+$ ]] || { echo "$1 must be a number" >&2; return 1; }; echo "$v"; }
MAX_REQ=$(num WSPAD_MAX_REQ 30); MAX_ROUTES=$(num WSPAD_MAX_ROUTES 120)
MAX_PER_REQ=$(num WSPAD_MAX_PER_REQ 20); MAX_GPUS=$(num WSPAD_MAX_GPUS 4)
for f in head_base.npz base_outcomes.json base_replay.npz practice_routes.txt server_paths.json; do
  [ -e "$SHARED/$f" ] || { echo "missing shared input $SHARED/$f (run harness/fetch_shared_carla.sh)"; exit 1; }
done
[ -d "$SHARED/routes" ] || { echo "missing $SHARED/routes"; exit 1; }
REG_LIMITS="null"
if [ -f "$SHARED/regress_limits.json" ]; then REG_LIMITS=$(cat "$SHARED/regress_limits.json")
elif [ -z "${WSPAD_DRY:-}" ] && [ -z "${WSPAD_PROMPT:-}" ]; then
  echo "no regress_limits.json: the regression limits must be fixed (prereg section 7) before a real run"; exit 1
fi
RUN="$ROOT/$RUN_ID"
[ -e "$RUN" ] && { echo "run exists: $RUN"; exit 1; }
# Subscription only: never run with API keys in the environment.
for v in OPENAI_API_KEY CODEX_API_KEY CODEX_ACCESS_TOKEN ANTHROPIC_API_KEY; do
  [ -n "${!v:-}" ] && { echo "$v is set in the environment; refusing (subscription only)"; exit 1; }
done
codex login status 2>&1 | grep -q "ChatGPT" || { echo "codex is not logged in with ChatGPT"; exit 1; }
# Credits guard, first check: before anything is created (run dir, server code copy, broker).
"$PY" "$HERE/credits_guard.py" check || { echo "credits guard refused to start the agent"; exit 4; }

mkdir -p "$RUN"/workspace/{cands,data,.tmp} "$RUN"/{broker,checkpoints,audit}
cp "$TEMPLATE/TASK.md" "$TEMPLATE/py" "$RUN/workspace/"
cp -R "$TEMPLATE/bin" "$RUN/workspace/"
printf '# Notes\n' > "$RUN/workspace/NOTES.md"
cp "$SHARED/head_base.npz" "$RUN/workspace/head_base.npz"
cp "$SHARED/head_base.npz" "$RUN/base_head.npz"
cp "$SHARED/base_outcomes.json" "$SHARED/base_replay.npz" "$RUN/workspace/data/"
[ -f "$SHARED/features.npz" ] && cp "$SHARED/features.npz" "$RUN/workspace/data/"  # r3: layer-5 FFN inputs
cp -R "$SHARED/routes" "$RUN/workspace/data/routes"

# Freeze the server code for this run: requests run in this copy (carla/harness), whatever happens to the checkout.
RR="${WSP_ROOT:-/opt/wsp-drive}/data/outputs/runs/$RUN_ID"
CODE_SHA=$(ssh -o BatchMode=yes ${WSP_HOST:-gpu-server} "set -e; [ ! -e $RR ] || { echo exists >&2; exit 3; }; mkdir -p $RR; \
  rsync -a --exclude __pycache__ --exclude '*.pyc' ${WSP_ROOT:-/opt/wsp-drive}/code/ $RR/code/; \
  cd $RR/code && find . -type f \( -name '*.py' -o -name '*.sh' \) | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-64")
[ ${#CODE_SHA} -eq 64 ] || { echo "code freeze failed"; exit 1; }

"$PY" - "$RUN/broker/config.json" "$SHARED" "$RR" "$MAX_REQ" "$MAX_ROUTES" "$MAX_PER_REQ" "$MAX_GPUS" "$REG_LIMITS" <<'EOF'
import json, sys
out, shared, rr, mreq, mroutes, mper, mgpus, lim = sys.argv[1:]
paths = json.load(open(shared + "/server_paths.json"))
routes = [l.strip() for l in open(shared + "/practice_routes.txt") if l.strip()]
json.dump({"max_requests": int(mreq), "max_episodes": int(mroutes), "max_eps_per_request": int(mper),
           "max_gpus": int(mgpus), "milestones": [0, 20, 40, 80],
           "practice_routes": routes, "p_dir": paths["p_dir"], "p_allowed": paths["p_allowed"],
           "p_frames": paths["p_frames"], "r_frames": paths["r_frames"],
           "remote_run_dir": rr, "remote_code": rr + "/code",
           "regress": {"max_requests": 40, "limits": json.loads(lim)}}, open(out, "w"), indent=1)
# 2026-11-19 (r3): head v2 (adds layer-5 FFN of the planning transformer) and the KP retention gate on submit
import hashlib, os
cfg = json.load(open(out))
if os.environ.get("WSPAD_HEAD_V2"):
    cfg["head_version"] = "v2"
if os.environ.get("WSPAD_KP_GATE"):
    kp = [r for r in routes if r.startswith("KP_")]
    cfg["kp_gate"] = {"routes": kp, "min_strict": int(os.environ["WSPAD_KP_GATE"]),
                      "base_sha": hashlib.sha256(open(shared + "/head_base.npz", "rb").read()).hexdigest()}
json.dump(cfg, open(out, "w"), indent=1)
EOF

# zsh here-documents need TMPPREFIX inside the workspace (harness v2.2 fix, always on here)
FIX_ARGS=(-c "shell_environment_policy.set={TMPPREFIX=\"$RUN/workspace/.tmp/zsh\"}")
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
           "codex_version": "$(codex --version 2>/dev/null)", "started": "$(date '+%F %T')", "sim": "carla",
           "server_code_sha256": "$CODE_SHA", "broker_sha256": "$(sha "$BROKER")", "broker_file": "$(basename "$BROKER")",
           "task_sha256": "$(sha "$TEMPLATE/TASK.md")", "trial_sha256": "$(sha "$TEMPLATE/bin/trial")",
           "config_sha256": "$(sha "$RUN/broker/config.json")", "head_base_sha256": "$(sha "$SHARED/head_base.npz")",
           "base_replay_sha256": "$(sha "$SHARED/base_replay.npz")", "base_outcomes_sha256": "$(sha "$SHARED/base_outcomes.json")",
           "permissions_filesystem": '''$PROFILE_FS''', "harness": "carla_v1", "condition": "${WSPAD_CONDITION:-wsp}",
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
