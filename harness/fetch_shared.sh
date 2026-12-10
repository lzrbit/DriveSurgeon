#!/usr/bin/env bash
# Copy the shared inputs of every editing run from the server to ~/wspad_runs/_shared/<tag>.
#   harness/fetch_shared.sh v1
# Expects on the server: checkpoints/md_base_<tag>/{head.npz,encoder.pt}, datasets/agent_<tag>/source_demos.npz,
# outputs/base_traces_<tag>/{result.json,traces/}.
set -euo pipefail
TAG="${1:-v1}"
D=${WSP_ROOT:-/opt/wsp-drive}/data
L="${WSP_RUNS:-$HOME/wspad_runs}/_shared/$TAG"
mkdir -p "$L/base_traces"
rsync -a "${WSP_HOST:-gpu-server}:$D/checkpoints/md_base_$TAG/head.npz" "$L/head_base.npz"
rsync -a "${WSP_HOST:-gpu-server}:$D/datasets/agent_$TAG/source_demos.npz" "$L/source_demos.npz"
rsync -a "${WSP_HOST:-gpu-server}:$D/outputs/base_traces_$TAG/traces/" "$L/base_traces/"
python3 - "$D" "$L" "$TAG" <<'EOF'
import json, subprocess, sys
D, L, TAG = sys.argv[1:]
r = subprocess.run(["ssh", __import__("os").environ.get("WSP_HOST", "gpu-server"), f"cat {D}/outputs/base_traces_{TAG}/result.json"], capture_output=True, text=True)
res = json.loads(r.stdout)
brief = {"summary": {k: res["summary"][k] for k in ("episodes", "success_rate", "mean_route_completion", "reasons")},
         "sigma_by_seed_parity": res["sigma"],
         "episodes": [{k: e[k] for k in ("seed", "sigma", "success", "reason", "steps", "route_completion",
                                         "line_contact_steps") if k in e} for e in res["episodes"]]}
open(f"{L}/base_traces/summary.json", "w").write(json.dumps(brief, indent=1))
print(json.dumps(brief["summary"]))
EOF
ls -la "$L" "$L/base_traces" | head -20
