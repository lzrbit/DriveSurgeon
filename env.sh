# Source on the GPU server before running the MetaDrive / CARLA tools:  source env.sh
# Reads config/wsp.env if present (copy config/wsp.env.example), otherwise uses the defaults below.
export PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$PROJECT_ROOT/config/wsp.env" ] && source "$PROJECT_ROOT/config/wsp.env"
export WSP_ROOT="${WSP_ROOT:-/opt/wsp-drive}"
export DATA_ROOT="$WSP_ROOT/data"
mkdir -p "$DATA_ROOT"/{datasets,checkpoints,outputs,sims}

# Libraries read local model files only (set HF_HUB_OFFLINE=0 if your machine can reach the Hugging Face hub).
export HF_HOME="${HF_HOME:-$DATA_ROOT/sims/hf_home}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

# MetaDrive / CARLA tools environment.
PROJECT_VENV="$WSP_ROOT/envs/wspad"
[ -f "$PROJECT_VENV/bin/activate" ] && source "$PROJECT_VENV/bin/activate"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"   # the wspad/ package

# Headless rendering. MetaDrive (panda3d) uses EGL; run it through metadrive/gpu_jail.sh <gpu> so it renders on the
# chosen card. CARLA (UE4, -RenderOffScreen) ignores CUDA_VISIBLE_DEVICES and picks its card with -graphicsadapter=<n>.
export PYOPENGL_PLATFORM=egl

# Pick idle GPUs (memory < 2 GB used, utilisation < 10 %), skipping WSPAD_FORBIDDEN_GPUS:  pick_gpus 2
pick_gpus() {
  local n="${1:-1}" ids
  ids=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F', ' -v bad=" ${WSPAD_FORBIDDEN_GPUS:-} " 'index(bad, " " $1 " ") == 0 && $2 < 2000 && $3 < 10 {print $1}' |
        head -n "$n" | paste -sd, -)
  if [ "$(echo "$ids" | tr ',' '\n' | grep -c .)" -lt "$n" ]; then
    echo "pick_gpus: wanted $n idle GPUs, found '${ids}'" >&2; return 1
  fi
  export CUDA_VISIBLE_DEVICES="$ids" EGL_DEVICE_ID="${ids%%,*}"
  echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
}
export -f pick_gpus
