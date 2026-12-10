#!/usr/bin/env bash
# Run a command that can see only GPU <n> (container-style device isolation).
#   bash scripts/gpu_jail.sh 4 python scripts/md/collect.py ...
# Why: panda3d (MetaDrive's renderer) ignores egl-device-index on this host, because the NVIDIA/glvnd EGL
# reports EGL_EXT_device_base instead of EGL_EXT_device_enumeration, so it always renders on GPU 0.
# Here the device nodes of every other GPU are masked with /dev/null inside a PRIVATE mount namespace;
# nothing changes for other processes or users, and the masks vanish when the command exits.
# Mapping on this host (checked 2026-11-13): GPU i <-> /dev/nvidia$i, /dev/dri/card$((i+1)), renderD$((128+i)).
set -euo pipefail
G="${1:?usage: gpu_jail.sh <gpu> <command...>}"
shift
case " ${WSPAD_FORBIDDEN_GPUS:-} " in *" $G "*) echo "gpu_jail: GPU $G is in WSPAD_FORBIDDEN_GPUS" >&2; exit 2 ;; esac
case "$G" in
  [0-9]|[0-9][0-9]) ;;
  *) echo "gpu_jail: bad GPU index $G" >&2; exit 2 ;;
esac
# Inside the jail the only visible GPU is enumerated as device 0 (container-style), so CUDA must select 0.
# (Setting it to $G made CUDA see no device and PyTorch silently fell back to the CPU; fixed 2026-11-13.)
export CUDA_VISIBLE_DEVICES=0 EGL_DEVICE_ID=0 MUJOCO_EGL_DEVICE_ID=0 WSPAD_GPU_JAIL="$G"
exec unshare --mount --propagation private bash -c '
  G=$1; shift
  for i in 0 1 2 3 4 5 6 7; do
    [ "$i" = "$G" ] && continue
    mount --bind /dev/null /dev/nvidia$i
    mount --bind /dev/null /dev/dri/card$((i + 1))
    mount --bind /dev/null /dev/dri/renderD$((128 + i))
  done
  exec "$@"' gpu_jail "$G" "$@"
