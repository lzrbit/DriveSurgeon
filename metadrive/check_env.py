"""Smoke test: one MetaDrive episode driven by the IDM expert with a 128x64 camera.

    python scripts/md/check_env.py --seed 0 --out $DATA_ROOT/outputs/md_check
Prints observation shapes, target points, speed, steps/s, the final info dict and the GPU(s) on which
this process holds a context, and saves two camera frames.
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from wspad.md_env import OUBias, episode_outcome, get_obs, make_env


def gpus_of_this_pid():
    pid = str(os.getpid())
    out = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
    return [line.strip() for line in out.splitlines() if f" {pid} " in line]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sigma", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from metadrive.policy.idm_policy import IDMPolicy

    env = make_env(a.seed, 1)
    t0 = time.time()
    obs, info = env.reset(seed=a.seed)
    t_reset = time.time() - t0
    expert = IDMPolicy(env.agent, a.seed)
    bias = OUBias(a.sigma, a.seed)
    print("obs keys", list(obs.keys()), {k: getattr(v, "shape", None) for k, v in obs.items()})
    steps, t1, tps = 0, time.time(), []
    frames = []
    while True:
        img, meas = get_obs(env, obs, bias.step() if a.sigma > 0 else None)
        tps.append(meas.tolist())
        if steps in (20, 120):
            frames.append(img.copy())
        act = np.asarray(expert.act(), dtype=np.float32)
        obs, r, term, trunc, info = env.step(act)
        steps += 1
        if term or trunc:
            break
    dt = time.time() - t1
    res = episode_outcome(a.seed, info, steps, env.config["horizon"])
    tps = np.asarray(tps)
    summary = {
        "reset_s": round(t_reset, 2), "steps": steps, "steps_per_s": round(steps / dt, 1),
        "img_shape": list(img.shape), "img_mean": float(img.mean()),
        "speed_mps_mean": float(tps[:, 0].mean()), "tp_x_range": [float(tps[:, 1].min()), float(tps[:, 1].max())],
        "tp_y_range": [float(tps[:, 2].min()), float(tps[:, 2].max())],
        "outcome": res.__dict__, "info_keys": sorted(info.keys()), "gpu_lines": gpus_of_this_pid(),
    }
    print(json.dumps(summary, indent=1, default=str))
    try:
        from PIL import Image
        for i, f in enumerate(frames):
            Image.fromarray(f).resize((512, 256)).save(out / f"frame_{a.seed}_{i}.png")
    except Exception as e:  # noqa: BLE001
        print("png error", e)
    env.close()


if __name__ == "__main__":
    main()
