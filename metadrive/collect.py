"""Collect behaviour-cloning data in MetaDrive with the IDM expert and DART-style noise.

The executed action is expert + Gaussian noise (so the data covers recovery states); the recorded
label is the clean expert action. Target points are recorded clean (no localisation bias).

    python scripts/md/collect.py --seeds 0:400 --workers 16 --out $DATA_ROOT/datasets/md_bc_v1
Writes one npz per episode: img (T,64,128,3) uint8, meas (T,3), act (T,2), plus outcome json lines.
"""
import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np


def worker(args):
    seeds, out, noise, wid, sigmas, traffic, steer_noise = args
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    from metadrive.policy.idm_policy import IDMPolicy

    from wspad.md_env import OUBias, episode_outcome, get_obs, make_env

    env = make_env(min(seeds), max(seeds) - min(seeds) + 1, traffic_density=traffic)
    rng = np.random.default_rng(1000 + wid)
    rows = []
    for s in seeds:
        obs, info = env.reset(seed=s)
        expert = IDMPolicy(env.agent, s)
        sig = sigmas[s % len(sigmas)]
        bias = OUBias(sig, 7919 * s + 13) if sig > 0 else None
        imgs, meas, acts = [], [], []
        steps = 0
        while True:
            img, m = get_obs(env, obs, bias.step() if bias is not None else None)
            a = np.asarray(expert.act(), dtype=np.float32)
            imgs.append(img)
            meas.append(m)
            acts.append(a)
            eps = np.array([rng.normal(0, steer_noise), rng.normal(0, noise)], dtype=np.float32)
            a_exec = np.clip(np.clip(a, -1, 1) + eps, -1, 1)
            obs, r, term, trunc, info = env.step(a_exec)
            steps += 1
            if term or trunc:
                break
        res = episode_outcome(s, info, steps, env.config["horizon"])
        np.savez_compressed(Path(out) / f"ep_{s:06d}.npz", img=np.stack(imgs), meas=np.stack(meas),
                            act=np.stack(acts))
        rows.append(res.__dict__)
    env.close()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True, help="start:end (end exclusive)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--noise", type=float, default=0.1, help="throttle noise std (DART)")
    ap.add_argument("--steer-noise", type=float, default=None, help="steering noise std; default = --noise")
    ap.add_argument("--traffic", type=float, default=float(os.environ.get("WSPAD_TRAFFIC", "0")))
    ap.add_argument("--sigma", default="0", help="target-point bias recorded in meas; comma list by seed parity")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sigmas = [float(v) for v in a.sigma.split(",")]
    s0, s1 = map(int, a.seeds.split(":"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(s0, s1))
    chunks = [seeds[i::a.workers] for i in range(a.workers)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        sn = a.noise if a.steer_noise is None else a.steer_noise
        results = pool.map(worker, [(c, str(out), a.noise, i, sigmas, a.traffic, sn)
                                    for i, c in enumerate(chunks) if c])
    rows = [r for rs in results for r in rs]
    with open(out / "outcomes.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    sr = np.mean([r["success"] for r in rows])
    steps = sum(r["steps"] for r in rows)
    print(json.dumps({"episodes": len(rows), "expert_success": round(float(sr), 3), "frames": steps,
                      "minutes": round((time.time() - t0) / 60, 1),
                      "frames_per_s": round(steps / (time.time() - t0), 1)}))


if __name__ == "__main__":
    main()
