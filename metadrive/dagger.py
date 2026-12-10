"""DAgger data: the current policy drives (expert mixed in with prob. beta per step); IDM labels every state.

    bash scripts/gpu_jail.sh 4 python scripts/md/dagger.py --encoder ENC.pt --head HEAD.npz \
        --seeds 1000:1200 --beta 0.3 --workers 16 --out $DATA_ROOT/datasets/md_dagger_i1
Writes the same per-episode npz format as collect.py (clean target points, clipped expert labels).
"""
import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np


def worker(args):
    seeds, out, enc_path, head_path, beta, wid, traffic = args
    os.environ["OMP_NUM_THREADS"] = "2"
    import torch

    torch.set_num_threads(2)
    from metadrive.policy.idm_policy import IDMPolicy

    from wspad.md_env import episode_outcome, get_obs, make_env
    from wspad.model import Encoder, head_forward_np, head_input, load_head

    head = load_head(head_path)
    enc = Encoder()
    enc.load_state_dict(torch.load(enc_path, map_location="cpu"))
    enc.eval()
    env = make_env(min(seeds), max(seeds) - min(seeds) + 1, traffic_density=traffic)
    rng = np.random.default_rng(2000 + wid)
    rows = []
    for s in seeds:
        obs, info = env.reset(seed=s)
        expert = IDMPolicy(env.agent, s)
        imgs, meas, acts = [], [], []
        steps = 0
        while True:
            img, m = get_obs(env, obs, None)
            a_exp = np.clip(np.asarray(expert.act(), dtype=np.float32), -1, 1)
            with torch.no_grad():
                feat = enc(torch.from_numpy(img[None])).numpy()[0]
            a_pol = head_forward_np(head, head_input(feat, m)[None])[0]
            imgs.append(img)
            meas.append(m)
            acts.append(a_exp)
            a_exec = a_exp if rng.random() < beta else a_pol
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
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--beta", type=float, default=0.3)
    ap.add_argument("--traffic", type=float, default=float(os.environ.get("WSPAD_TRAFFIC", "0")))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s0, s1 = map(int, a.seeds.split(":"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(s0, s1))
    chunks = [seeds[i::a.workers] for i in range(a.workers)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(worker, [(c, str(out), a.encoder, a.head, a.beta, i, a.traffic)
                                for i, c in enumerate(chunks) if c])
    rows = [r for rs in res for r in rs]
    with open(out / "outcomes.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps({"episodes": len(rows), "run_success": round(float(np.mean([r["success"] for r in rows])), 3),
                      "frames": sum(r["steps"] for r in rows), "minutes": round((time.time() - t0) / 60, 1)}))


if __name__ == "__main__":
    main()
