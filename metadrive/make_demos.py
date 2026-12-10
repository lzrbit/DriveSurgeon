"""Turn source-domain expert episodes into the agent's 'source demos' file (head inputs + expert actions).

    python scripts/md/make_demos.py --data $DATA_ROOT/datasets/md_bc_v1 --encoder ENC.pt \
        --episodes 200 --every 10 --out demos.npz
Uses only successful expert episodes, clean target points. Output: x (N,259) float32, a (N,2), episode (N,).
"""
import argparse
import glob
import json

import numpy as np
import torch

from wspad.model import Encoder, head_input


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ok = set()
    with open(f"{a.data}/outcomes.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r["success"]:
                ok.add(r["seed"])
    files = [f for f in sorted(glob.glob(f"{a.data}/ep_*.npz")) if int(f[-10:-4]) in ok][:a.episodes]
    enc = Encoder()
    enc.load_state_dict(torch.load(a.encoder, map_location="cpu"))
    enc.eval()
    xs, acts, eps = [], [], []
    for i, f in enumerate(files):
        with np.load(f) as z:
            img, meas, act = z["img"][::a.every], z["meas"][::a.every], z["act"][::a.every]
        with torch.no_grad():
            feat = enc(torch.from_numpy(img)).numpy()
        xs.append(head_input(feat, meas))
        acts.append(np.clip(act, -1.0, 1.0))  # executed actions are clipped to [-1, 1]
        eps.append(np.full(len(act), i))
    np.savez_compressed(a.out, x=np.concatenate(xs).astype(np.float32), a=np.concatenate(acts).astype(np.float32),
                        episode=np.concatenate(eps))
    print(f"demos: {len(files)} episodes, {sum(len(v) for v in acts)} frames -> {a.out}")


if __name__ == "__main__":
    main()
