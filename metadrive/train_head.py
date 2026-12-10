"""Gradient training of the head only, on frozen encoder features (baselines F3 and the oracle head).

    python scripts/md/train_head.py --encoder ENC.pt --init BASE_HEAD.npz \
        --data DIR_A[:K] --data DIR_B ... --epochs 20 --out head_ft.npz
`--data DIR:K` uses only the first K successful episodes of DIR (K-demo fine-tuning). Starting from
--init keeps it a fine-tune; omit --init to train from scratch. This is NOT allowed for the WSP editor;
it exists only as a baseline (more information: expert labels in the target domain).
"""
import argparse
import glob
import json

import numpy as np
import torch

from wspad.model import Encoder, Head, head_input


def load_dir(spec, enc, dev):
    d, k = (spec.split(":") + [None])[:2]
    files = sorted(glob.glob(f"{d}/ep_*.npz"))
    try:  # keep only successful expert episodes when the collector wrote its outcome log
        with open(f"{d}/outcomes.jsonl") as f:
            ok = {json.loads(line)["seed"] for line in f if json.loads(line)["success"]}
        files = [f for f in files if int(f[-10:-4]) in ok]
    except FileNotFoundError:
        pass
    if k:
        files = files[:int(k)]
    xs, ys = [], []
    for f in files:
        with np.load(f) as z:
            img, meas, act = z["img"], z["meas"], z["act"]
        with torch.no_grad():
            feats = torch.cat([enc(torch.from_numpy(img[i:i + 1024]).to(dev)).cpu()
                               for i in range(0, len(img), 1024)]).numpy()
        xs.append(head_input(feats, meas))
        ys.append(np.clip(act, -1.0, 1.0))  # executed actions are clipped to [-1, 1]
    return np.concatenate(xs), np.concatenate(ys), len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--init", default="")
    ap.add_argument("--data", action="append", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda":
        raise SystemExit("CUDA not available (inside gpu_jail.sh CUDA_VISIBLE_DEVICES must be 0)")
    enc = Encoder().to(dev)
    enc.load_state_dict(torch.load(a.encoder, map_location=dev))
    enc.eval()
    parts = [load_dir(s, enc, dev) for s in a.data]
    x = torch.from_numpy(np.concatenate([p[0] for p in parts])).to(dev)
    y = torch.from_numpy(np.concatenate([p[1] for p in parts])).to(dev)
    head = Head().to(dev)
    if a.init:
        with np.load(a.init) as z:
            head.load_npz_dict({k: z[k] for k in z.files})
    opt = torch.optim.Adam(head.parameters(), lr=a.lr)
    n = len(x)
    for ep in range(a.epochs):
        perm = torch.randperm(n, device=dev)
        tot = 0.0
        for i in range(0, n, a.bs):
            idx = perm[i:i + a.bs]
            loss = torch.nn.functional.mse_loss(head(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        print(json.dumps({"epoch": ep, "mse": tot / n}), flush=True)
    np.savez(a.out, **head.to_npz_dict())
    print(json.dumps({"out": a.out, "frames": n, "episodes": [p[2] for p in parts]}))


if __name__ == "__main__":
    main()
