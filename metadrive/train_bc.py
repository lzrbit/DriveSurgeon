"""Behaviour cloning of the camera policy (encoder + head) on IDM data, then export.

    python scripts/md/train_bc.py --data $DATA_ROOT/datasets/md_bc_v1 --out $DATA_ROOT/checkpoints/md_base_v1
Target-point dropout (p=0.3, tp set to 0) forces the encoder to carry lane information too, while the head
still learns to lean on the clean target point (the shortcut that shift A exposes).
Exports: encoder.pt (state_dict), head.npz (the editable part), train_log.json.
"""
import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch

from wspad.model import MEAS_SCALE, Encoder, Head


def load(data_dir, max_eps=None):
    # data_dir may be a comma-separated list (e.g. BC data + DAgger rounds); max_eps applies per directory.
    files = [f for d in data_dir.split(",") for f in sorted(glob.glob(f"{d}/ep_*.npz"))[:max_eps]]
    imgs, meas, acts, epi = [], [], [], []
    for i, f in enumerate(files):
        with np.load(f) as z:
            imgs.append(z["img"])
            meas.append(z["meas"])
            # IDM's raw output is unclipped (|steer| up to ~3.7, braking down to ~-665 in rare frames);
            # the simulator clips to [-1, 1] when executing, so that is the label we learn.
            acts.append(np.clip(z["act"], -1.0, 1.0))
            epi.append(np.full(len(z["act"]), i))
    return np.concatenate(imgs), np.concatenate(meas), np.concatenate(acts), np.concatenate(epi), len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--tp_drop", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-eps", type=int, default=None)
    ap.add_argument("--allow-cpu", action="store_true", help="otherwise refuse to run without CUDA")
    ap.add_argument("--data-on-cpu", action="store_true", help="keep images in host RAM (slow CPU gather)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    img, meas, act, epi, n_eps = load(a.data, a.max_eps)
    val_mask = epi % 20 == 0
    print(f"loaded {len(act)} frames from {n_eps} episodes in {time.time() - t0:.0f}s; val frames {val_mask.sum()}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda" and not a.allow_cpu:
        raise SystemExit("CUDA not available (inside gpu_jail.sh CUDA_VISIBLE_DEVICES must be 0); --allow-cpu overrides")
    print("device", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "", flush=True)
    # The whole uint8 image set lives on the GPU (~11 GB per 450k frames): no per-batch CPU gather.
    store = dev if (dev.type == "cuda" and not a.data_on_cpu) else torch.device("cpu")
    enc, head = Encoder().to(dev), Head().to(dev)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    img_t = torch.from_numpy(img).to(store)
    meas_n = torch.from_numpy(meas / MEAS_SCALE).to(store)
    act_t = torch.from_numpy(act).to(store)
    tr_idx = np.where(~val_mask)[0]
    va_idx = np.where(val_mask)[0]
    log = []

    def run_batch(idx, train):
        idx = torch.from_numpy(np.asarray(idx)).to(store)
        x_img = img_t[idx].to(dev, non_blocking=True)
        m = meas_n[idx].to(dev).clone()
        if train and a.tp_drop > 0:
            drop = torch.rand(len(idx), device=dev) < a.tp_drop
            m[drop, 1:] = 0.0
        y = act_t[idx].to(dev)
        feat = enc(x_img)
        pred = head(torch.cat([feat, m], 1))
        return torch.nn.functional.mse_loss(pred, y)

    for ep in range(a.epochs):
        enc.train()
        head.train()
        perm = np.random.permutation(tr_idx)
        tl = []
        for i in range(0, len(perm), a.bs):
            loss = run_batch(perm[i:i + a.bs], True)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl.append(loss.item())
        sched.step()
        enc.eval()
        head.eval()
        with torch.no_grad():
            vl = [run_batch(va_idx[i:i + 2048], False).item() for i in range(0, len(va_idx), 2048)]
        rec = {"epoch": ep, "train_mse": float(np.mean(tl)), "val_mse": float(np.mean(vl)),
               "minutes": round((time.time() - t0) / 60, 1)}
        log.append(rec)
        print(json.dumps(rec), flush=True)
    torch.save(enc.state_dict(), out / "encoder.pt")
    np.savez(out / "head.npz", **head.to_npz_dict())
    (out / "train_log.json").write_text(json.dumps({"args": vars(a), "frames": int(len(act)),
                                                     "episodes": n_eps, "log": log}, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
