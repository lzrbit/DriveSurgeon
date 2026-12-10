"""Tier-0 control: random edits with the same support and per-tensor Frobenius norm as a given edit.

    python scripts/md/random_edits.py --base BASE.npz --edited EDIT.npz --n 10 --out-dir DIR
Writes rand_<i>.npz. For every tensor, the random delta is nonzero exactly where the real delta is nonzero,
with i.i.d. Gaussian entries rescaled to the real delta's Frobenius norm. Also writes the edit's footprint.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--edited", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    with np.load(a.base) as zb, np.load(a.edited) as ze:
        base = {k: zb[k].astype(np.float32) for k in zb.files}
        edit = {k: ze[k].astype(np.float32) for k in ze.files}
    foot = {}
    for k in base:
        d = edit[k] - base[k]
        foot[k] = {"changed": int((d != 0).sum()), "size": int(d.size), "zeroed": int(((edit[k] == 0) & (base[k] != 0)).sum()),
                   "frob_delta": float(np.linalg.norm(d)), "frob_base": float(np.linalg.norm(base[k]))}
    total = sum(v["size"] for v in foot.values())
    changed = sum(v["changed"] for v in foot.values())
    (out / "footprint.json").write_text(json.dumps({"per_tensor": foot, "changed_frac": changed / total}, indent=1))
    for i in range(a.n):
        h = {}
        for k in base:
            d = edit[k] - base[k]
            mask = d != 0
            r = np.zeros_like(d)
            if mask.any():
                r[mask] = rng.normal(size=int(mask.sum()))
                r *= np.linalg.norm(d) / max(np.linalg.norm(r), 1e-12)
            h[k] = base[k] + r
        np.savez(out / f"rand_{i:02d}.npz", **h)
    print(json.dumps({"changed_frac": changed / total, "written": a.n}))


if __name__ == "__main__":
    main()
