"""F1 baseline ('the obvious engineer fix'): attenuate the target-point input rows of W1, pick alpha on practice.

    python scripts/md/tp_sweep.py --head BASE.npz --encoder ENC.pt --out-dir DIR \
        --alphas 1,0.75,0.5,0.25,0 --rows lateral|both --seeds 10000:10100 --sigma 2,4
Same practice pool and the same per-candidate episode budget the WSP editor has (here 5 x 100 = 500 eps).
Writes cand_<rows>_<alpha>.npz, sweep.json and best.npz (best practice success; ties -> larger alpha).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROW_TPX, ROW_TPY = 257, 258  # rows of W1 fed by tp_x/15 and tp_y/15


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--alphas", default="1,0.75,0.5,0.25,0")
    ap.add_argument("--rows", choices=["lateral", "both"], default="lateral")
    ap.add_argument("--seeds", default="10000:10100")
    ap.add_argument("--sigma", default="2,4")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with np.load(a.head) as z:
        base = {k: z[k].copy() for k in z.files}
    rows = [ROW_TPY] if a.rows == "lateral" else [ROW_TPX, ROW_TPY]
    results = []
    for al in [float(v) for v in a.alphas.split(",")]:
        h = {k: v.copy() for k, v in base.items()}
        h["W1"][rows, :] *= al
        p = out / f"cand_{a.rows}_{al:.2f}.npz"
        np.savez(p, **h)
        r = subprocess.run([sys.executable, "scripts/md/rollout.py", "--head", str(p), "--encoder", a.encoder,
                            "--seeds", a.seeds, "--sigma", a.sigma, "--workers", str(a.workers),
                            "--out", str(out / f"res_{a.rows}_{al:.2f}.json")], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-2000:])
        s = json.loads((out / f"res_{a.rows}_{al:.2f}.json").read_text())["summary"]
        results.append({"alpha": al, "rows": a.rows, **s})
        print(json.dumps(results[-1]), flush=True)
    best = max(results, key=lambda r: (r["success_rate"], r["alpha"]))
    h = {k: v.copy() for k, v in base.items()}
    h["W1"][rows, :] *= best["alpha"]
    np.savez(out / "best.npz", **h)
    (out / "sweep.json").write_text(json.dumps({"results": results, "best": best}, indent=1))
    print(json.dumps({"best": best}))


if __name__ == "__main__":
    main()
