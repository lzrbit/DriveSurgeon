"""F1-ridge: scripted closed-form repairs WITHOUT an LLM (the lenient-track control for WSP), same information and
the same 1,000-episode practice budget as an editing run.

    python scripts/md/f1_ridge.py --head BASE.npz --demos source_demos.npz --out-dir DIR [--make-only]
    (then the job script rolls every candidate out on 100 practice episodes and evaluates the winner on test)

What a competent engineer would script from the task description alone (the bias is an OU process on the target
point with sigma 2-4 m per axis), using only the base head and the 200 source demos (clean target points):
  denoise_l{1,2}_lam{0.1,1,10}  corrupt the target point of every demo frame with Gaussian noise (sigma ~ U[2, 4] m,
                                 two draws per frame), compute clean (C) and corrupted (N) activations of hidden layer
                                 l, and solve ONE ridge regression [C; N] B + c ~ [0; C - N] (unpenalised intercept);
                                 the affine correction a -> a + aB + c is folded into the next layer's weights.
  fusion_lam{0.1,1,10}           ridge-predict the clean target point from the visual features and speed, blend it
                                 with the observed point using the Wiener gain for sigma = 3 m, fold into W1/b1.
Nine candidates x 100 episodes = 900 practice episodes (<= the editor's 1,000). Selection: best practice success,
ties -> the smaller relative weight change. All solves are closed form (np.linalg.solve); no gradients, no search loop
beyond scoring the nine pre-registered candidates.
"""
import argparse
import json
from pathlib import Path

import numpy as np

TPX, TPY = 257, 258  # columns of the head input holding tp_x/15 and tp_y/15
MAX_ABS_WEIGHT = 1e4


def relu(z):
    return np.maximum(z, 0)


def ridge(H, D, lam):
    """argmin ||[H 1] theta - D||^2 + lam ||theta_without_intercept||^2 (closed form)."""
    Ha = np.hstack([H, np.ones((len(H), 1), H.dtype)]).astype(np.float64)
    P = lam * np.eye(Ha.shape[1])
    P[-1, -1] = 0.0
    theta = np.linalg.solve(Ha.T @ Ha + P, Ha.T @ D.astype(np.float64))
    return theta[:-1].astype(np.float32), theta[-1].astype(np.float32)


def corrupt(x, rng, draws=2):
    xs = np.repeat(x, draws, axis=0).copy()
    sig = rng.uniform(2.0, 4.0, size=(len(xs), 1)) / 15.0
    xs[:, [TPX, TPY]] += rng.normal(size=(len(xs), 2)) * sig
    return np.repeat(x, draws, axis=0), xs


def denoise(h, x_clean, x_noisy, layer, lam):
    a1c, a1n = relu(x_clean @ h["W1"] + h["b1"]), relu(x_noisy @ h["W1"] + h["b1"])
    if layer == 1:
        C, N, nxt_w, nxt_b = a1c, a1n, "W2", "b2"
    else:
        C, N = relu(a1c @ h["W2"] + h["b2"]), relu(a1n @ h["W2"] + h["b2"])
        nxt_w, nxt_b = "W3", "b3"
    H = np.vstack([C, N])
    D = np.vstack([np.zeros_like(C), C - N])
    B, c = ridge(H, D, lam)
    out = {k: v.copy() for k, v in h.items()}
    out[nxt_w] = h[nxt_w] + B @ h[nxt_w]
    out[nxt_b] = h[nxt_b] + c @ h[nxt_w]
    return out


def fusion(h, x, lam, sigma_m=3.0):
    """Estimate the clean target point from features+speed; blend with the observation (Wiener gain); fold into W1."""
    F = x[:, :257]                       # 256 features + speed/10
    T = x[:, [TPX, TPY]]                 # clean tp / 15
    B, c = ridge(F, T, lam)              # tp_hat = F B + c
    resid = T - (F @ B + c)
    V = np.cov(resid.T)                  # predictor error covariance (scaled units)
    K = V @ np.linalg.inv(V + (sigma_m / 15.0) ** 2 * np.eye(2))  # weight on the observation
    # fused tp = K obs + (I - K) (F B + c): an affine function of the input, folded into W1/b1
    M = np.eye(259, dtype=np.float64)
    M[:, [TPX, TPY]] = 0.0
    M[TPX:TPY + 1, TPX:TPY + 1] = K.T
    M[:257, TPX:TPY + 1] = (B @ (np.eye(2) - K.T)).astype(np.float64)
    off = c @ (np.eye(2) - K.T)          # constant added to the fused tp columns
    out = {k: v.copy() for k, v in h.items()}
    out["W1"] = (M @ h["W1"].astype(np.float64)).astype(np.float32)
    out["b1"] = (h["b1"] + off @ h["W1"][[TPX, TPY], :]).astype(np.float32)
    return out


def rel_change(h, g):
    num = sum(float(np.sum((g[k] - h[k]) ** 2)) for k in h)
    den = sum(float(np.sum(h[k] ** 2)) for k in h)
    return (num / den) ** 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True)
    ap.add_argument("--demos", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out_dir)
    (out / "cands").mkdir(parents=True, exist_ok=True)
    with np.load(a.head) as z:
        h = {k: z[k].astype(np.float32) for k in z.files}
    with np.load(a.demos) as z:
        x = z["x"].astype(np.float32)
    rng = np.random.default_rng(a.seed)
    xc, xn = corrupt(x, rng)
    probe_c, probe_n = corrupt(x[::7], np.random.default_rng(a.seed + 1), draws=1)
    meta = {}
    cands = {}
    for layer in (1, 2):
        for lam in (0.1, 1.0, 10.0):
            cands[f"denoise_l{layer}_lam{lam:g}"] = denoise(h, xc, xn, layer, lam)
    for lam in (0.1, 1.0, 10.0):
        cands[f"fusion_lam{lam:g}"] = fusion(h, x, lam)

    def fwd(g, xx):
        a1 = relu(xx @ g["W1"] + g["b1"])
        a2 = relu(a1 @ g["W2"] + g["b2"])
        a3 = relu(a2 @ g["W3"] + g["b3"])
        return np.tanh(a3 @ g["W4"] + g["b4"])

    y_base = fwd(h, probe_c)
    for name, g in cands.items():
        ok = all(np.all(np.isfinite(v)) and np.max(np.abs(v)) <= MAX_ABS_WEIGHT for v in g.values())
        sens = float(np.sqrt(np.mean((fwd(g, probe_n)[:, 0] - fwd(g, probe_c)[:, 0]) ** 2)))
        drift = float(np.sqrt(np.mean((fwd(g, probe_c)[:, 0] - y_base[:, 0]) ** 2)))
        meta[name] = {"valid": bool(ok), "rel_change": rel_change(h, g), "steer_noise_sensitivity": sens,
                      "clean_steer_drift_vs_base": drift}
        if ok:
            np.savez(out / "cands" / f"{name}.npz", **g)
    meta["base"] = {"steer_noise_sensitivity": float(np.sqrt(np.mean((fwd(h, probe_n)[:, 0] - y_base[:, 0]) ** 2)))}
    (out / "candidates.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
