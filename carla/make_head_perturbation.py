#!/usr/bin/env python
# wsp-drive (2026-11-15): graded random perturbations of TFv6's three editable planning parts (prereg section 7).
# For every tensor W of tp_encoder, route_decoder and target_speed_decoder: W' = W + n, with n Gaussian (fixed seed) scaled
# so that ||n|| = eps * ||W|| (Frobenius, per tensor). eps = 0 writes the original tensors (checks the override is a no-op).
# Output: <out>/head_eps<eps>_seed<seed>.pt (only these 8 tensors) + .json (eps, seed, norms, sha256), used through
# WSPAD_HEAD_OVERRIDE (patched lead/inference/open_loop_inference.py).
#   python -I make_head_perturbation.py --eps 0 0.001 0.01 0.1 --seed 0 --out $DATA_ROOT/outputs/head_perturb
import argparse, hashlib, json, os
import torch
WSP_ROOT = __import__("os").environ.get("WSP_ROOT", "/opt/wsp-drive")  # install root (code/, data/, envs/)
BASE = f"{WSP_ROOT}/data/checkpoints/tfv6_visiononly/model_0030_0.pth"
PREFIX = ("planning_decoder.planning_context_encoder.tp_encoder.", "planning_decoder.route_decoder.",
          "planning_decoder.target_speed_decoder.")
ap = argparse.ArgumentParser(); ap.add_argument("--eps", type=float, nargs="+", required=True)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True)
a = ap.parse_args()
sd = torch.load(BASE, map_location="cpu", weights_only=True)
keys = sorted(k for k in sd if k.startswith(PREFIX))
assert len(keys) == 8, keys
os.makedirs(a.out, exist_ok=True)
base_sha = hashlib.sha256(open(BASE, "rb").read()).hexdigest()
for eps in a.eps:
    g = torch.Generator().manual_seed(a.seed)
    out, norms = {}, {}
    for k in keys:
        w = sd[k].float()
        n = torch.randn(w.shape, generator=g)
        n = n * (eps * w.norm() / n.norm()) if eps > 0 else torch.zeros_like(w)
        out[k] = (w + n).to(sd[k].dtype)
        norms[k] = {"w_norm": float(w.norm()), "noise_norm": float(n.norm()), "numel": w.numel()}
    tag = "head_eps%g_seed%d" % (eps, a.seed)
    path = os.path.join(a.out, tag + ".pt"); torch.save(out, path)
    meta = {"eps": eps, "seed": a.seed, "base": BASE, "base_sha256": base_sha, "tensors": norms,
            "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest()}
    json.dump(meta, open(os.path.join(a.out, tag + ".json"), "w"), indent=1)
    print(tag, meta["sha256"][:16], "max rel noise", max(v["noise_norm"] / max(v["w_norm"], 1e-12) for v in norms.values()))
