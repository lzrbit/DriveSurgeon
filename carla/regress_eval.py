#!/usr/bin/env python
# wsp-drive (2026-11-15): open-loop regression check of TFv6's planning decoder on the hidden set R (prereg section 7).
# Re-runs the planning decoder on dumped frames (BEV features + context inputs saved by WSPAD_DUMP_PLANNER during base
# rollouts), once with the base weights and once with a candidate head override, and reports how far the candidate's
# outputs move: route points (m) and target speed (m/s, expected value of the 8-class distribution).
# Base and candidate both run from the same stored (fp16) inputs, so the difference comes from the heads alone.
#   python regress_eval.py --frames <dir> [<dir> ...] --override <head.pt> [--json out.json]
import argparse, glob, json, os, sys
import torch
WSP_ROOT = __import__("os").environ.get("WSP_ROOT", "/opt/wsp-drive")  # install root (code/, data/, envs/)
LEAD = f"{WSP_ROOT}/data/sims/lead"
CKPT = f"{WSP_ROOT}/data/checkpoints/tfv6_visiononly"
sys.path.insert(0, LEAD)
from lead.training.config_training import TrainingConfig  # noqa: E402
from lead.training.training_utils import create_model  # noqa: E402
PREFIX = "planning_decoder."


def load_planning_decoder(device):
    cfg = TrainingConfig(json.load(open(os.path.join(CKPT, "config.json"))))
    net = create_model(cfg)
    sd = torch.load(os.path.join(CKPT, "model_0030_0.pth"), map_location="cpu", weights_only=True)
    net.load_state_dict(sd, strict=False)
    net.to(device).eval()
    return net.planning_decoder, cfg


@torch.no_grad()
def run(pd, frames, device):
    routes, speeds = [], []
    for f in frames:
        rec = torch.load(f, map_location="cpu", weights_only=False)
        bev = rec["bev_features"].float().to(device)
        data = {k: v.to(device) for k, v in rec["data"].items()}
        out = pd(bev, None, None, data, log={})
        route, _wps, _dist, speed_scalar = out[0], out[1], out[2], out[3]
        routes.append(route.float().cpu()); speeds.append(speed_scalar.float().reshape(-1).cpu())
    return torch.cat(routes), torch.cat(speeds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", nargs="+", required=True); ap.add_argument("--override", required=True)
    ap.add_argument("--json"); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    frames = sorted(f for d in a.frames for f in glob.glob(os.path.join(d, "**", "frame_*.pt"), recursive=True))
    if not frames:
        raise SystemExit("no frames")
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    pd, _ = load_planning_decoder(dev)
    base_route, base_speed = run(pd, frames, dev)
    params = dict(pd.named_parameters())
    ov = torch.load(a.override, map_location="cpu", weights_only=True)
    with torch.no_grad():
        for k, v in ov.items():
            assert k.startswith(PREFIX), k
            params[k[len(PREFIX):]].copy_(v.to(dev))
    cand_route, cand_speed = run(pd, frames, dev)
    d_route = (cand_route - base_route).norm(dim=-1)  # per frame, per route point (m)
    d_speed = (cand_speed - base_speed).abs()
    res = {"frames": len(frames), "override": a.override,
           "route_rmse_m": float(d_route.pow(2).mean().sqrt()), "route_p99_m": float(d_route.flatten().quantile(0.99)),
           "route_max_m": float(d_route.max()),
           "speed_rmse_mps": float(d_speed.pow(2).mean().sqrt()), "speed_p99_mps": float(d_speed.quantile(0.99)),
           "speed_max_mps": float(d_speed.max())}
    print(json.dumps(res, indent=1))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
