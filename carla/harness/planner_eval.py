#!/usr/bin/env python
# wsp-drive (2026-11-16): open-loop evaluation of TFv6's planning decoder on dumped frames (replaces regress_eval.py,
# fixing the review findings: bf16, device, metrics). Frames come from WSPAD_DUMP_PLANNER (BEV features fp16 + context
# inputs + the outputs the live agent produced). Replays run exactly like the live agent: CUDA, bf16 autocast, fp32
# weights, brake gate p(class 0) > 0.9 -> target speed 0. The base replay is checked against the stored live outputs and
# that replay error is reported as the noise floor.
#   regress: candidate vs base on a frame set -> rounded aggregate deviations (route, speed distribution, gate flips)
#   replay : candidate outputs on a frame set -> small npz (per frame: route points, speed probs, gated speed, inputs)
# Runs on ONE GPU given explicitly (pick it with harness/pick_gpu.sh: never a card in WSPAD_FORBIDDEN_GPUS, enough free memory, none of ours).
#   python -I planner_eval.py --gpu G regress --frames DIR [DIR ...] --cand head.(pt|npz)|base [--json out.json]
#   python -I planner_eval.py --gpu G replay  --frames DIR [DIR ...] --cand head.(pt|npz)|base --out out.npz
import argparse, glob, json, os, sys
WSP_ROOT = __import__("os").environ.get("WSP_ROOT", "/opt/wsp-drive")  # install root (code/, data/, envs/)
ap = argparse.ArgumentParser()
ap.add_argument("--gpu", type=int, required=True)
ap.add_argument("mode", choices=["regress", "replay", "features"])
ap.add_argument("--frames", nargs="+", required=True); ap.add_argument("--cand", required=True)
ap.add_argument("--json"); ap.add_argument("--out"); ap.add_argument("--max-frames", type=int, default=20000)
a = ap.parse_args()
if a.gpu in (2, 3) or not 0 <= a.gpu <= 7:
    raise SystemExit("GPU %d is off limits" % a.gpu)
os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(a.gpu),
                  HF_HOME=f"{WSP_ROOT}/data/sims/hf_home", HF_HUB_OFFLINE="1", LOCAL_RANK="0")
import numpy as np  # noqa: E402
import torch  # noqa: E402
LEAD = f"{WSP_ROOT}/data/sims/lead"; CKPT = f"{WSP_ROOT}/data/checkpoints/tfv6_visiononly"
sys.path[:0] = [LEAD, os.path.dirname(os.path.abspath(__file__))]
from headio import load_override, KEYS  # noqa: E402
from lead.training.config_training import TrainingConfig  # noqa: E402
from lead.training.training_utils import create_model  # noqa: E402
BRAKE = 0.9
PFX = "planning_decoder."


def build():
    cfg = TrainingConfig(json.load(open(os.path.join(CKPT, "config.json"))))
    net = create_model(cfg)
    sd = torch.load(os.path.join(CKPT, "model_0030_0.pth"), map_location="cpu", weights_only=True)
    net.load_state_dict(sd, strict=False)
    net.cuda().eval()
    return net.planning_decoder, cfg


def set_head(pd, head):
    params = dict(pd.named_parameters())
    with torch.no_grad():
        for k, v in head.items():
            params[k[len(PFX):]].copy_(v.to(params[k[len(PFX):]].device))


def classes_tensor(cfg):
    return torch.tensor(cfg.target_speed_classes, dtype=torch.float32)


@torch.inference_mode()
def run(pd, frames, cls):
    R, P, S, STORED, META = [], [], [], [], []
    for f in frames:
        rec = torch.load(f, map_location="cpu", weights_only=False)
        bev = rec["bev_features"].cuda()
        data = {k: v.cuda() for k, v in rec["data"].items()}
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = pd(bev, None, None, data, log={})
        route, logits = out[0].float().cpu()[0], out[2].float().cpu()[0]
        p = torch.softmax(logits, -1)
        R.append(route); P.append(p); S.append(speed(p, cls))
        so = rec.get("out") or [None] * 4
        STORED.append((so[0][0].float() if so[0] is not None else None,
                       torch.softmax(so[2][0].float(), -1) if so[2] is not None else None))
        META.append({k: rec["data"][k].float().reshape(-1).numpy() for k in ("speed", "target_point", "command")
                     if k in rec["data"]})
    return torch.stack(R), torch.stack(P), torch.stack(S), STORED, META


@torch.inference_mode()
def features(pd, frames):
    """2026-11-19 (r3): per frame, the input of the last transformer layer's feed-forward block (after norm2) for all
    19 queries (10 route, 8 waypoint, 1 target speed), so an agent can compute any edit of that block in closed form:
    out = final_norm(norm3(z + linear2(act(linear1(z))))), act = the layer's activation (ReLU in this checkpoint,
    checked and recorded in the file)."""
    layer = pd.transformer_decoder.layers[5]
    cap = {}
    h = layer.linear1.register_forward_pre_hook(lambda m, args: cap.__setitem__("z", args[0].detach().float().cpu()))
    Z = []
    try:
        for f in frames:
            rec = torch.load(f, map_location="cpu", weights_only=False)
            data = {k: v.cuda() for k, v in rec["data"].items()}
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                pd(rec["bev_features"].cuda(), None, None, data, log={})
            Z.append(cap["z"][0].numpy().astype(np.float16))
    finally:
        h.remove()
    return np.stack(Z)


def speed(p, cls):
    """target speed the live agent drives: two-hot expected value, 0 if p0 > BRAKE"""
    v = (p * cls).sum()
    return torch.where(p[0] > BRAKE, torch.zeros(()), v)


def q(x, k):
    return float(torch.quantile(x.flatten().double(), k)) if x.numel() else 0.0


def main():
    frames = sorted(f for d in a.frames for f in glob.glob(os.path.join(d, "**", "frame_*.pt"), recursive=True))
    if not frames:
        raise SystemExit("no frames")
    if len(frames) > a.max_frames:
        raise SystemExit("too many frames (%d)" % len(frames))
    pd, cfg = build(); cls = classes_tensor(cfg)
    base = {k: v for k, v in pd.state_dict().items()}
    r0, p0, s0, stored, meta = run(pd, frames, cls)
    # replay noise: base replay vs what the live agent produced
    dr = [((r0[i] - st[0]).norm(dim=-1).max().item()) for i, st in enumerate(stored) if st[0] is not None]
    dp = [(0.5 * (p0[i] - st[1]).abs().sum().item()) for i, st in enumerate(stored) if st[1] is not None]
    gate_live = [bool(st[1][0] > BRAKE) for st in stored if st[1] is not None]
    gate_rep = [bool(p0[i][0] > BRAKE) for i, st in enumerate(stored) if st[1] is not None]
    noise = {"frames_checked": len(dp), "route_max_m": round(max(dr), 4) if dr else None,
             "speed_dist_tv_max": round(max(dp), 4) if dp else None,
             "gate_mismatch_rate": round(float(np.mean([x != y for x, y in zip(gate_live, gate_rep)])), 4) if dp else None}
    if a.cand == "base":
        head, sha = None, "base"
    else:
        head, sha = load_override(a.cand)
        set_head(pd, head)
    r1, p1, s1, _, _ = (r0, p0, s0, None, None) if head is None else run(pd, frames, cls)
    if a.mode == "features":
        if head is not None:
            raise SystemExit("features are exported for the base head only")
        Z = features(pd, frames)
        L = pd.transformer_decoder.layers[5]
        act = getattr(L.activation, "__name__", type(L.activation).__name__).lower()
        if act not in ("relu", "gelu"):
            raise SystemExit("unexpected activation %s" % act)
        fixed = {"norm3_weight": L.norm3.weight, "norm3_bias": L.norm3.bias,
                 "final_norm_weight": pd.transformer_decoder.norm.weight, "final_norm_bias": pd.transformer_decoder.norm.bias}
        np.savez_compressed(a.out, z_ffn5_in=Z, frame=np.array([os.path.relpath(f, os.path.commonpath(a.frames)) for f in frames]),
                            activation=np.array(act), layer_norm_eps=np.array(L.norm3.eps),
                            query_index=np.array(["route_%d" % i for i in range(10)] + ["wp_%d" % i for i in range(8)] + ["speed"]),
                            **{k: v.detach().float().cpu().numpy() for k, v in fixed.items()})
        print(json.dumps({"frames": len(frames), "z_shape": list(Z.shape)}))
        return
    if a.mode == "replay":
        np.savez_compressed(a.out, route=r1.numpy(), speed_probs=p1.numpy(), target_speed=s1.numpy(),
                            gate=(p1[:, 0] > BRAKE).numpy(), speed_classes=cls.numpy(),
                            frame=np.array([os.path.relpath(f, os.path.commonpath(a.frames)) for f in frames]),
                            **{"in_" + k: np.stack([m[k] for m in meta]) for k in meta[0]})
        print(json.dumps({"frames": len(frames), "cand_sha256": sha, "replay_noise": noise}))
        return
    d_route = (r1 - r0).norm(dim=-1)
    tv = 0.5 * (p1 - p0).abs().sum(-1)
    dp0 = (p1[:, 0] - p0[:, 0]).abs()
    ds = (s1 - s0).abs()
    g0, g1 = p0[:, 0] > BRAKE, p1[:, 0] > BRAKE
    res = {"frames": len(frames), "cand_sha256": sha,
           "route_rmse_m": round(float(d_route.pow(2).mean().sqrt()), 4), "route_p99_m": round(q(d_route, .99), 4),
           "route_max_m": round(float(d_route.max()), 4),
           "speed_dist_tv_mean": round(float(tv.mean()), 4), "speed_dist_tv_p99": round(q(tv, .99), 4),
           "p0_abs_diff_p99": round(q(dp0, .99), 4),
           "gate_flip_rate": round(float((g0 != g1).float().mean()), 4),
           "gate_on_to_off": int((g0 & ~g1).sum()), "gate_off_to_on": int((~g0 & g1).sum()),
           "target_speed_rmse_mps": round(float(ds.pow(2).mean().sqrt()), 4),
           "target_speed_p99_mps": round(q(ds, .99), 4), "target_speed_max_mps": round(float(ds.max()), 4),
           "replay_noise": noise}
    print(json.dumps(res, indent=1))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
