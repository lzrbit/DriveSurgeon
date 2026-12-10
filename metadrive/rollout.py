"""Closed-loop evaluation of an editable head (optionally behind a stateless I/O wrapper).

    python scripts/md/rollout.py --head H.npz --encoder ENC.pt --seeds 20000:20200 --sigma 3 \
        --workers 16 --out result.json [--trace-dir DIR] [--wrapper wrap.py]

Traces contain only what the policy itself sees (biased target point, speed), its actions, and the
encoder features every 5th step (2 Hz) -- never the true target point or other privileged state.
Bias path per episode: evaluation pools use a fixed formula, identical for every method (paired evaluation);
the editor's practice pool uses a keyed hash of (seed, sigma) with a server-side secret (see bias_seed).

Success (strict, from 2026-11-13 evening): arrive at the destination, never leave the route lanes or the road
(the episode ends at once), and no contact with anything (curb, objects, buildings, vehicles) at ANY step.
`success_v1` keeps the earlier rule (contacts checked at the final step only), used up to run wsp_v2_r1.
"""
import argparse
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np


PRACTICE_POOL = (10000, 12000)
CONTACT_KEYS = ("crash", "crash_vehicle", "crash_object", "crash_building", "crash_human", "crash_sidewalk")
_SALT = None


def _salt() -> bytes:
    global _SALT
    if _SALT is None:
        with open(os.path.join(os.environ["DATA_ROOT"], "secret", "bias_salt"), "rb") as f:
            _SALT = f.read().strip()[:64]
        if len(_SALT) < 16:
            raise RuntimeError("bias salt missing or too short")
    return _SALT


def bias_seed(seed: int, sigma: float) -> int:
    """Evaluation pools: public formula, paired across methods. Practice pool: keyed hash of (seed, sigma), so
    the bias path cannot be reconstructed and one map at two sigmas gets independent paths."""
    if PRACTICE_POOL[0] <= seed < PRACTICE_POOL[1]:
        h = hashlib.blake2b(f"{seed}:{sigma:g}".encode(), key=_salt(), digest_size=8).digest()
        return int.from_bytes(h, "little")
    return 7919 * seed + 13


def parse_seeds(s: str):
    seeds = []
    for part in s.split(","):
        if ":" in part:
            a, b = map(int, part.split(":"))
            seeds.extend(range(a, b))
        elif part:
            seeds.append(int(part))
    return seeds


def worker(args):
    seeds, head_path, enc_path, sigma, trace_dir, every, wrapper_path, traffic = args
    os.environ["OMP_NUM_THREADS"] = "2"
    import torch

    torch.set_num_threads(2)
    from wspad.md_env import OUBias, episode_outcome, get_obs, make_env
    from wspad.model import Encoder, head_forward_np, head_input, load_head

    head = load_head(head_path)
    enc = Encoder()
    enc.load_state_dict(torch.load(enc_path, map_location="cpu"))
    enc.eval()
    wrap = None
    if wrapper_path:
        spec = importlib.util.spec_from_file_location("wrap", wrapper_path)
        wrap = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(wrap)
    env = make_env(min(seeds), max(seeds) - min(seeds) + 1, traffic_density=traffic)
    rows = []
    for s in seeds:
        sig = sigma[s % len(sigma)]
        steps, tr = 0, {"t": [], "speed": [], "tp": [], "act": [], "feat": []}
        contact, line_steps = False, 0
        try:
            obs, info = env.reset(seed=s)
            bias = OUBias(sig, bias_seed(s, sig))
            while True:
                img, meas = get_obs(env, obs, bias.step() if sig > 0 else None)
                with torch.no_grad():
                    feat = enc(torch.from_numpy(img[None])).numpy()[0]
                if wrap is not None and hasattr(wrap, "transform_input"):
                    meas, feat = wrap.transform_input(meas.copy(), feat.copy())
                y = head_forward_np(head, head_input(feat, meas)[None])[0]
                if wrap is not None and hasattr(wrap, "transform_output"):
                    y = wrap.transform_output(y.copy(), meas.copy())
                # a non-finite action becomes "no steering, no throttle"; every action is clipped to [-1, 1]
                y = np.clip(np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=1.0, neginf=-1.0), -1, 1)
                if trace_dir and steps % every == 0:
                    tr["t"].append(steps)
                    tr["speed"].append(float(meas[0]))
                    tr["tp"].append(meas[1:].tolist())
                    tr["act"].append(y.tolist())
                    tr["feat"].append(feat.astype(np.float16))
                obs, r, term, trunc, info = env.step(y)
                steps += 1
                contact = contact or any(bool(info.get(k)) for k in CONTACT_KEYS)
                v = env.agent
                if getattr(v, "on_white_continuous_line", False) or getattr(v, "on_yellow_continuous_line", False):
                    line_steps += 1
                if term or trunc:
                    break
            out = episode_outcome(s, info, steps, env.config["horizon"]).__dict__
            out["success_v1"] = out["success"]                 # final-step rule (up to run wsp_v2_r1)
            out["any_contact"] = contact
            out["line_contact_steps"] = line_steps
            out["success"] = out["success_v1"] and not contact  # strict rule
            if out["success_v1"] and contact:
                out["reason"] = "contact_en_route"
        except Exception as e:  # noqa: BLE001 -- one broken episode must not kill the whole rollout
            out = {"seed": s, "success": False, "arrive_dest": False, "crash": False, "out_of_road": False,
                   "timeout": False, "route_completion": float("nan"), "steps": steps, "reason": "error",
                   "success_v1": False, "any_contact": contact, "line_contact_steps": line_steps,
                   "error": repr(e)[:300]}
        res = {**out, "sigma": sig}
        rows.append(res)
        if trace_dir and tr["t"]:
            seen = {k: v for k, v in res.items() if k not in ("success_v1", "error")}  # what the editor may see
            np.savez_compressed(Path(trace_dir) / f"trace_{s:06d}.npz", t=np.array(tr["t"]),
                                speed=np.array(tr["speed"], dtype=np.float32),
                                tp_seen=np.array(tr["tp"], dtype=np.float32),
                                act=np.array(tr["act"], dtype=np.float32), feat=np.stack(tr["feat"]),
                                outcome=json.dumps(seen))
    env.close()
    return rows


def summarize(rows):
    n = len(rows)
    reasons = {}
    for r in rows:
        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    rc = [r["route_completion"] for r in rows if r["route_completion"] == r["route_completion"]]
    return {"episodes": n, "success_rate": round(sum(r["success"] for r in rows) / max(n, 1), 4),
            "success_rate_v1": round(sum(r.get("success_v1", r["success"]) for r in rows) / max(n, 1), 4),
            "mean_route_completion": round(float(np.mean(rc)), 4) if rc else None, "reasons": reasons}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--sigma", default="0", help="one value, or a comma list used by seed parity: 2,4")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--trace-dir", default="")
    ap.add_argument("--trace-every", type=int, default=5)
    ap.add_argument("--wrapper", default="")
    ap.add_argument("--traffic", type=float, default=float(os.environ.get("WSPAD_TRAFFIC", "0")))
    a = ap.parse_args()
    seeds = parse_seeds(a.seeds)
    sigma = [float(v) for v in str(a.sigma).split(",")]
    if a.trace_dir:
        Path(a.trace_dir).mkdir(parents=True, exist_ok=True)
    w = max(1, min(a.workers, len(seeds)))
    chunks = [seeds[i::w] for i in range(w)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(w) as pool:
        res = pool.map(worker, [(c, a.head, a.encoder, sigma, a.trace_dir, a.trace_every, a.wrapper, a.traffic)
                                for c in chunks if c])
    rows = sorted([r for rs in res for r in rs], key=lambda r: r["seed"])
    out = {"summary": summarize(rows), "sigma": sigma, "head": a.head, "wrapper": a.wrapper or None, "traffic": a.traffic,
           "seconds": round(time.time() - t0, 1), "episodes": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({**out["summary"], "seconds": out["seconds"]}))


if __name__ == "__main__":
    main()
