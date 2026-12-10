#!/usr/bin/env python
# wsp-drive (2026-11-16): one validator for TFv6 head overrides, shared by the patched inference loader
# (lead/inference/open_loop_inference.py), planner_eval.py and the CARLA harness (fixes the review's loader findings:
# exact key set, shapes, finite values, |w| bound, file bytes read ONCE and hashed before loading).
#   from headio import load_override_bytes, KEYS, SHAPES
#   python -I headio.py npz2pt <in.npz> <out.pt>     # harness: agent heads are npz (numpy); prints the pt sha256
#   python -I headio.py base_npz <out.npz>           # base head as npz for the agent
#   python -I headio.py check <file.pt|file.npz>     # validate, print sha256
import hashlib, io, sys, zipfile
WSP_ROOT = __import__("os").environ.get("WSP_ROOT", "/opt/wsp-drive")  # install root (code/, data/, envs/)
SHAPES = {
    "planning_decoder.planning_context_encoder.tp_encoder.weight": (256, 2),
    "planning_decoder.planning_context_encoder.tp_encoder.bias": (256,),
    "planning_decoder.route_decoder.weight": (2, 256),
    "planning_decoder.route_decoder.bias": (2,),
    "planning_decoder.target_speed_decoder.0.weight": (256, 256),
    "planning_decoder.target_speed_decoder.0.bias": (256,),
    "planning_decoder.target_speed_decoder.2.weight": (8, 256),
    "planning_decoder.target_speed_decoder.2.bias": (8,),
}
KEYS = tuple(sorted(SHAPES))
# 2026-11-19 (r3): head v2 = v1 + the feed-forward block of the last planning-transformer layer. An override holds
# exactly the v1 set or exactly the v2 set.
_F5 = "planning_decoder.transformer_decoder.layers.5."
SHAPES_V2 = {**SHAPES, _F5 + "linear1.weight": (2048, 256), _F5 + "linear1.bias": (2048,),
             _F5 + "linear2.weight": (256, 2048), _F5 + "linear2.bias": (256,)}
KEYS_V2 = tuple(sorted(SHAPES_V2))
ALL_SHAPES = SHAPES_V2
MAX_ABS = 1e4
MAX_BYTES = 12_000_000
BASE_CKPT = f"{WSP_ROOT}/data/checkpoints/tfv6_visiononly/model_0030_0.pth"


def _check(sd):
    import torch
    keys = KEYS if sorted(sd) == list(KEYS) else KEYS_V2 if sorted(sd) == list(KEYS_V2) else None
    if keys is None:
        raise ValueError("override must hold exactly the v1 tensors (%s) or the v2 set" % ", ".join(KEYS))
    out = {}
    for k in keys:
        v = sd[k]
        v = torch.as_tensor(v).float()
        if tuple(v.shape) != ALL_SHAPES[k]:
            raise ValueError("%s has shape %s, expected %s" % (k, tuple(v.shape), ALL_SHAPES[k]))
        if not torch.isfinite(v).all():
            raise ValueError("%s has non-finite values" % k)
        if v.abs().max().item() > MAX_ABS:
            raise ValueError("%s has entries with |w| > %g" % (k, MAX_ABS))
        out[k] = v.contiguous()
    return out


def load_override_bytes(data: bytes):
    """-> (dict name -> float32 tensor, sha256 of the bytes). Accepts a torch .pt or a numpy .npz."""
    import torch
    if len(data) > MAX_BYTES:
        raise ValueError("override file larger than %d bytes" % MAX_BYTES)
    sha = hashlib.sha256(data).hexdigest()
    if data[:2] == b"PK" and _is_npz(data):
        import numpy as np
        with np.load(io.BytesIO(data), allow_pickle=False) as z:
            sd = {k: torch.from_numpy(np.asarray(z[k], dtype=np.float32)) for k in z.files}
    else:
        sd = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    return _check(sd), sha


def _is_npz(data):
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = z.namelist()
            if not any(n.endswith(".npy") for n in names):
                return False  # a torch .pt (also a zip archive)
            if sorted(names) not in (sorted(k + ".npy" for k in KEYS), sorted(k + ".npy" for k in KEYS_V2)):
                raise ValueError("npz must hold exactly the v1 or the v2 arrays: %s" % ", ".join(KEYS))
            for i in z.infolist():
                n = 1
                for d in ALL_SHAPES[i.filename[:-4]]:
                    n *= d
                if i.file_size > 8 * n + 4096:
                    raise ValueError("%s is larger than its shape allows" % i.filename)
            return not any(n.endswith(".pkl") or n == "data.pkl" or "/" in n for n in names)
    except zipfile.BadZipFile:
        return False


def load_override(path):
    with open(path, "rb") as f:
        data = f.read(MAX_BYTES + 1)
    return load_override_bytes(data)


def base_head(v2=False):
    import torch
    sd = torch.load(BASE_CKPT, map_location="cpu", weights_only=True)
    return _check({k: sd[k] for k in (KEYS_V2 if v2 else KEYS)})


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "npz2pt":
        import torch
        sd, sha_in = load_override(sys.argv[2])
        buf = io.BytesIO(); torch.save(sd, buf); b = buf.getvalue()
        open(sys.argv[3], "wb").write(b)
        print(hashlib.sha256(b).hexdigest())
    elif cmd in ("base_npz", "base_npz_v2"):
        import numpy as np
        np.savez(sys.argv[2], **{k: v.numpy() for k, v in base_head(cmd.endswith("v2")).items()})
        print(hashlib.sha256(open(sys.argv[2], "rb").read()).hexdigest())
    elif cmd == "check":
        sd, sha = load_override(sys.argv[2])
        print(sha, len(sd), "tensors ok")
    else:
        raise SystemExit("unknown command")
