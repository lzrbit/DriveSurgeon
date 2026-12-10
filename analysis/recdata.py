"""Load the light per-step dumps written by patch_light_dump.py and derive the signals used in figures and videos."""
import glob, os
import numpy as np

SPEED_CLASSES = np.array([0.0, 4.0, 8.0, 10.0, 13.888889, 16.0, 17.777779, 20.0])
P0 = "planning_decoder.target_speed_decoder."
THRESH, UNIT = 0.6, 5


def load_run(route_dir):
    """All steps of the last attempt in route_dir (a route that was re-queued after a CARLA crash restarts at n = 1)."""
    fs = sorted(glob.glob(os.path.join(route_dir, "chunk_*.npz")))
    if not fs:
        raise FileNotFoundError(route_dir)
    parts = [dict(np.load(f)) for f in fs]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.argsort(d["t_wall"], kind="stable")
    d = {k: v[order] for k, v in d.items()}
    starts = np.flatnonzero(d["n"] == 1)
    if len(starts):
        d = {k: v[starts[-1]:] for k, v in d.items()}
    d["t"] = d["sim_t"] - d["sim_t"][0]
    return d


def softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def signals(run, base, edit):
    """Per-step signals. `base` / `edit`: dicts of the head tensors (original and edited)."""
    q = run["speed_query"].astype(np.float64)
    w, b = edit[P0 + "0.weight"][UNIT].astype(np.float64), float(edit[P0 + "0.bias"][UNIT]) + THRESH
    score = q @ w + b                                   # detector score of the edit, on this run's features
    act_edit = np.maximum(score - THRESH, 0.0)          # activation of unit 5 under the edited weights
    act_base = np.maximum(q @ base[P0 + "0.weight"][UNIT].astype(np.float64) + float(base[P0 + "0.bias"][UNIT]), 0.0)
    p = softmax(run["speed_logits"].astype(np.float64))
    ahead = run["ahead"]                                # (T, 4, 4): x forward, y right, speed, actor id
    inlane = np.where(np.abs(ahead[:, :, 1]) < 1.8, ahead[:, :, 0], np.inf)
    gap = inlane.min(1); gap[~np.isfinite(gap)] = np.nan
    return {"t": run["t"], "score": score, "act_edit": act_edit, "act_base": act_base, "p_stop": p[:, 0], "probs": p,
            "target_speed": run["target_speed"], "ego_speed": run["ego_speed"], "gap": gap,
            "gain_term": float(edit[P0 + "2.weight"][0, UNIT]) * act_edit}


def ego_path(run):
    """Polyline of the ego's own drive (world x, y), with arc length; standstill duplicates removed."""
    P = run["ego_xy"].astype(np.float64)
    seg = np.hypot(*np.diff(P, axis=0).T); s = np.concatenate([[0.0], np.cumsum(seg)])
    keep = np.concatenate([[True], seg > 0.05])
    return P[keep], s[keep], s


def along_path(run, car_xy):
    """For each step, the car's lateral distance to the ego's driven path and its arc-length gap ahead of the ego
    (centre to centre). Robust on curves, unlike offsets in the ego frame. car_xy: (T, 2) world, NaN when unseen."""
    Q, sq, s_ego = ego_path(run)
    A, B = Q[:-1], Q[1:]; AB = B - A; lab = np.maximum((AB * AB).sum(1), 1e-9); seglen = np.sqrt(lab)
    lat = np.full(len(car_xy), np.nan); gap = np.full(len(car_xy), np.nan)
    for i in np.flatnonzero(np.isfinite(car_xy[:, 0])):
        p = car_xy[i]; AP = p - A
        tt = np.clip((AP * AB).sum(1) / lab, 0.0, 1.0)
        proj = A + tt[:, None] * AB; d = np.hypot(*(p - proj).T)
        k = int(np.argmin(d))
        lat[i] = d[k]; gap[i] = sq[k] + tt[k] * seglen[k] - s_ego[i]
    return lat, gap


def project_on_path(Q, sq, p):
    """Arc length along the ego path and signed lateral offset (sign: side of the path) of world point p."""
    A, B = Q[:-1], Q[1:]; AB = B - A; lab = np.maximum((AB * AB).sum(1), 1e-9)
    tt = np.clip(((p - A) * AB).sum(1) / lab, 0.0, 1.0)
    proj = A + tt[:, None] * AB; d = np.hypot(*(p - proj).T); k = int(np.argmin(d))
    tang = AB[k] / np.sqrt(lab[k]); r = p - proj[k]
    side = np.sign(tang[0] * r[1] - tang[1] * r[0]) or 1.0
    return sq[k] + tt[k] * np.sqrt(lab[k]), side * d[k]
