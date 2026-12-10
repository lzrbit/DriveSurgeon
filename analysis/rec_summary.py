#!/usr/bin/env python3
"""Summarise the recorded reruns: per trial and route, the outcome, the cut-in car, when it cut in, when the detector
unit fired and whether/when the ego collided. Writes paper/data/rec_summary.json and prints a table."""
import glob, json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recdata as rd

W = os.path.expanduser("~/wspad_runs/carla_s7kp3_wsp_r3/workspace")
BASE, EDIT = dict(np.load(W + "/head_base.npz")), dict(np.load(W + "/cands/scene_brake.npz"))
ROOT = "paper/data/rec"


def outcomes(trial_group):
    """Merged outcomes of <trial>, <trial>_ne1, ...: first evaluated result per route, and which dir holds it."""
    out = {}
    for d in [f"{ROOT}/{trial_group}"] + sorted(glob.glob(f"{ROOT}/{trial_group}_ne*")):
        f = d + "/outcomes.json"
        if not os.path.exists(f) or os.path.getsize(f) < 3:
            continue
        for k, v in json.load(open(f))["routes"].items():
            if v.get("state") == "done" and k not in out:
                out[k] = dict(v, dir=d)
    return out


SPAWN, MODEL = {}, {}
try:
    for line in open(os.path.join(ROOT, "s7spawn.tsv")):
        tr, rid, msg = line.rstrip("\n").split("\t", 2)
        m = re.search(r"at \(([-0-9.]+), ([-0-9.]+)\)", msg)
        if m:
            SPAWN[(tr.replace("clean_trial_", ""), rid)] = (float(m.group(1)), float(m.group(2)))
        mm = re.search(r"WSPAD S7: (\S+) at", msg)
        if mm:
            MODEL[rid] = mm.group(1)
except FileNotFoundError:
    pass


def to_world(run):
    """World x, y of every 'ahead' slot (the dump stores x forward, y right in the ego frame)."""
    ah = run["ahead"]; yaw = np.radians(run["ego_yaw"])[:, None]; c, s = np.cos(yaw), np.sin(yaw)
    fx, fy = ah[:, :, 0], ah[:, :, 1]
    return run["ego_xy"][:, None, 0] + c * fx - s * fy, run["ego_xy"][:, None, 1] + s * fx + c * fy


def scenario_car(run, spawn, col=None, lead_model=None):
    """Actor id of the cut-in car. (1) A collision with a vehicle of the scenario's model identifies it directly.
    (2) Otherwise: the vehicle first seen in the spawn point's lane, not behind the spawn point, and no farther
    from it along the lane than it could have driven since the start (the dump keeps only the four nearest
    vehicles ahead, so the car may first appear after it has started to move)."""
    if col and lead_model and col.get("type") == lead_model and col.get("id") is not None:
        return int(col["id"])
    if spawn is None:
        return None
    Q, sq, _ = rd.ego_path(run)
    s0, l0 = rd.project_on_path(Q, sq, np.asarray(spawn, float))
    wx, wy = to_world(run); ah = run["ahead"]; ids = ah[:, :, 3]; t = run["t"]
    first = {}
    for i in range(len(ah)):
        for j in range(ah.shape[1]):
            k = ids[i, j]
            if np.isfinite(k) and int(k) not in first:
                first[int(k)] = (i, j)
    best = None
    for k, (i, j) in first.items():
        sp, lp = rd.project_on_path(Q, sq, np.array([wx[i, j], wy[i, j]]))
        ds = sp - s0
        if abs(lp - l0) < 1.2 and -2.0 <= ds <= 7.0 * t[i] + 3.0:
            cand = (i, abs(ds), k)
            best = cand if best is None or cand < best else best
    return best[2] if best else None


def car_track(run, car_id):
    """World x, y of the car per step (NaN when it is not among the recorded vehicles ahead)."""
    wx, wy = to_world(run); sel = run["ahead"][:, :, 3] == car_id
    ok, j = sel.any(1), sel.argmax(1); t = np.arange(len(sel))
    return np.stack([np.where(ok, wx[t, j], np.nan), np.where(ok, wy[t, j], np.nan)], 1)


def cutin_path(run, car_id):
    """(step, lat, gap): first step at which the car, ahead of the ego, is within 1.5 m of the ego's driven path after
    having been more than 2.5 m beside it; lat/gap are per-step arrays (see recdata.along_path)."""
    if car_id is None:
        return None, None, None
    lat, gap = rd.along_path(run, car_track(run, car_id))
    beside = np.isfinite(lat) & (lat > 2.5) & (gap > 0)
    inlane = np.isfinite(lat) & (lat < 1.5) & (gap > 0)
    for i in np.flatnonzero(inlane):
        if beside[:i].any():
            return int(i), lat, gap
    return None, lat, gap


def cutin(run, car_id):
    """Step at which the cut-in car starts to enter the ego lane: first step with it ahead and less than 2.7 m
    from the ego's lane centre, after it has been in the next lane (more than 3 m away)."""
    if car_id is None:
        return None
    ah = run["ahead"]; sel = ah[:, :, 3] == car_id
    ok, j = sel.any(1), sel.argmax(1); t_idx = np.arange(len(ah))
    fy = np.where(ok, ah[t_idx, j, 1], np.nan)
    side = ok & (np.abs(fy) > 3.0); inl = ok & (np.abs(fy) < 2.7)
    for i in np.flatnonzero(inl):
        if side[:i].any():
            return int(i)
    return None


def collision(route_dir):
    f = route_dir + "/infractions.json"
    if not os.path.exists(f):
        return None
    try:
        inf = json.load(open(f))
    except ValueError:
        return None
    rows = inf if isinstance(inf, list) else inf.get("infractions", inf)
    for r in rows if isinstance(rows, list) else []:
        if "COLLISION" in str(r.get("event_type", "")).upper() or "collided" in str(r.get("message", "")):
            m = re.search(r"id=(\d+)", str(r.get("message", ""))); ty = re.search(r"type=(\S+)", str(r.get("message", "")))
            return {"step": int(r.get("step", -1)), "id": int(m.group(1)) if m else None, "type": ty.group(1) if ty else None,
                    "msg": r.get("message", "")[:90]}
    return None


def main():
    res = {}
    groups = sorted({re.sub(r"_ne\d+$", "", os.path.basename(d)) for d in glob.glob(f"{ROOT}/rec_*")})
    for g in groups:
        oc = outcomes(g); res[g] = {}
        for rid, o in sorted(oc.items()):
            ld = f"{o['dir']}/light/{rid}"
            row = {"strict": bool(o.get("strict_success")), "status": o.get("status"), "DS": o.get("DS"),
                   "infractions": o.get("infractions"), "dir": o["dir"]}
            try:
                run = rd.load_run(ld); s = rd.signals(run, BASE, EDIT)
                row["steps"] = int(len(s["t"]))
                col = collision(f"{o['dir']}/routes/{rid}")
                row["collision"] = col
                car = scenario_car(run, SPAWN.get((os.path.basename(o["dir"]), rid)), col, MODEL.get(rid)) if rid.startswith("S7") else None
                row["cut_id"] = car
                row["col_with_cut_car"] = bool(col and car is not None and col.get("id") == car)
                i, lat, gap = cutin_path(run, car)
                if lat is not None:
                    seen = np.isfinite(lat)
                    row["car_min_lat"] = float(np.nanmin(lat)) if seen.any() else None
                    row["car_min_gap"] = float(np.nanmin(np.where(gap > -2, gap, np.nan))) if seen.any() else None
                if i is not None:
                    row.update(cut_step=i, cut_t=float(s["t"][i]), ego_speed_at_cut=float(s["ego_speed"][i]))
                    fire = np.flatnonzero(s["score"][max(0, i - 60):] > rd.THRESH)
                    row["score_fire_rel_s"] = float((fire[0] - min(i, 60)) * 0.05) if len(fire) else None
                    gate = np.flatnonzero(s["p_stop"][max(0, i - 60):] > 0.9)
                    row["gate_rel_s"] = float((gate[0] - min(i, 60)) * 0.05) if len(gate) else None
                    gg = gap[i:]; row["min_gap_after"] = float(np.nanmin(gg[gg > -2])) if np.isfinite(gg).any() and (gg > -2).any() else None
                row["score_max"] = float(s["score"].max()); row["frac_score_above"] = float((s["score"] > rd.THRESH).mean())
            except FileNotFoundError:
                row["steps"] = None
            res[g][rid] = row
        n = len(res[g]); k = sum(r["strict"] for r in res[g].values())
        print(f"== {g}: {k}/{n} strict")
        for rid, r in res[g].items():
            col = r.get("collision")
            print(f"  {rid} {'OK  ' if r['strict'] else 'FAIL'} DS={r['DS']} steps={r.get('steps')} cut@{r.get('cut_t')} "
                  f"v={r.get('ego_speed_at_cut')} fire={r.get('score_fire_rel_s')} gate={r.get('gate_rel_s')} "
                  f"mingap={r.get('min_gap_after')} col={'step %s id %s' % (col['step'], col['id']) if col else None} car={r.get('cut_id')} colcar={r.get('col_with_cut_car')} minlat={r.get('car_min_lat')} mingap_any={r.get('car_min_gap')} "
                  f"above={r.get('frac_score_above')}")
    json.dump(res, open("paper/data/rec_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
