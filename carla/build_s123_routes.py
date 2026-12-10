#!/usr/bin/env python
# wsp-drive (2026-11-15, v2 after the code review): build S1-S3 routes straight from the map, against a CARLA server
# started with -nullrhi (no GPU). Each route is one junction-free stretch of a single driving lane: 20 m lead-in to the
# trigger, then exactly the length the scenario needs, ending mid-block (no end-of-route junction). Scenario positions
# (block, walker start, lead spawn and brake point) are computed along that path and written into the XML as absolute
# coordinates. Every route uses its own road and driving direction; no two routes of any class share one.
#   python build_s123_routes.py --port 36100 --probe            # counts of usable stretches per town and length
#   python build_s123_routes.py --port 36100 --out <dir> --seed 20261115
import argparse, hashlib, json, math, os, random, collections
import xml.etree.ElementTree as ET
import carla

TOWNS = ["Town01", "Town02", "Town03", "Town04", "Town05", "Town10HD"]
PRACTICE = ("Town01", "Town03", "Town04"); HELDOUT = ("Town02", "Town05", "Town10HD")
LEAD_IN = 20.0; STEP = 2.0
PARAMS = {
    "S1": {"block_distance": ["40", "50", "60"], "wait_s": ["15", "20", "25", "30"],
           "blocker_model": ["vehicle.carlamotors.carlacola", "vehicle.volkswagen.t2", "vehicle.mercedes.sprinter",
                             "vehicle.tesla.model3"]},
    "S2": {"walker_distance": ["25", "30", "35"], "walkers": ["1", "2", "3"], "walker_speed": ["0.8", "1.0", "1.2", "1.5"],
           "walk_s": ["15", "20", "25"]},
    "S3": {"lead_drive": ["30", "40", "50"], "brake_lights": ["on", "off"]},
}
TYPE = {"S1": "WspadFullyBlocked", "S2": "WspadPedestriansOnRoad", "S3": "WspadLeadHardBrake"}
COUNTS = {"practice": 20, "heldout": 12, "smoke": 1, "practice_reserve": 3, "heldout_reserve": 2}


def need_length(cls, p):
    """metres after the trigger the scenario needs (junction-free), incl. 25 m of driving after it ends"""
    if cls == "S1":
        return float(p["block_distance"]) + 25
    if cls == "S2":
        return float(p["walker_distance"]) + float(p["walker_speed"]) * float(p["walk_s"]) + 25
    return 25 + float(p["lead_drive"]) + 25 + 25  # lead spawn 25 m ahead, drives, stops (<~15 m), +25 m


def stretches(m):
    """(start waypoint, junction-free path) per driving lane segment start; longest per road kept later"""
    out = []
    for w in m.generate_waypoints(STEP):
        if w.is_junction or w.lane_type != carla.LaneType.Driving:
            continue
        path = [w]
        while len(path) * STEP < 200:
            n = path[-1].next(STEP)
            if not n or n[0].is_junction or n[0].lane_type != carla.LaneType.Driving:
                break
            path.append(n[0])
        out.append(path)
    return out


def loc(w):
    t = w.transform
    return {"x": round(t.location.x, 2), "y": round(t.location.y, 2), "z": round(t.location.z, 2),
            "yaw": round(t.rotation.yaw, 2)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=36100); ap.add_argument("--probe", action="store_true")
    ap.add_argument("--out"); ap.add_argument("--seed", type=int, default=20261115)
    a = ap.parse_args()
    client = carla.Client("localhost", a.port); client.set_timeout(600)
    per_town = {}
    for town in TOWNS:
        m = client.load_world(town).get_map()
        best = {}
        for path in stretches(m):  # keep the longest stretch per road (one route per road at most)
            rid = "%d%s" % (path[0].road_id, "+" if path[0].lane_id > 0 else "-")  # one stretch per road and direction
            if rid not in best or len(path) > len(best[rid]):
                best[rid] = path
        per_town[town] = best
        lens = sorted(len(p) * STEP for p in best.values())
        print(town, "roads with stretch >=100/130/160 m:", sum(l >= 100 for l in lens), sum(l >= 130 for l in lens),
              sum(l >= 160 for l in lens), flush=True)
        if not a.probe:
            per_town[town] = {rid: [loc(w) for w in p] for rid, p in best.items()}
    if a.probe:
        return
    rng = random.Random("S123|%d" % a.seed)
    used = set()
    os.makedirs(a.out, exist_ok=True)
    for cls in ("S1", "S2", "S3"):
        prng = random.Random("%s|%d|params" % (cls, a.seed))
        d = os.path.join(a.out, cls); os.makedirs(d, exist_ok=True)
        man = {"cls": cls, "type": TYPE[cls], "seed": a.seed, "source": "CARLA 0.9.15 maps, junction-free stretches",
               "routes": []}
        for split, n in COUNTS.items():
            towns = PRACTICE if split in ("practice", "smoke", "practice_reserve") else HELDOUT
            k = 0; tries = 0
            while k < n and tries < 5000:
                tries += 1
                town = towns[k % len(towns)] if tries < 3000 else rng.choice(towns)
                p = {name: prng.choice(vals) for name, vals in PARAMS[cls].items()}
                L = LEAD_IN + need_length(cls, p)
                cands = sorted(rid for rid, path in per_town[town].items() if (town, rid) not in used and len(path) * STEP >= L + STEP)
                if not cands:
                    continue
                rid = rng.choice(cands); used.add((town, rid))
                path = per_town[town][rid][: int(L / STEP) + 2]
                trig = path[int(LEAD_IN / STEP)]
                at = lambda dist: path[min(len(path) - 1, int((LEAD_IN + dist) / STEP))]
                if cls == "S1":
                    p["block_x"], p["block_y"], p["block_z"] = [str(at(float(p["block_distance"]))[c]) for c in "xyz"]
                elif cls == "S2":
                    p["walker_x"], p["walker_y"], p["walker_z"] = [str(at(float(p["walker_distance"]))[c]) for c in "xyz"]
                else:
                    p["lead_x"], p["lead_y"], p["lead_z"], p["lead_yaw"] = [str(at(25.0)[c]) for c in ("x", "y", "z", "yaw")]
                    p["brake_x"], p["brake_y"], p["brake_z"] = [str(at(25.0 + float(p["lead_drive"]))[c]) for c in "xyz"]
                tag = {"practice": "p", "heldout": "h", "smoke": "s", "practice_reserve": "pr", "heldout_reserve": "hr"}[split]
                rid_s = "%s_%s_%02d" % (cls, tag, k)
                root = ET.Element("routes"); r = ET.SubElement(root, "route", {"id": rid_s, "town": town})
                wps = ET.SubElement(r, "waypoints")
                for q in path:
                    ET.SubElement(wps, "position", {"x": str(q["x"]), "y": str(q["y"]), "z": str(q["z"])})
                scs = ET.SubElement(r, "scenarios")
                sc = ET.SubElement(scs, "scenario", {"name": TYPE[cls] + "_1", "type": TYPE[cls]})
                ET.SubElement(sc, "trigger_point", {k2: str(trig[k2]) for k2 in ("x", "y", "z", "yaw")})
                for name, v in p.items():
                    ET.SubElement(sc, name, {"value": v})
                f = os.path.join(d, rid_s + ".xml"); ET.ElementTree(root).write(f, encoding="UTF-8", xml_declaration=True)
                man["routes"].append({"id": rid_s, "split": split, "order": k, "town": town, "road_id": rid,
                                      "length_m": round(len(path) * STEP, 1), "params": p,
                                      "sha256": hashlib.sha256(open(f, "rb").read()).hexdigest()})
                k += 1
            if k < n:
                print("WARNING %s %s: only %d of %d routes" % (cls, split, k, n))
        json.dump(man, open(os.path.join(d, "manifest.json"), "w"), indent=1)
        for split in COUNTS:
            open(os.path.join(d, "routes_%s.txt" % split), "w").write(
                "\n".join(r["id"] for r in man["routes"] if r["split"] == split) + "\n")
        print(cls, dict(collections.Counter((r["split"], r["town"]) for r in man["routes"])), flush=True)


if __name__ == "__main__":
    main()
