#!/usr/bin/env python
# wsp-drive (2026-11-18): build S6 / S7 routes from the CARLA 0.9.15 maps (run via with_nullrhi_carla.sh, no GPU).
# Like build_s123_routes.py: one junction-free stretch of one driving lane per route, every route on its own road and
# direction, scenario positions written as absolute coordinates. Lesson from S3 v1 (deadlock): the route scenario only
# starts when the ego is within 2 m of the trigger point, so the trigger point is the route's second waypoint and the
# scenario's own logic decides when things happen.
#   S6: block point block_distance m along the path; props from PROPS (only blueprints present on the server).
#   S7: the stretch must have an adjacent same-direction driving lane, with lane changes allowed towards the ego lane,
#       from the lead spawn to the end; lead spawned in that lane lead_ahead m along the path.
#   python build_s67_routes.py --port 36100 --out <dir> [--probe]
import argparse, hashlib, json, os, random, collections
import xml.etree.ElementTree as ET
import carla

TOWNS = ["Town01", "Town02", "Town03", "Town04", "Town05", "Town10HD"]
PRACTICE = ("Town01", "Town03", "Town04"); HELDOUT = ("Town02", "Town05", "Town10HD")
STEP = 2.0
PROPS = ["static.prop.container", "static.prop.clothcontainer", "static.prop.glasscontainer", "static.prop.kiosk_01",
         "static.prop.haybalelb", "static.prop.mailbox", "static.prop.vendingmachine", "static.prop.atm",
         "static.prop.travelcase", "static.prop.fountain", "static.prop.slide", "static.prop.swingcouch"]
PARAMS = {
    "S6": {"block_distance": ["40", "50", "60"], "n_props": ["1", "2"], "wait_s": ["15", "20"]},
    "S7": {"lead_ahead": ["20", "25", "30"], "lead_speed": ["4", "5", "6"], "cut_dist": ["10", "12", "14"],
           "cut_len": ["6", "8", "10"], "lead_model": ["vehicle.tesla.model3", "vehicle.lincoln.mkz_2020",
                                                       "vehicle.nissan.patrol_2021", "vehicle.audi.a2"]},
}
TYPE = {"S6": "WspadOddObstacle", "S7": "WspadCutInBrake"}
COUNTS = {"smoke": 2, "practice": 20, "heldout": 12, "practice_reserve": 3, "heldout_reserve": 2}


def need_length(cls, p):
    if cls == "S6":
        return float(p["block_distance"]) + 30
    return float(p["lead_ahead"]) + 110  # catch-up (~80 m at ~3 m/s closing), cut-in, stop, +25 m


def side_lane(w):
    """adjacent same-direction driving lane and the cut direction towards the ego lane, or (None, None)"""
    for get, back, ok in (("get_left_lane", "right", carla.LaneChange.Right), ("get_right_lane", "left", carla.LaneChange.Left)):
        s = getattr(w, get)()
        if s is not None and s.lane_type == carla.LaneType.Driving and s.lane_id * w.lane_id > 0 \
                and s.lane_change in (ok, carla.LaneChange.Both):
            return s, back
    return None, None


def stretches(m):
    out = []
    for w in m.generate_waypoints(STEP):
        if w.is_junction or w.lane_type != carla.LaneType.Driving:
            continue
        path = [w]
        while len(path) * STEP < 220:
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
    ap.add_argument("--out"); ap.add_argument("--seed", type=int, default=20261118)
    a = ap.parse_args()
    client = carla.Client("localhost", a.port); client.set_timeout(600)
    per_town, s7_ok = {}, {}
    props = None
    for town in TOWNS:
        world = client.load_world(town); m = world.get_map()
        if props is None:
            lib = world.get_blueprint_library()
            props = [p for p in PROPS if lib.filter(p)]
            print("props on this server:", props, flush=True)
        best = {}
        for path in stretches(m):
            rid = "%d%s" % (path[0].road_id, "+" if path[0].lane_id > 0 else "-")
            if rid not in best or len(path) > len(best[rid]):
                best[rid] = path
        # S7 candidates: adjacent lane (lane change allowed) along the whole stretch; remember the side lane per waypoint
        s7 = {}
        for rid, path in best.items():
            sides = [side_lane(w) for w in path]
            k = 0
            while k < len(sides) and sides[k][0] is not None and sides[k][1] == sides[0][1]:
                k += 1
            if k >= 2:
                s7[rid] = (k, sides[0][1], [loc(s[0]) for s in sides[:k]])
        lens = sorted(len(p) * STEP for p in best.values()); l7 = sorted(v[0] * STEP for v in s7.values())
        print(town, "stretches >=90/130 m:", sum(l >= 90 for l in lens), sum(l >= 130 for l in lens),
              "| S7 stretches >=130/160 m:", sum(l >= 130 for l in l7), sum(l >= 160 for l in l7), flush=True)
        per_town[town] = {rid: [loc(w) for w in p] for rid, p in best.items()}
        s7_ok[town] = s7
    if a.probe:
        return
    rng = random.Random("S67|%d" % a.seed)
    used = set()
    os.makedirs(a.out, exist_ok=True)
    for cls in ("S6", "S7"):
        prng = random.Random("%s|%d|params" % (cls, a.seed))
        d = os.path.join(a.out, cls); os.makedirs(d, exist_ok=True)
        man = {"cls": cls, "type": TYPE[cls], "seed": a.seed, "source": "CARLA 0.9.15 maps, junction-free stretches",
               "props": props, "routes": []}
        for split, n in COUNTS.items():
            towns = PRACTICE if split in ("practice", "smoke", "practice_reserve") else HELDOUT
            if cls == "S7":
                towns = tuple(t for t in towns if s7_ok[t])
            k = tries = 0
            while k < n and tries < 5000:
                tries += 1
                town = towns[k % len(towns)] if tries < 3000 else rng.choice(towns)
                p = {name: prng.choice(vals) for name, vals in PARAMS[cls].items()}
                L = STEP + need_length(cls, p)
                if cls == "S6":
                    cands = sorted(r for r, path in per_town[town].items() if (town, r) not in used and len(path) * STEP >= L + STEP)
                else:
                    cands = sorted(r for r, v in s7_ok[town].items() if (town, r) not in used and v[0] * STEP >= L + STEP)
                if not cands:
                    continue
                rid = rng.choice(cands); used.add((town, rid))
                path = per_town[town][rid][: int(L / STEP) + 2]
                trig = path[1]
                at = lambda dist: path[min(len(path) - 1, int(dist / STEP))]
                if cls == "S6":
                    p["prop_models"] = ",".join(prng.sample(props, int(p["n_props"])))
                    p["block_x"], p["block_y"], p["block_z"] = [str(at(float(p["block_distance"]))[c]) for c in "xyz"]
                else:
                    nl, direction, side = s7_ok[town][rid]
                    q = side[min(len(side) - 1, int(float(p["lead_ahead"]) / STEP))]
                    p["lead_x"], p["lead_y"], p["lead_z"], p["lead_yaw"] = [str(q[c]) for c in ("x", "y", "z", "yaw")]
                    p["cut_direction"] = direction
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
