#!/usr/bin/env python
# wsp-drive (2026-11-15): keep-set K candidates (prereg section 7): standard-scenario routes from carla_garage lb1_split
# (commit 48e6a6d), never a source route used by the self-built classes S1-S5. Spread over all six installed towns and
# over scenario types, fixed seed. Routes are copied unchanged except the route id (K_<nnn>).
#   python -I make_keep_candidates.py --n 160 --out $DATA_ROOT/sims/wspad_routes/K_cand --exclude-from <S*/manifest.json>...
import argparse, collections, glob, hashlib, json, os, random, re
import xml.etree.ElementTree as ET
WSP_ROOT = __import__("os").environ.get("WSP_ROOT", "/opt/wsp-drive")  # install root (code/, data/, envs/)
SRC = f"{WSP_ROOT}/data/datasets/lb1_split_48e6a6d/lb1_split"
TYPES = ["VehicleTurningRoute", "SignalizedJunctionLeftTurn", "SignalizedJunctionRightTurn", "ControlLoss",
         "DynamicObjectCrossing", "OppositeVehicleRunningRedLight", "noScenarios"]
TOWNS = ["Town01", "Town02", "Town03", "Town04", "Town05", "Town10HD"]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=160); ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=20261115); ap.add_argument("--exclude-from", action="append", default=[])
ap.add_argument("--prefix", default="K")
a = ap.parse_args()
def geokey(path):  # lb1 routes come in file-name "twins" with the same town, start and end: dedup on geometry
    t = open(path).read()
    pos = re.findall(r'<position x="([-0-9.]+)" y="([-0-9.]+)"', t)
    return (re.search(r'town="(\w+)"', t).group(1),) + tuple(round(float(v)) for v in pos[0] + pos[-1])
used, used_geo = set(), set()
for mf in a.exclude_from:  # manifests of other sets; their route files give the geometries to keep out
    for r in json.load(open(mf))["routes"]:
        used.add(r.get("source_file"))
        f = os.path.join(os.path.dirname(mf), r["id"] + ".xml")
        if os.path.exists(f):
            used_geo.add(geokey(f))
pools = collections.defaultdict(list)  # (type, town) -> files
for t in TYPES:
    for f in sorted(glob.glob(os.path.join(SRC, t, "*.xml"))):
        rel = os.path.relpath(f, SRC)
        g = geokey(f)
        if rel in used or g in used_geo:
            continue
        used_geo.add(g)  # first file of a geometry wins; its twins are skipped
        txt = open(f).read()
        if t != "noScenarios" and len(re.findall(r"<scenario ", txt)) != 1:
            continue
        pools[(t, re.search(r'town="(\w+)"', txt).group(1))].append(f)
rng = random.Random("%s|%d" % (a.prefix, a.seed))
for k in pools:
    rng.shuffle(pools[k])
cells = [(t, w) for t in TYPES for w in TOWNS if pools.get((t, w))]
picked = []
while len(picked) < a.n and any(pools[c] for c in cells):  # round robin over (type, town) cells
    for c in cells:
        if pools[c] and len(picked) < a.n:
            picked.append((c, pools[c].pop(0)))
os.makedirs(a.out, exist_ok=True)
man = {"source": "carla_garage leaderboard_2 48e6a6dbcb133220333bd65e242fbc2b492bb15b data/lb1_split", "seed": a.seed,
       "excluded_sources": len(used), "routes": []}
for i, ((t, w), f) in enumerate(picked):
    rid = "%s_%03d" % (a.prefix, i)
    tree = ET.parse(f); tree.getroot().find("route").set("id", rid)
    dst = os.path.join(a.out, rid + ".xml"); tree.write(dst, encoding="UTF-8", xml_declaration=True)
    man["routes"].append({"id": rid, "type": t, "town": w, "source_file": os.path.relpath(f, SRC),
                          "source_sha256": sha(f), "sha256": sha(dst)})
json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
open(os.path.join(a.out, "routes.txt"), "w").write("\n".join(r["id"] for r in man["routes"]) + "\n")
print(len(picked), "candidates;", dict(collections.Counter(r["type"] for r in man["routes"])))
print(dict(collections.Counter(r["town"] for r in man["routes"])))
