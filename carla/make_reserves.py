#!/usr/bin/env python
# wsp-drive (2026-11-15): reserve routes per self-built class (prereg addendum 2: an expert-unsolvable sample route is
# replaced by the next reserve route of the same town, in reserve order). Reserves are drawn AFTER all main samples, from
# the class's source pool minus every source route already used by S1-S5, K_cand and R_routes, so existing sets stay
# unchanged. Same scenario type and parameter scheme as the class (parameters drawn with seed "<cls>|<seed>|reserve").
#   python -I make_reserves.py --cls S1 --practice 6 --heldout 4
import argparse, collections, glob, hashlib, json, os, random, re
import xml.etree.ElementTree as ET
WSP_ROOT = __import__("os").environ.get("WSP_ROOT", "/opt/wsp-drive")  # install root (code/, data/, envs/)
SRC = f"{WSP_ROOT}/data/datasets/lb1_split_48e6a6d/lb1_split"; R = f"{WSP_ROOT}/data/sims/wspad_routes"
PRACTICE = ("Town01", "Town03", "Town04"); HELDOUT = ("Town02", "Town05", "Town10HD")
PARAMS = {"S1": {"block_distance": ["50", "60", "70"], "wait_s": ["15", "20", "25", "30"],
                 "blocker_model": ["vehicle.carlamotors.carlacola", "vehicle.volkswagen.t2", "vehicle.mercedes.sprinter",
                                   "vehicle.tesla.model3"]},
          "S2": {"walker_distance": ["25", "30", "35"], "walkers": ["1", "2", "3"], "walker_speed": ["0.8", "1.0", "1.2", "1.5"],
                 "walk_s": ["20", "25", "30"]},
          "S3": {"brake_lights": ["on", "off"]},
          "S4": {},
          "S5": {"blocker_model": ["static.prop.kiosk_01", "static.prop.clothcontainer", "static.prop.glasscontainer",
                                   "static.prop.busstop", "static.prop.atm", "static.prop.slide"]}}
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
ap = argparse.ArgumentParser(); ap.add_argument("--cls", required=True); ap.add_argument("--practice", type=int, default=6)
ap.add_argument("--heldout", type=int, default=4); ap.add_argument("--seed", type=int, default=20261115)
a = ap.parse_args()
man_path = os.path.join(R, a.cls, "manifest.json"); man = json.load(open(man_path))
src_type, new_type = man["src_type"], man["new_type"]
used = set()
for mf in [os.path.join(R, c, "manifest.json") for c in ("S1", "S2", "S3", "S4", "S5")] + \
          [os.path.join(R, "K_cand", "manifest.json"), os.path.join(R, "R_routes", "manifest.json")]:
    used |= {r["source_file"] for r in json.load(open(mf))["routes"]}
by_town = collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(SRC, src_type, "*.xml"))):
    if os.path.relpath(f, SRC) in used: continue
    txt = open(f).read()
    if len(re.findall(r"<scenario ", txt)) != 1: continue
    by_town[re.search(r'town="(\w+)"', txt).group(1)].append(f)
rng = random.Random("%s|%d|reserve" % (a.cls, a.seed)); prng = random.Random("%s|%d|reserve-params" % (a.cls, a.seed))
def draw(towns, n):
    pools = {t: sorted(by_town.get(t, [])) for t in towns}
    for t in towns: rng.shuffle(pools[t])
    out = []
    while len(out) < n and any(pools.values()):
        for t in towns:
            if pools[t] and len(out) < n: out.append(pools[t].pop(0))
    return out
new = []
for split, towns, n, tag in (("practice_reserve", PRACTICE, a.practice, "pr"), ("heldout_reserve", HELDOUT, a.heldout, "hr")):
    for i, f in enumerate(draw(towns, n)):
        rid = "%s_%s_%02d" % (a.cls, tag, i)
        tree = ET.parse(f); route = tree.getroot().find("route"); route.set("id", rid)
        sc = [x for x in route.iter("scenario") if x.get("type") == src_type][0]
        sc.set("type", new_type); sc.set("name", new_type + "_1")
        params = {}
        for name, vals in PARAMS[a.cls].items():
            for old in sc.findall(name): sc.remove(old)
            params[name] = prng.choice(vals); ET.SubElement(sc, name, {"value": params[name]})
        dst = os.path.join(R, a.cls, rid + ".xml"); tree.write(dst, encoding="UTF-8", xml_declaration=True)
        new.append({"id": rid, "split": split, "order": i, "town": route.get("town"), "source_file": os.path.relpath(f, SRC),
                    "source_sha256": sha(f), "params": params, "sha256": sha(dst)})
man["routes"] = [r for r in man["routes"] if not r["split"].endswith("_reserve")] + new
man["reserve_rule"] = "replace an expert-unsolvable sample route by the first unused reserve of the same town, in order"
json.dump(man, open(man_path, "w"), indent=1)
for split in ("practice_reserve", "heldout_reserve"):
    open(os.path.join(R, a.cls, "routes_%s.txt" % split), "w").write("\n".join(r["id"] for r in new if r["split"] == split) + "\n")
print(a.cls, dict(collections.Counter((r["split"], r["town"]) for r in new)))
