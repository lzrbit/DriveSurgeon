#!/usr/bin/env python
# wsp-drive (2026-11-15): build self-built scenario route sets from carla_garage lb1_split routes (commit 48e6a6d).
# Keeps each source route's geometry and trigger point, swaps the scenario type for our own class, and splits by town as
# pre-registered (refine-logs/carla_hybrid_prereg_2026-11-15.md, sections 3-5): practice Town01/03/04, held-out
# Town02/05/10HD. A separate "smoke" split (routes outside both samples) is for functional checks only.
#   python -I make_scenario_routes.py --cls S4 --src-type OppositeVehicleRunningRedLight \
#       --new-type WspadCarRunningRedLight --practice 20 --heldout 12 --smoke 2 --seed 20261115 --out <dir>
import argparse, collections, glob, hashlib, json, os, random, re
import xml.etree.ElementTree as ET
WSP_ROOT = __import__("os").environ.get("WSP_ROOT", "/opt/wsp-drive")  # install root (code/, data/, envs/)

PRACTICE = ("Town01", "Town03", "Town04")
HELDOUT = ("Town02", "Town05", "Town10HD")
SRC = f"{WSP_ROOT}/data/datasets/lb1_split_48e6a6d/lb1_split"


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def round_robin(by_town, towns, n, rng):
    """n routes spread as evenly as possible over towns; each town's list is shuffled with the fixed seed."""
    pools = {t: sorted(by_town.get(t, [])) for t in towns}
    for t in towns:
        rng.shuffle(pools[t])
    picked = []
    while len(picked) < n and any(pools.values()):
        for t in towns:
            if pools[t] and len(picked) < n:
                picked.append(pools[t].pop(0))
    if len(picked) < n:
        raise SystemExit("only %d source routes for %s" % (len(picked), towns))
    return picked, pools


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True)
    ap.add_argument("--src-type", required=True)
    ap.add_argument("--new-type", required=True)
    ap.add_argument("--practice", type=int, default=20)
    ap.add_argument("--heldout", type=int, default=12)
    ap.add_argument("--smoke", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261115)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude-from", action="append", default=[],
                    help="manifest.json of another class: never reuse its source routes (keeps classes disjoint)")
    ap.add_argument("--param-choice", action="append", default=[],
                    help="NAME=v1,v2,...: add <NAME value=vk/> to the scenario, vk drawn per route with the fixed seed")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(SRC, a.src_type, "*.xml")))
    used = set()
    for mf in a.exclude_from:
        used |= {r["source_file"] for r in json.load(open(mf))["routes"]}
    files = [f for f in files if os.path.relpath(f, SRC) not in used]
    print("excluded %d source routes already used by other classes" % len(used))
    by_town = collections.defaultdict(list)
    skipped = 0
    for f in files:
        txt = open(f).read()
        if len(re.findall(r'<scenario ', txt)) != 1:  # only routes with exactly one scenario (of the source type)
            skipped += 1
            continue
        town = re.search(r'town="(\w+)"', txt).group(1)
        by_town[town].append(f)
    print("source routes: %d, skipped (not exactly one scenario): %d" % (len(files), skipped))
    rng = random.Random("%s|%d" % (a.cls, a.seed))
    practice, left_p = round_robin(by_town, PRACTICE, a.practice, rng)
    heldout, _ = round_robin(by_town, HELDOUT, a.heldout, rng)
    smoke, _ = round_robin(left_p, PRACTICE, a.smoke, rng)  # never in the practice or held-out samples
    choices = [(kv.split("=", 1)[0], kv.split("=", 1)[1].split(",")) for kv in a.param_choice]
    prng = random.Random("%s|%d|params" % (a.cls, a.seed))

    os.makedirs(a.out, exist_ok=True)
    manifest = {"cls": a.cls, "src_type": a.src_type, "new_type": a.new_type, "seed": a.seed,
                "source": "carla_garage leaderboard_2 48e6a6dbcb133220333bd65e242fbc2b492bb15b data/lb1_split",
                "routes": []}
    for split, lst in (("practice", practice), ("heldout", heldout), ("smoke", smoke)):
        for i, f in enumerate(lst):
            rid = "%s_%s_%02d" % (a.cls, split[0], i)
            tree = ET.parse(f)
            route = tree.getroot().find("route")
            route.set("id", rid)
            n_swapped = 0
            for sc in route.iter("scenario"):
                if sc.get("type") == a.src_type:
                    sc.set("type", a.new_type)
                    sc.set("name", "%s_%d" % (a.new_type, n_swapped + 1))
                    n_swapped += 1
            if n_swapped != 1:
                raise SystemExit("%s: expected exactly one %s scenario, found %d" % (f, a.src_type, n_swapped))
            params = {}
            for name, vals in choices:
                sc = [x for x in route.iter("scenario") if x.get("type") == a.new_type][0]
                for old in sc.findall(name):
                    sc.remove(old)
                params[name] = prng.choice(vals)
                ET.SubElement(sc, name, {"value": params[name]})
            dst = os.path.join(a.out, rid + ".xml")
            tree.write(dst, encoding="UTF-8", xml_declaration=True)
            manifest["routes"].append({"id": rid, "split": split, "town": route.get("town"),
                                       "source_file": os.path.relpath(f, SRC), "source_sha256": sha256(f),
                                       "params": params, "sha256": sha256(dst)})
    with open(os.path.join(a.out, "manifest.json"), "w") as fo:
        json.dump(manifest, fo, indent=1)
    for split in ("practice", "heldout", "smoke"):
        ids = [r["id"] for r in manifest["routes"] if r["split"] == split]
        with open(os.path.join(a.out, "routes_%s.txt" % split), "w") as fo:
            fo.write("\n".join(ids) + "\n")
    c = collections.Counter((r["split"], r["town"]) for r in manifest["routes"])
    print(a.cls, dict(sorted(c.items())))


if __name__ == "__main__":
    main()
