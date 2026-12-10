#!/usr/bin/env python3
"""Rebuild the CARLA numbers of the paper's tables from the released per-route outcomes.
    python3 analysis/paper_tables.py <dir with final_eval/*/outcomes.json>
Per evaluation folder: strict successes, mean driving score (DS), mean route completion (RC), routes with a collision
and routes with a blocked car. With --pair A B: routes fixed / broken from A to B and the exact McNemar p."""
import json, os, sys
from math import comb

def load(d):
    """Outcomes of one evaluation. Folders <name>_ne, <name>_ne2 hold re-runs of the routes whose simulator died before
    the route was scored; their results replace the unscored entries of <name>."""
    r = dict(json.load(open(os.path.join(d, "outcomes.json")))["routes"])
    for suf in ("_ne", "_ne2"):
        f = os.path.join(d + suf, "outcomes.json")
        if os.path.exists(f): r.update(json.load(open(f))["routes"])
    return r

def row(name, r):
    n = len(r); v = list(r.values())
    ok = sum(bool(x.get("strict_success")) for x in v)
    ds = [x["DS"] for x in v if x.get("DS") is not None]; rc = [x["RC"] for x in v if x.get("RC") is not None]
    inf = [x.get("infractions") or {} for x in v]
    col = sum(any(k.startswith("collisions") for k in i) for i in inf)
    blk = sum("vehicle_blocked" in i for i in inf)
    m = lambda a: f"{sum(a) / len(a):5.1f}" if a else "   - "
    print(f"{name:26s} {ok:3d}/{n:<3d}  DS {m(ds)}  RC {m(rc)}  collision {col:3d}  blocked {blk:3d}")

def mcnemar(a, b):
    ids = sorted(set(a) & set(b))
    fixed = sum((not a[i].get("strict_success")) and bool(b[i].get("strict_success")) for i in ids)
    broken = sum(bool(a[i].get("strict_success")) and (not b[i].get("strict_success")) for i in ids)
    n = fixed + broken
    p = min(1.0, 2 * sum(comb(n, k) for k in range(0, min(fixed, broken) + 1)) / 2 ** n) if n else 1.0
    return len(ids), fixed, broken, p

if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "final_eval"
    if "--pair" in sys.argv:
        i = sys.argv.index("--pair"); a, b = sys.argv[i + 1], sys.argv[i + 2]
        n, f, br, p = mcnemar(load(os.path.join(root, a)), load(os.path.join(root, b)))
        print(f"{a} -> {b}: {n} common routes, fixed {f}, broken {br}, exact McNemar p = {p:.3f}")
    else:
        for d in sorted(os.listdir(root)):
            if d.endswith(("_ne", "_ne2")): continue
            if os.path.exists(os.path.join(root, d, "outcomes.json")): row(d, load(os.path.join(root, d)))
