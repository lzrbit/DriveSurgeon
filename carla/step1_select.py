#!/usr/bin/env python
# wsp-drive (2026-11-15): step 1 of prereg section 9 — solvability, replacement and class entry
# (prereg sections 4-5, addenda 2, 4 and 5). Rules (addendum 5):
#   - a route is usable if the base OR the PDM-Lite expert strictly succeeds on it; the expert is run only where the
#     base failed;
#   - base and expert both fail -> unsolvable -> replaced by the first unused reserve of the same split (same town
#     first, then any town), itself checked the same way;
#   - a base run that is not evaluable (30-min timeout) leaves the route out without replacement;
#   - fail rate = base failures on usable routes / usable routes; a class enters if failures >= 8 and rate >= 40 %.
# split="practice" uses the practice sample (entry); split="heldout" builds the repair set F after entry.
# Prints a table, writes JSON, and lists the runs still needed (base on reserves, expert on base failures).
#   python step1_select.py [--split practice|heldout] [--json out.json]
import argparse, json, os, sys
WSP_ROOT = __import__("os").environ.get("WSP_ROOT", "/opt/wsp-drive")  # install root (code/, data/, envs/)
sys.path.insert(0, f"{WSP_ROOT}/code/carla")
from summarize_batch import summarize  # noqa: E402
R = f"{WSP_ROOT}/data/sims/wspad_routes"; S = f"{WSP_ROOT}/data/sims"
_T = os.environ.get("WSPAD_STEP1_TAG", "step1")  # 2026-11-17: "step1v2" for the S3 v2 re-selection
EXPERT_PREFIX, BASE_PREFIX = S + "/expert/" + _T + "_", S + "/b2d/clean_" + _T + "_"


DUPLICATES = []


def outcomes(prefix):
    """first finished run of each route across batches (by batch name); later runs are reported, not used"""
    res = {}
    parent = os.path.dirname(prefix)
    for name in sorted(os.listdir(parent)):
        d = os.path.join(parent, name)
        if d.startswith(prefix) and os.path.isdir(d):
            for rid, r in summarize(d)[1].items():
                finished = r.get("state") in ("done", "not_evaluable", "not_built")
                if rid in res and res[rid].get("state") in ("done", "not_evaluable", "not_built"):
                    if finished:
                        DUPLICATES.append((rid, name))
                    continue
                res[rid] = r
    return res


def judge(rid, base, expert):
    """-> (kind, need) with kind in success | failure | unsolvable | not_evaluable | pending"""
    b = base.get(rid, {})
    if b.get("state") == "not_built":
        return "unsolvable", None  # scenario never built: replaced like an unsolvable route (prereg addendum 6)
    if b.get("state") == "not_evaluable":
        return "not_evaluable", None
    if b.get("state") != "done":
        return "pending", ("base", rid)
    if b["strict_success"]:
        return "success", None
    e = expert.get(rid, {})
    if e.get("state") == "not_evaluable":
        return "not_evaluable", None  # expert timeout or crash: neither failure nor unsolvable (addendum 6)
    if e.get("state") == "not_built":
        return "unsolvable", None
    if e.get("state") != "done":
        return "pending", ("expert", rid)
    if e["strict_success"]:
        return "failure", None
    return "unsolvable", None


def build(sample, reserves, base, expert):
    final, needs, used = [], [], set()
    for r in sample:
        kind, need = judge(r["id"], base, expert)
        if kind != "unsolvable":
            final.append((r["id"], kind))
            if need: needs.append(need)
            continue
        cands = [x for x in reserves if x["town"] == r["town"]] + [x for x in reserves if x["town"] != r["town"]]
        placed = False
        for x in cands:
            if x["id"] in used:
                continue
            k2, n2 = judge(x["id"], base, expert)
            if k2 == "unsolvable":
                used.add(x["id"]); continue
            used.add(x["id"])
            final.append((x["id"], k2 + "|replaces_" + r["id"]))
            if n2: needs.append(n2)
            placed = True
            break
        if not placed:
            final.append((r["id"], "unsolvable_no_reserve_left"))
    return final, needs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="practice"); ap.add_argument("--json")
    a = ap.parse_args()
    base, expert = outcomes(BASE_PREFIX), outcomes(EXPERT_PREFIX)
    report, all_needs = {}, []
    for c in ("S1", "S2", "S3", "S4", "S5"):
        man = json.load(open(os.path.join(R, c, "manifest.json")))["routes"]
        sample = [r for r in man if r["split"] == a.split]
        reserves = sorted([r for r in man if r["split"] == a.split + "_reserve"], key=lambda r: r["order"])
        final, needs = build(sample, reserves, base, expert)
        kinds = [k.split("|")[0] for _, k in final]
        fail, succ = kinds.count("failure"), kinds.count("success")
        n = fail + succ
        rate = fail / n if n else None
        pending = kinds.count("pending")
        report[c] = {"final": final, "needs": needs, "failures": fail, "successes": succ,
                     "not_evaluable": kinds.count("not_evaluable"), "pending": pending,
                     "no_reserve_left": kinds.count("unsolvable_no_reserve_left"), "fail_rate": rate,
                     "enters": None if pending else (fail >= 8 and rate is not None and rate >= 0.4)}
        all_needs += needs
        print("%s %s: usable %2d | base fail %2d (%s) | not evaluable %d | unsolvable w/o reserve %d | pending %d | enters %s"
              % (c, a.split, n, fail, "-" if rate is None else "%.0f%%" % (100 * rate), kinds.count("not_evaluable"),
                 kinds.count("unsolvable_no_reserve_left"), pending, report[c]["enters"]))
    nb = [rid for kind, rid in all_needs if kind == "base"]; ne = [rid for kind, rid in all_needs if kind == "expert"]
    print("need base runs (%d): %s" % (len(nb), " ".join(nb)))
    print("need expert runs (%d): %s" % (len(ne), " ".join(ne)))
    if DUPLICATES:
        print("WARNING routes finished in more than one batch (first kept):", DUPLICATES)
    if a.json:
        json.dump({"split": a.split, "classes": report, "need_base": nb, "need_expert": ne}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
