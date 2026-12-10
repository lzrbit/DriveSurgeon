#!/usr/bin/env python
# wsp-drive (2026-11-15): per-route outcomes of one batch folder (TFv6 runs: checkpoint_endpoint.json; expert runs:
# result.json). Strict success = Completed/Perfect and no infraction other than min_speed. Timeouts (EVAL_EXIT=124) and
# routes without a record, simulator/agent crashes are "not evaluable"; a run whose scenario was skipped or ignored
# by the route builder is "not_built".
#   python -I summarize_batch.py <batch dir> [--routes list.txt] [--json out.json]
#   from summarize_batch import summarize; summary, rows = summarize(batch_dir, want=None)
import argparse, glob, json, os, re


def _record(d):
    for name in ("checkpoint_endpoint.json", "result.json"):
        p = os.path.join(d, name)
        if os.path.exists(p):
            try:
                recs = json.load(open(p))["_checkpoint"]["records"]
                return recs[0] if recs else None
            except Exception:
                return None
    return None


def summarize(batch_dir, want=None):
    rows = {}
    for d in sorted(glob.glob(os.path.join(batch_dir, "*", ""))):
        rid = os.path.basename(os.path.dirname(d))
        if rid.startswith(".") or (want and rid not in want):
            continue
        log = os.path.join(d, "eval.log")
        txt = open(log, errors="ignore").read() if os.path.exists(log) else ""
        m = re.search(r"EVAL_EXIT=(\d+) WALL_S=(\d+)", txt)
        if not m:
            rows[rid] = {"state": "running"}
            continue
        skipped = ("Skipping scenario" in txt) or ("Ignoring scenario" in txt)
        r = {"exit": int(m.group(1)), "wall_s": int(m.group(2)), "scenario_skipped": skipped}
        rec = _record(d)
        st = (rec or {}).get("status", "").lower()
        if r["exit"] == 124 or rec is None or "crash" in st or "set up" in st or "rejected" in st:
            r["state"] = "not_evaluable"
        elif skipped:
            r["state"] = "not_built"  # the scenario never existed on this run: not an instance of its class
        else:
            inf = {k: len(v) for k, v in rec["infractions"].items() if v}
            other = {k: n for k, n in inf.items() if k != "min_speed_infractions"}
            r.update(state="done", status=rec["status"], DS=round(rec["scores"]["score_composed"], 2),
                     RC=round(rec["scores"]["score_route"], 2), infractions=inf,
                     strict_success=rec["status"] in ("Completed", "Perfect") and not other)
        rows[rid] = r
    for rid in (want or []):
        rows.setdefault(rid, {"state": "missing"})
    done = [r for r in rows.values() if r.get("state") == "done"]
    summary = {"routes": len(rows), "done": len(done), "strict_success": sum(r["strict_success"] for r in done),
               "not_evaluable": sum(r.get("state") == "not_evaluable" for r in rows.values()),
               "running_or_missing": sum(r.get("state") in ("running", "missing") for r in rows.values()),
               "not_built": sum(r.get("state") == "not_built" for r in rows.values())}
    return summary, rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dir"); ap.add_argument("--routes"); ap.add_argument("--json")
    a = ap.parse_args()
    want = [l.strip() for l in open(a.routes) if l.strip()] if a.routes else None
    summary, rows = summarize(a.dir, want)
    print(json.dumps(summary))
    if a.json:
        json.dump({"summary": summary, "routes": rows}, open(a.json, "w"), indent=1)
