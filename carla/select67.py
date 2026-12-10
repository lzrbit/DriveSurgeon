# wsp-drive 2026-11-18: S6/S7 selection record (prereg gate: >= 8 base failures and >= 40% among expert-solvable
# usable routes; a base failure the expert cannot solve is not usable; no reserves were generated for S7).
import json, glob, os
WSP_ROOT = __import__("os").environ.get("WSP_ROOT", "/opt/wsp-drive")  # install root (code/, data/, envs/)
S = f"{WSP_ROOT}/data/sims"
def rec(p, expert=False):
    try:
        j = json.load(open(p)); r = j["_checkpoint"]["records"][0] if "_checkpoint" in j else j
    except Exception:
        return None
    if not r.get("status"):
        return None
    inf = sorted(k for k, v in r.get("infractions", {}).items() if v and k != "min_speed_infractions")
    return {"status": r["status"], "inf": inf, "strict": r["status"] in ("Completed", "Perfect") and not inf}
out = {}
for c in ("S6", "S7"):
    for sp in ("practice", "heldout"):
        ids = [l.strip() for l in open(f"{S}/wspad_routes/_s67_v1/{c}/routes_{sp}.txt") if l.strip()]
        rows = {}
        for r in ids:
            b = rec(f"{S}/b2d/clean_sel67_{c}_{sp}/{r}/checkpoint_endpoint.json")
            e = None
            for t in (f"sel67_{c}_{sp}", f"sel67_{c}_p13"):
                e = e or rec(f"{S}/expert/{t}/{r}/result.json", True)
            state = "pending" if b is None else ("success" if b["strict"] else
                    ("failure" if e and e["strict"] else ("unsolvable" if e else "needs_expert")))
            rows[r] = {"base": b, "expert": e, "state": state}
        n_use = sum(v["state"] in ("success", "failure") for v in rows.values())
        n_f = sum(v["state"] == "failure" for v in rows.values())
        out[f"{c}_{sp}"] = {"routes": rows, "usable": n_use, "failures": n_f,
                            "fail_rate": round(n_f / n_use, 3) if n_use else None,
                            "pending": [r for r, v in rows.items() if v["state"] in ("pending", "needs_expert")],
                            "enters": n_f >= 8 and n_use and n_f / n_use >= 0.4}
        print(c, sp, "usable", n_use, "failures", n_f, "rate", out[f"{c}_{sp}"]["fail_rate"],
              "pending", out[f"{c}_{sp}"]["pending"], "enters", out[f"{c}_{sp}"]["enters"])
json.dump(out, open(f"{S}/step1_select_s67_final.json", "w"), indent=1)
