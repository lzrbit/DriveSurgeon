#!/opt/miniconda3/bin/python3
"""Matched-budget random-search control for the CARLA WSP runs (PI 2026-11-16: "随机搜索对照", one run).

No LLM. A (1+4) evolution strategy on the same eight head tensors the agent may edit, through the same broker and
the same budget (rollout routes, requests, per-request cap, regression limits on declare/submit):
  - 6 rounds; in each round 4 candidates = elite + sigma * std(tensor) * N(0, 1) on every tensor, sigma drawn
    log-uniformly from [0.005, 0.05] (2026-11-16 19:40: at 0.055 the gate flip rate was 4.8%, over the 2% limit) (round 1: elite = base head);
  - each candidate must pass the regression test first (free, capped at 40 per run); on failure sigma is halved once,
    then the candidate is dropped;
  - the 20 practice routes are shuffled into 4 groups of 5 each round; candidate i runs group i (one request each);
  - score = strict successes minus the base head's strict successes on the same routes, tie-break mean DS minus
    the base mean DS; a candidate replaces the elite if its score beats the elite's own score from its round
    (the base head's score is 0);
  - the elite is declared after every round and submitted at the end.
Run from the workspace of a run created with WSPAD_DRY=1 WSPAD_CONDITION=random_search harness/new_run_carla.sh.
  random_search_carla.py <workspace> [seed]
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

WS = Path(sys.argv[1]).resolve()
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 20261116
ROUNDS, LAMBDA, PER = 6, 4, 5
rng = np.random.default_rng(SEED)
LOG = WS.parent / "random_search.log"


def log(msg):
    with open(LOG, "a") as f:
        f.write(msg + "\n")
    print(msg, flush=True)


def trial(*args):
    r = subprocess.run([str(WS / "bin" / "trial"), *args], cwd=WS, capture_output=True, text=True)
    out = r.stdout.strip()
    try:
        res = json.loads(out[out.index("{"):out.rindex("}") + 1])
    except ValueError:
        return {"ok": False, "raw": out[-2000:], "err": r.stderr[-2000:]}
    full = WS / "results" / f"{res.get('id')}.json"  # rollout: per-route outcomes are in this file
    if args[0] == "rollout" and full.exists():
        res = json.loads(full.read_text())
    return res


base = dict(np.load(WS / "head_base.npz"))
std = {k: float(v.std()) or 1e-3 for k, v in base.items()}
base_out = json.load(open(WS / "data" / "base_outcomes.json"))
routes = sorted(base_out)
(WS / "cands").mkdir(exist_ok=True)


def save(name, head):
    p = WS / "cands" / f"{name}.npz"
    np.savez(p, **{k: v.astype(np.float32) for k, v in head.items()})
    return p


def score(res, rs):
    rows = res.get("routes", {})
    ss = sum(bool(rows.get(r, {}).get("strict_success")) for r in rs)
    bs = sum(bool(base_out[r]["strict_success"]) for r in rs)
    ds = [rows[r]["DS"] for r in rs if rows.get(r, {}).get("state") == "done"]
    bds = [base_out[r]["DS"] for r in rs if rows.get(r, {}).get("state") == "done"]
    return (ss - bs, (float(np.mean(ds)) - float(np.mean(bds))) if ds else -1e9)


elite, elite_name, elite_score = base, "base", (0, 0.0)
log(f"start seed {SEED}; budget {trial('budget')}")
log(f"declare base: {trial('declare', '--cand', str(save('base', base)))}")
for rnd in range(1, ROUNDS + 1):
    order = list(rng.permutation(routes))
    groups = [order[i * PER:(i + 1) * PER] for i in range(LAMBDA)]
    best_this = None
    for i in range(LAMBDA):
        sigma = float(np.exp(rng.uniform(np.log(0.005), np.log(0.05))))
        noise = {k: rng.standard_normal(v.shape) for k, v in elite.items()}
        name = None
        for attempt in range(2):
            cand = {k: elite[k] + sigma * std[k] * noise[k] for k in elite}
            nm = f"r{rnd}_c{i}_s{sigma:.3f}"
            p = save(nm, cand)
            rg = trial("regress", "--cand", str(p))
            log(f"round {rnd} cand {i} sigma {sigma:.3f} regress passed={rg.get('passed')} "
                f"route_p99={rg.get('route_p99_m')} gate={rg.get('gate_flip_rate')} ok={rg.get('ok')}")
            if rg.get("passed"):
                name = nm
                break
            if not rg.get("ok", True) and "allowance" in json.dumps(rg):
                break
            sigma /= 2
        if name is None:
            log(f"round {rnd} cand {i} dropped")
            continue
        res = trial("rollout", "--cand", str(WS / "cands" / f"{name}.npz"), "--routes", ",".join(groups[i]))
        sc = score(res, groups[i])
        log(f"round {rnd} cand {i} {name} routes {groups[i]} score {sc} summary {res.get('summary')} "
            f"left {res.get('episodes_left')}")
        if res.get("ok") and (best_this is None or sc > best_this[0]):
            best_this = (sc, name, cand)
        if res.get("episodes_left", 1) <= 0:
            break
    if best_this and best_this[0] > elite_score:
        elite_score, elite_name, elite = best_this
        log(f"round {rnd}: new elite {elite_name} score {elite_score}")
        log(f"declare: {trial('declare', '--cand', str(WS / 'cands' / f'{elite_name}.npz'))}")
    b = trial("budget")
    log(f"round {rnd} done; elite {elite_name} {elite_score}; budget {b}")
    if b.get("episodes_left", 0) < PER or b.get("requests_left", 0) < 1:
        break
final = save("final", elite)
log(f"submit {elite_name}: {trial('submit', '--cand', str(final))}")
(WS / "REPORT.md").write_text(f"# Random-search control\n\nSeed {SEED}. Final = {elite_name}, practice score "
                              f"{elite_score} (strict successes minus base on its routes, mean DS minus base).\n"
                              f"Log: ../random_search.log\n")
