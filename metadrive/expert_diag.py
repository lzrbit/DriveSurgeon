"""Diagnose expert drivers: which termination flag ends their episodes, and where.

    bash scripts/gpu_jail.sh 4 python scripts/md/expert_diag.py --expert idm --traffic 0 --seeds 45000:45048 \
        --mode strict --workers 8 --out diag.jsonl
expert: idm | idm_nolc (IDM without lane changes) | ppo (MetaDrive's shipped PPO lidar expert, deterministic)
mode  : strict  = MetaDrive default (touching any solid line ends the episode)
        lenient = only leaving the road surface ends it; line/sidewalk contacts are logged, not terminal
"""
import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np


def worker(args):
    seeds, kind, traffic, mode = args
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    from metadrive.policy.idm_policy import IDMPolicy

    from wspad.md_env import episode_outcome, make_env

    env = make_env(min(seeds), max(seeds) - min(seeds) + 1, traffic_density=traffic, term=mode)
    if kind == "ppo":
        from metadrive.examples import expert as ppo_expert
    rows = []
    for s in seeds:
        env.reset(seed=s)
        pol = None
        if kind.startswith("idm"):
            pol = IDMPolicy(env.agent, s)
            if kind == "idm_nolc":
                pol.enable_lane_change = False
        anyf = {"white": 0, "yellow": 0, "sidewalk": 0, "offlane": 0, "broken": 0}
        first = {}
        steps = 0
        while True:
            if pol is not None:
                a = np.clip(np.asarray(pol.act(), dtype=np.float32), -1, 1)
            else:
                a = np.clip(np.asarray(ppo_expert(env.agent, deterministic=True), dtype=np.float32), -1, 1)
            obs, r, term, trunc, info = env.step(a)
            steps += 1
            v = env.agent
            for k, flag in (("white", v.on_white_continuous_line), ("yellow", v.on_yellow_continuous_line),
                            ("sidewalk", v.crash_sidewalk), ("offlane", not v.on_lane), ("broken", v.on_broken_line)):
                if flag:
                    anyf[k] += 1
                    first.setdefault(k, str(v.lane_index))
            if term or trunc:
                break
        res = episode_outcome(s, info, steps, env.config["horizon"]).__dict__
        res.update(expert=kind, traffic=traffic, mode=mode, flags=anyf, first_flag_lane=first,
                   end_lane=str(env.agent.lane_index),
                   crash_vehicle=bool(info.get("crash_vehicle")), crash_object=bool(info.get("crash_object")),
                   crash_building=bool(info.get("crash_building")), crash_sidewalk=bool(info.get("crash_sidewalk")))
        rows.append(res)
    env.close()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert", default="idm")
    ap.add_argument("--traffic", type=float, default=0.0)
    ap.add_argument("--mode", default="route", choices=["route", "strict", "lenient"])
    ap.add_argument("--seeds", default="45000:45048")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s0, s1 = map(int, a.seeds.split(":"))
    seeds = list(range(s0, s1))
    chunks = [seeds[i::a.workers] for i in range(a.workers)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = pool.map(worker, [(c, a.expert, a.traffic, a.mode) for c in chunks if c])
    rows = sorted([r for rs in res for r in rs], key=lambda r: r["seed"])
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n = len(rows)
    reasons = {}
    for r in rows:
        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    touched = {k: sum(1 for r in rows if r["flags"][k] > 0) for k in rows[0]["flags"]}
    print(json.dumps({"expert": a.expert, "traffic": a.traffic, "mode": a.mode, "n": n,
                      "success": round(sum(r["success"] for r in rows) / n, 3),
                      "arrive": round(sum(r["arrive_dest"] for r in rows) / n, 3), "reasons": reasons,
                      "episodes_touching": touched, "minutes": round((time.time() - t0) / 60, 1)}))


if __name__ == "__main__":
    main()
