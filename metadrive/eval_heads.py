"""Evaluate a set of heads on the same paired pools (wraps rollout.py; run inside gpu_jail.sh).

    python scripts/md/eval_heads.py --encoder ENC.pt --pool test --heads name1=path1.npz name2=path2.npz \
        --out-dir $DATA_ROOT/outputs/eval/<tag>
Pools: val = seeds 20000-20199, test = 30000-30299 (sealed), calib = 40000-40199. Conditions: shift = the whole
pool at sigma 2/4 by seed parity; clean (sigma 0), extrap (sigma 7), s2 and s4 on the first AUX_N = 100 seeds.
Episodes carry the strict `success` and the earlier final-step rule `success_v1` (see rollout.py).
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

POOLS = {"val": (20000, 20200), "test": (30000, 30300), "calib": (40000, 40200)}
AUX_N = 100  # seeds used for the clean-retention and extrapolation conditions (first AUX_N of the pool)


def run(head, enc, seeds, sigma, out, workers, tries=3):
    """One rollout.py call; a crashed or hung call (e.g. a dead pool worker) is killed and retried. The child stays in
    our process group, so an outer `timeout` still reaches every process."""
    cmd = [sys.executable, "scripts/md/rollout.py", "--head", head, "--encoder", enc, "--seeds", seeds,
           "--sigma", sigma, "--workers", str(workers), "--out", out]
    err = ""
    for i in range(tries):
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            _, e = p.communicate(timeout=2700)
            if p.returncode == 0:
                return json.loads(Path(out).read_text())["summary"]
            err = e[-2000:]
        except subprocess.TimeoutExpired:
            subprocess.run(["pkill", "-KILL", "-P", str(p.pid)])  # the pool workers
            p.kill()
            p.communicate()
            err = "rollout timed out after 45 min"
        print(json.dumps({"retry": i + 1, "head": head, "error": err[-300:]}), flush=True)
        time.sleep(60)
    raise RuntimeError(err)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--pool", choices=list(POOLS), required=True)
    ap.add_argument("--heads", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--conditions", default="shift,clean,extrap")
    a = ap.parse_args()
    lo, hi = POOLS[a.pool]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    conds = {"shift": (f"{lo}:{hi}", "2,4"), "clean": (f"{lo}:{lo + AUX_N}", "0"),
             "extrap": (f"{lo}:{lo + AUX_N}", "7"), "s2": (f"{lo}:{lo + AUX_N}", "2"),
             "s4": (f"{lo}:{lo + AUX_N}", "4")}
    table = {}
    for spec in a.heads:
        name, path = spec.split("=", 1)
        table[name] = {}
        for c in a.conditions.split(","):
            seeds, sig = conds[c]
            s = run(path, a.encoder, seeds, sig, str(out / f"{name}__{c}.json"), a.workers)
            table[name][c] = s
            print(json.dumps({"head": name, "cond": c, **s}), flush=True)
            (out / "table.partial.json").write_text(json.dumps(table, indent=1))
    (out / "table.json").write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
