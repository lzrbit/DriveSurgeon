"""Results table (Markdown) from eval_heads outputs. Standard library only.

    python3 scripts/md/summarize.py --dirs DIR1 DIR2 ... [--base base] [--oracle oracle] [--out results.md]

Each DIR is an eval_heads --out-dir holding <head>__<cond>.json files (per-episode outcomes). A head name
that appears in a later DIR overrides the earlier one. Prefix a DIR with "tag=" to prefix its head names
("wsp1=DIR" turns head final into wsp1/final).

Per condition: success rate with a Wilson 95% interval. On the shift condition also:
  recovery = (SR_m - SR_base) / (SR_oracle - SR_base)
  paired comparison with the base on the same seeds: b = seeds the method wins, c = seeds it loses,
  exact two-sided McNemar p-value.
"""
import argparse
import glob
import json
import math
import os

CONDS = ["shift", "clean", "extrap", "s2", "s4"]


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def load(dirs, metric="success"):
    runs = {}  # head -> cond -> {seed: success}
    for spec in dirs:
        tag, d = (spec.split("=", 1) if "=" in spec else ("", spec))
        for f in sorted(glob.glob(os.path.join(d, "*__*.json"))):
            head, cond = os.path.basename(f)[:-5].split("__", 1)
            name = f"{tag}/{head}" if tag else head
            eps = json.load(open(f))["episodes"]
            runs.setdefault(name, {})[cond] = {e["seed"]: bool(e.get(metric, e["success"])) for e in eps}
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--base", default="base")
    ap.add_argument("--oracle", default="oracle")
    ap.add_argument("--out", default="")
    ap.add_argument("--metric", default="success", help="success (strict, new runs) or success_v1 (final-step rule)")
    a = ap.parse_args()
    runs = load(a.dirs, a.metric)
    conds = [c for c in CONDS if any(c in r for r in runs.values())]
    base = runs.get(a.base, {})
    orc = runs.get(a.oracle, {})

    def sr(r, c):
        v = list(r.get(c, {}).values())
        return (sum(v) / len(v)) if v else None

    hdr = ["head"] + [f"{c} (n)" for c in conds] + ["recovery (shift)", "vs base on shift: win/loss, p"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for name, r in runs.items():
        row = [name]
        for c in conds:
            v = list(r.get(c, {}).values())
            if not v:
                row.append("-")
                continue
            lo, hi = wilson(sum(v), len(v))
            row.append(f"{100 * sum(v) / len(v):.1f} [{100 * lo:.0f}, {100 * hi:.0f}] ({len(v)})")
        s_m, s_b, s_o = sr(r, "shift"), sr(base, "shift"), sr(orc, "shift")
        if None not in (s_m, s_b, s_o) and abs(s_o - s_b) > 1e-9:
            row.append(f"{(s_m - s_b) / (s_o - s_b):+.2f}")
        else:
            row.append("-")
        if name != a.base and "shift" in r and "shift" in base:
            common = sorted(set(r["shift"]) & set(base["shift"]))
            b = sum(1 for s in common if r["shift"][s] and not base["shift"][s])
            c = sum(1 for s in common if base["shift"][s] and not r["shift"][s])
            row.append(f"{b}/{c}, p={mcnemar_p(b, c):.3g}")
        else:
            row.append("-")
        lines.append("| " + " | ".join(row) + " |")
    text = "\n".join(lines)
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
