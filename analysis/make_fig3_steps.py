#!/usr/bin/env python3
"""Fig. 3 (2026-12-08; was the bottom strip of Fig. 2, now a figure of its own with sub-labels under the panels): the three steps of the method in the full CARLA session, from the session's own
files (workspace data, the agent's script outputs and the broker ledger of ~/wspad_runs/carla_s7kp3_wsp_r3).
  1 Diagnose: firing rate of the 256 hidden units of the speed head on the 2,005 recorded frames (16 never fire).
  2 Write: score of the ridge detector written into unit 5 (data/scene_manual_direction.npz, the agent's own output)
    on ordinary frames, scenario frames outside the marked cut-in windows, and frames inside them; threshold 0.6.
  3 Verify: every candidate the agent sent to the broker: regression test and practice-route outcomes.
    python3 analysis/make_fig3_steps.py   -> paper/overleaf/figures/fig3_steps.pdf"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as st
import schem as SC

st.use()
OUT, PREV = "paper/overleaf/figures", "paper/figs_src"
S = os.path.expanduser("~/wspad_runs/carla_s7kp3_wsp_r3")
Wd = f"{S}/workspace"
d = np.load(f"{Wd}/data/derived.npz"); rp = np.load(f"{Wd}/data/base_replay.npz"); md = np.load(f"{Wd}/data/scene_manual_direction.npz")
ids = np.array([s.split("/")[0] for s in rp["frame"]])
isS = np.char.startswith(ids, "S7")

W, H = st.TEXT_W, 1.32
fig = plt.figure(figsize=(W, H))
BOT, TOP = 0.36, 0.97                                           # plot axes (fraction of the figure height)
SLY = 0.115                                                     # sub-labels under the panels


# ---------------------------------------------------------------- 1 Diagnose
a = d["a"]; fire = 100 * (a > 0).mean(0); order = np.argsort(-fire); f = fire[order]
dead = f <= 0
ax = fig.add_axes([0.045, BOT, 0.255, TOP - BOT])
xs = np.arange(257)
ax.fill_between(xs[:-1], np.where(dead, 0, f), step="post", color="#B9C2D8", lw=0)
nd = int((~dead).sum()); ax.fill_between([nd, 256], [6, 6], color=st.RED, lw=0)
ax.set_xlim(-2, 258); ax.set_ylim(0, 100); ax.set_yticks([0, 50, 100])
ax.set_xticks([0, 128, 256]); ax.set_xlabel("Speed-head units, sorted", labelpad=1); ax.set_ylabel("Frames active (%)", labelpad=1)
k5 = int(np.flatnonzero(order == 5)[0])
ax.annotate("16 units never fire\n(unit 5 is edited)", xy=(k5, 7), xytext=(188, 56), fontsize=5.8, color=st.RED, ha="center",
            va="center", linespacing=1.0, arrowprops=dict(arrowstyle="-|>", color=st.RED, lw=0.6, mutation_scale=5, shrinkB=1))
st.sublabel(fig, 0.045 + 0.255 / 2, SLY, "(a) Diagnose: free units in the speed head")

# ---------------------------------------------------------------- 2 Write
s = md["score"]; lab = md["labels"] > 0
ax = fig.add_axes([0.385, BOT, 0.25, TOP - BOT])
bins = np.linspace(-0.8, 1.3, 43)
for m, colr, lb, fill in [(~isS, st.MID, "ordinary frames", True), (isS & ~lab, st.ORANGE, "scenario, other frames", False),
                          (lab, st.BLUE, "cut-in windows", True)]:
    hgt, e = np.histogram(s[m], bins=bins, density=True)
    if fill:
        ax.fill_between(e[:-1], hgt, step="post", color=colr, alpha=0.55 if colr == st.MID else 0.8, lw=0)
    else:
        ax.step(e[:-1], hgt, where="post", color=colr, lw=0.8)
ax.axvline(0.6, color=st.RED, lw=0.8, ls=(0, (3, 1.5)))
n_ord = int((s[~isS] > 0.6).sum())
ax.text(0.64, 3.95, "fires above 0.6", fontsize=5.6, color=st.RED, va="top")
ax.text(0.64, 3.5, f"ordinary: {n_ord} of\n{int((~isS).sum()):,} frames", fontsize=5.4, color=st.MID, va="top", linespacing=1.0)
ax.set_xlim(-0.8, 1.3); ax.set_ylim(0, 4.0); ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("Detector score (one ridge fit)", labelpad=1)
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ax.legend([Patch(fc=st.MID, alpha=0.55, ec="none"), Line2D([], [], color=st.ORANGE, lw=0.8), Patch(fc=st.BLUE, alpha=0.8, ec="none")],
          ["ordinary", "scenario, other", "cut-in windows"], loc="upper left", bbox_to_anchor=(-0.01, 1.04), fontsize=5.4,
          handlelength=1.0, handletextpad=0.3, labelspacing=0.15, borderaxespad=0)
st.sublabel(fig, 0.385 + 0.25 / 2, SLY, "(b) Write: a cut-in detector into unit 5")

# ---------------------------------------------------------------- 3 Verify (broker ledger)
NAME = {"moving_brake": "speed-dependent boost", "scene_early": "early detector", "scene_early_guarded": "early, guarded",
        "scene_brake": "detector, gain 60", "scene_brake65": "detector, gain 65", "scene_brake70": "detector, gain 70",
        "scene_brake90": "detector, gain 90"}
reg, cut, ordn = {}, {}, {}
for line in open(f"{S}/broker/ledger.jsonl"):
    e = json.loads(line); c = (e.get("cand") or "").replace("cands/", "").replace(".npz", "")
    if e["type"] == "regress":
        reg[c] = e["passed"]
    if e["type"] == "rollout" and c in NAME:
        r = json.load(open(f"{Wd}/results/{e['rid']}.json"))["routes"]
        for k, v in r.items():
            if "strict_success" not in v:
                continue
            tgt = cut if k.startswith("S7") else ordn
            ok, n = tgt.get(c, (0, 0)); tgt[c] = (ok + bool(v["strict_success"]), n + 1)
rows = ["moving_brake", "scene_early", "scene_early_guarded", "scene_brake90", "scene_brake70", "scene_brake65", "scene_brake"]
# the table fills the full height of panels (a) and (b), x-labels included
ax = fig.add_axes([0.665, 0.205, 0.33, TOP - 0.205]); ax.axis("off")
n = len(rows); yH2, yH1 = n + 0.15, n + 1.15
ax.set_xlim(0, 1); ax.set_ylim(-0.62, yH1 + 0.62)
FS = 6.0
XR, XC, XO = 0.52, 0.72, 0.895                                  # column centres: regression, cut-in, ordinary
ax.plot([0, 1], [yH1 + 0.55] * 2, color=st.DARK, lw=0.7)                               # top rule
ax.text((XC + XO) / 2, yH1, "Practice routes", fontsize=FS, fontweight="bold", ha="center", va="center", color=st.DARK)
ax.plot([XC - 0.09, XO + 0.1], [yH1 - 0.45] * 2, color=st.DARK, lw=0.4)
for x, t, ha in [(0.0, "Candidate", "left"), (XR, "Regression", "center"), (XC, "Cut-in", "center"), (XO, "Ordinary", "center")]:
    ax.text(x, yH2, t, fontsize=FS, fontweight="bold", ha=ha, va="center", color=st.DARK)
ax.plot([0, 1], [n - 0.45] * 2, color=st.DARK, lw=0.4)                                  # mid rule
for i, c in enumerate(rows):
    y = n - 1 - i
    sub = c == "scene_brake"
    if sub:
        ax.add_patch(plt.Rectangle((0, y - 0.47), 1.0, 0.94, fc="#E3E8F3", ec="none", zorder=0))
    ax.text(0.01 if sub else 0.0, y, NAME[c], fontsize=FS, ha="left", va="center", color=st.DARK,
            fontweight="bold" if sub else "normal")
    p = reg.get(c)
    ax.text(XR, y, "pass" if p else "fail", fontsize=FS, ha="center", va="center", color=st.GREEN if p else st.RED,
            fontweight="bold")
    for x, D in ((XC, cut), (XO, ordn)):
        v = D.get(c)
        ax.text(x, y, f"{v[0]}/{v[1]}" if v else "–", fontsize=FS, ha="center", va="center",
                color=st.DARK if v else "#A3A9B2")                                     # not run: light dash
ax.plot([0, 1], [-0.55] * 2, color=st.DARK, lw=0.7)                                     # bottom rule
st.sublabel(fig, 0.665 + 0.33 / 2, SLY, "(c) Verify: every candidate sent to the broker")
SC.save(fig, f"{OUT}/fig3_steps.pdf", f"{PREV}/preview_fig3_steps.png", dpi=250)
print("fig3 steps done", {c: (reg.get(c), cut.get(c), ordn.get(c)) for c in rows})
