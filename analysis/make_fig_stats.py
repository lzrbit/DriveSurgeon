#!/usr/bin/env python3
"""Comparison statistics (Results), Nature style: (a) CARLA held-out cut-in success with exact 95% intervals over the
24 runs of both passes, (b) outcome of the 141 ordinary routes, (c) MetaDrive drifted vs clean success per session.
Numbers from Table II and docs/results_*_2026-11-14.md.
    python3 analysis/make_fig_stats.py   -> paper/overleaf/figures/fig_stats.pdf"""
import os, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import beta
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as st
import schem as SC

st.use()
OUT, PREV = "paper/overleaf/figures", "paper/figs_src"
OURS, WSP, BASE, CTRL = st.BLUE, st.ORANGE, st.ORIG, st.MID
LIGHT_GRID = "#E6E8EB"


def cp(k, n):                                                 # Clopper-Pearson 95% interval, in percent
    lo = beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return 100 * lo, 100 * hi


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=LIGHT_GRID, lw=0.5); ax.set_axisbelow(True)


W, H = st.TEXT_W, 1.62
fig = plt.figure(figsize=(W, H))
TINT = "#E8ECF5"
# rows shared by (a) and (b), top to bottom
rows = ["Original", "Random search", "Scenario only", "Cheaper editor", "DriveSurgeon"]
cols = [BASE, CTRL, WSP, OURS, OURS]
Y = np.arange(len(rows))[::-1]
yb, yt = 0.47, H - 0.25                                       # bottom / top of the row axes (in)
LAB, XA0, XA1, XB0, XB1 = 0.80, 0.86, 2.42, 3.32, 4.78      # label edge, (a) and (b) axes (in)
ax_a = fig.add_axes([XA0 / W, yb / H, (XA1 - XA0) / W, (yt - yb) / H])
ax_b = fig.add_axes([XB0 / W, yb / H, (XB1 - XB0) / W, (yt - yb) / H])
for ax in (ax_a, ax_b):
    ax.set_ylim(-0.55, len(rows) - 0.45); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.patch.set_alpha(0)
# tinted band behind the DriveSurgeon row, across labels, (a), its columns and (b)
rowh = (yt - yb) / len(rows)
fig.patches.append(plt.Rectangle((0.03 / W, yb / H), (XB1 + 0.02 - 0.03) / W, rowh / H, transform=fig.transFigure,
                                 fc=TINT, ec="none", zorder=-5))
for y, r, c in zip(Y, rows, cols):
    fig.text(LAB / W, (yb + (y + 0.5) * rowh) / H, r, ha="right", va="center", fontsize=6.2, color={CTRL: st.DARK, BASE: st.ORIG_D}.get(c, c),
             fontweight="bold" if r == "DriveSurgeon" else "normal")

# ---------------- a: held-out cut-in success, both passes pooled (pass 2 missing for random search)
ax = ax_a; ax.grid(axis="x", color=LIGHT_GRID, lw=0.5); ax.set_axisbelow(True)
k = [6, 2, 11, 13, 19]; n = [24, 12, 24, 24, 24]; p1 = [3, 2, 6, 7, 10]; pv = ["–", "–", "0.25", "0.125", "0.016"]
for y, kk, nn, c, q1, r in zip(Y, k, n, cols, p1, rows):
    m = 100 * kk / nn; lo, hi = cp(kk, nn)
    ax.plot([lo, hi], [y, y], color=c, lw=1.1, solid_capstyle="butt")
    ax.plot(m, y, "o", ms=5.0 if r == "DriveSurgeon" else 4.0, mfc="white" if r == "Cheaper editor" else c, mec=c, mew=1.0, zorder=3)
    ax.plot(100 * q1 / 12, y, "|", ms=6, color=c, mew=1.0, zorder=2)
ax.axvline(25, color=BASE, lw=0.5, ls=(0, (2, 2)), zorder=0)
ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel("Held-out cut-in success (%)", labelpad=1)
# table columns right of (a): successes / runs and McNemar p (pass 1)
cx1, cx2 = XA1 + 0.27, XA1 + 0.64
for y, kk, nn, c, q in zip(Y, k, n, cols, pv):
    yy = (yb + (y + 0.5) * rowh) / H
    bold = "bold" if q == "0.016" else "normal"
    fig.text(cx1 / W, yy, f"{kk}/{nn}", ha="center", va="center", fontsize=6.0, color=st.DARK, fontweight=bold)
    fig.text(cx2 / W, yy, q, ha="center", va="center", fontsize=6.0, color=st.DARK, fontweight=bold)
fig.text(cx1 / W, (yt + 0.05) / H, "succ./runs", ha="center", va="bottom", fontsize=5.8, color=st.MID)
fig.text(cx2 / W, (yt + 0.05) / H, "p", ha="center", va="bottom", fontsize=5.8, color=st.MID, style="italic")
from matplotlib.lines import Line2D
ax.legend([Line2D([], [], color=st.DARK, marker="o", ms=3.5, lw=1.0), Line2D([], [], color=st.DARK, marker="|", ms=5, lw=0)],
          ["both passes, 95% CI", "pass 1"], loc="lower left", bbox_to_anchor=(-0.03, 1.0), ncol=2, fontsize=5.6,
          handlelength=1.3, handletextpad=0.35, columnspacing=0.9, borderaxespad=0.1)
st.sublabel(fig, ((XA0 + cx2) / 2 - 0.1) / W, 0.13 / H, "(a) Held-out cut-in routes, CARLA")

# ---------------- b: ordinary routes (single pass), stacked; random search was not run on them
ax = ax_b; ax.grid(axis="x", color=LIGHT_GRID, lw=0.5); ax.set_axisbelow(True)
succ = np.array([141, 0, 100, 134, 132]); also = np.array([0, 0, 5, 4, 4]); notrep = np.array([0, 0, 0, 2, 5]); regr = np.array([0, 0, 36, 1, 0])
segs = [(succ, cols, "completed"), (also, ["#C5CBD8"] * 5, "original fails too"),
        (notrep, [st.CYAN] * 5, "not reproduced"), (regr, [st.RED] * 5, "regression")]
left = np.zeros(5)
for vals, cs, lab in segs:
    ax.barh(Y, vals / 141 * 100, left=left, color=cs, height=0.56, lw=0, label=lab if lab != "completed" else None)
    left = left + vals / 141 * 100
for y, sv, rg in zip(Y, succ, regr):
    if sv:
        ax.text(sv / 141 * 100 - 2, y, f"{sv / 141 * 100:.1f}", ha="right", va="center", fontsize=5.8,
                color=st.DARK if y == Y[0] else "white")
    if rg >= 10:
        ax.text(100 - 1.5, y, f"{rg}", ha="right", va="center", fontsize=5.6, color="white", fontweight="bold")
ax.text(2, Y[1], "not run on ordinary routes", ha="left", va="center", fontsize=5.6, color=st.MID, style="italic")
ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100]); ax.set_xlabel("Held-out ordinary routes (%)", labelpad=1)
ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3, fontsize=5.4, handlelength=0.7, handletextpad=0.25,
          columnspacing=0.5, borderaxespad=0.1)
st.sublabel(fig, ((XB0 + XB1) / 2) / W, 0.13 / H, "(b) Held-out ordinary routes, CARLA")

# ---------------- c: MetaDrive sessions
ax = fig.add_axes([5.42 / W, yb / H, (W - 0.05 - 5.42) / W, (yt + 0.12 - yb) / H]); grid(ax, "both")
ax.axvspan(98, 103, color="#E8ECF5", lw=0, zorder=0)
ax.text(100.5, 93, "clean\nkept", fontsize=5.0, color=st.BLUE, ha="center", va="top", linespacing=1.0)
E2 = ([82, 82, 68, 56, 69, 64, 61], [66.7, 67.0, 51.3, 47.7, 49.3, 56.3, 53.3])
E8 = ([69, 66, 77], [63.0, 55.3, 57.3])
E9 = ([100, 97, 98, 99, 100], [46.3, 43.7, 50.0, 33.0, 41.3])
FT = ([62, 84, 75], [54.3, 71.7, 65.3]); SCRIPT = ([77, 96, 100], [64.0, 49.3, 44.7]); RND = ([63], [11.3])
h1 = ax.scatter(*FT, marker="D", s=9, facecolor="white", edgecolor=CTRL, lw=0.7, zorder=2)
h2 = ax.scatter(*SCRIPT, marker="s", s=9, facecolor="white", edgecolor=CTRL, lw=0.7, zorder=2)
h3 = ax.scatter(*RND, marker="x", s=12, color=CTRL, lw=0.7, zorder=2)
g1 = ax.scatter(*E2, s=13, color=WSP, lw=0, zorder=3)
g2 = ax.scatter(*E8, s=13, marker="^", color=WSP, lw=0, zorder=3)
g3 = ax.scatter(*E9, s=15, color=OURS, lw=0, zorder=4)
g4 = ax.scatter(100, 21.0, s=30, marker="*", color=BASE, lw=0, zorder=4)
L1 = ax.legend([g3, g1, g2, g4], ["DriveSurgeon", "WSP, no retention", "WSP, clean practice", "original"],
               loc="upper left", fontsize=5.0, handletextpad=0.1, borderaxespad=0.1, labelspacing=0.15)
ax.add_artist(L1)
ax.legend([h1, h2, h3], ["fine-tuning, labels", "closed-form script", "random edits"], loc="lower center",
          bbox_to_anchor=(0.5, 0.0), fontsize=5.0, handletextpad=0.1, borderaxespad=0.1, labelspacing=0.15)
ax.set_xlim(50, 103); ax.set_ylim(0, 95); ax.set_xticks([50, 75, 100]); ax.set_yticks([0, 40, 80])
ax.set_xlabel("Clean success (%)"); ax.set_ylabel("Drifted success (%)")
st.sublabel(fig, ((5.42 + W) / 2 - 0.1) / W, 0.13 / H, "(c) MetaDrive sessions")
os.makedirs(OUT, exist_ok=True)
SC.save(fig, f"{OUT}/fig_stats.pdf", f"{PREV}/preview_stats.png", dpi=220)
print("stats done")
