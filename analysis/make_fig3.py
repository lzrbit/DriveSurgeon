#!/usr/bin/env python3
"""Experimental-setup figure (Fig. 4, single column).
(a) The cut-in-and-brake scenario in three phases, drawn as vector graphics (2026-12-08; replaces the Astra bitmap with
    numbered circles): the other car drives at 4-6 m/s in the next lane, changes into the ego lane 10-14 m ahead and
    brakes to a stop (Section IV).
(b) Drawn from real data (2026-12-03): the six CARLA towns with every practice and held-out route
    (paper/data/maps/fig3_maps.npz, written by scripts/paper_maps.py).
    python3 analysis/make_fig3.py   -> paper/overleaf/figures/fig_setup.pdf"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as st, recdata as rd
import schem as S
from rec_summary import SPAWN, MODEL, scenario_car, collision, cutin_path, car_track

st.use()
OUT, PREV = "paper/overleaf/figures", "paper/figs_src"
M = dict(np.load("paper/data/maps/fig3_maps.npz"))
ROAD = "#DADEE5"
W = st.COL_W
HB = 1.8                                            # height (in) of panel b incl. legend and label
HA = 0.92                                           # height (in) of panel a incl. its label
H = HB + HA
fig = plt.figure(figsize=(W, H))


def box(xy, yaw, L=4.7, Wd=1.9):
    c, s = np.cos(yaw), np.sin(yaw)
    pts = np.array([[L / 2, Wd / 2], [L / 2, -Wd / 2], [-L / 2, -Wd / 2], [-L / 2, Wd / 2]])
    return pts @ np.array([[c, s], [-s, c]]) + xy


# ------------------------------------------------------------------ (b) towns and route sets
order = [("Town01", "practice"), ("Town03", "practice"), ("Town04", "practice"),
         ("Town05", "unseen"), ("Town10HD", "unseen"), ("Town02", "unseen")]
STY = {"ord_heldout": ("#F0A193", 0.6, 1), "ord_practice": (st.BLUE, 0.9, 2), "cut_practice": (st.BLUE, 1.6, 3),
       "cut_heldout": (st.RED, 1.6, 4)}
cw = (W - 0.06) / 3; ch = 0.54; y_top = HB - 0.11
for k, (town, kind) in enumerate(order):
    r, c = divmod(k, 3)
    x0 = 0.03 + c * cw; y0 = y_top - (r + 1) * ch - r * 0.14
    a = fig.add_axes([(x0 + 0.03) / W, y0 / H, (cw - 0.06) / W, ch / H]); a.set_aspect("equal"); a.axis("off")
    rd_ = M[f"roads_{town}"]
    a.plot(rd_[:, 0], -rd_[:, 1], color=ROAD, lw=0.45, zorder=0)
    n = {}
    for key, p in M.items():
        if "__" not in key:
            continue
        s, _, t = key.split("__")
        if t != town:
            continue
        colr, lw, z = STY[s]; n[s] = n.get(s, 0) + 1
        a.plot(p[:, 0], -p[:, 1], color=colr, lw=lw, solid_capstyle="round", zorder=z, alpha=0.9)
    lo = np.nanmin(rd_, 0); hi = np.nanmax(rd_, 0); pad = 0.04 * (hi - lo).max()
    a.set_xlim(lo[0] - pad, hi[0] + pad); a.set_ylim(-hi[1] - pad, -lo[1] + pad)
    a.set_anchor("C")
    tag = town.replace("Town", "Town ")
    fig.text((x0 + cw / 2) / W, (y0 + ch + 0.01) / H, tag, ha="center", va="bottom", fontsize=6.2,
             color=st.BLUE if kind == "practice" else st.RED, fontweight="bold")
hand = [Line2D([], [], color=st.BLUE, lw=1.6), Line2D([], [], color=st.BLUE, lw=0.9), Line2D([], [], color=st.RED, lw=1.6),
        Line2D([], [], color="#F0A193", lw=0.7)]
fig.legend(hand, ["practice cut-in (14)", "practice ordinary (20)", "held-out cut-in (12)", "held-out ordinary (141)"],
           loc="lower center", bbox_to_anchor=(0.5, 0.175 / H), ncol=2, fontsize=5.8, handlelength=1.6, columnspacing=1.2,
           handletextpad=0.4, labelspacing=0.25, borderaxespad=0)
st.sublabel(fig, 0.5, 0.135 / H, "(b) Towns and route sets")

# ------------------------------------------------------------------ (a) the cut-in-and-brake scenario, three phases
ax = fig.add_axes([0, HB / H, 1, HA / H]); ax.set_xlim(0, W); ax.set_ylim(0, HA); ax.axis("off")
gap = 0.13; tw = (W - 0.06 - 2 * gap) / 3; ym = 0.60; lane = 0.20
EGO, OTH, MIDT = st.BLUE, st.ORANGE, "#6B7280"
CL, CW = 0.27, 0.125
caps = ["next lane, 4\u20136 m/s", "cuts in 10\u201314 m ahead", "brakes hard to a stop"]
for k in range(3):
    x0 = 0.03 + k * (tw + gap)
    ylo, yhi = S.road(ax, x0, x0 + tw, ym, lane=lane, n=2, z=1)
    S.text(ax, x0 + tw / 2, ym - lane - 0.17, caps[k], size=6.0, color=st.DARK)
    if k < 2:
        S.arrow(ax, (x0 + tw + 0.025, ym), (x0 + tw + gap - 0.025, ym), color="#9AA3B2", lw=0.8, head=4.5)
    if k == 0:
        S.car(ax, x0 + 0.40, ylo, L=CL, Wd=CW, color=EGO)
        S.car(ax, x0 + 0.70, yhi, L=CL, Wd=CW, color=OTH)
        S.text(ax, x0 + 0.20, ylo, "ego", size=5.6, color=EGO, weight="bold", ha="right")
        S.text(ax, x0 + 0.86, yhi, "other", size=5.6, color=OTH, weight="bold", ha="left")
    elif k == 1:
        ex = x0 + 0.24
        S.car(ax, ex, ylo, L=CL, Wd=CW, color=EGO)
        t = np.linspace(0, 1, 60)[:, None]
        P = np.array([[x0 + 0.42, yhi], [x0 + 0.66, yhi], [x0 + 0.74, ylo], [x0 + 1.00, ylo]])
        B = (1 - t) ** 3 * P[0] + 3 * (1 - t) ** 2 * t * P[1] + 3 * (1 - t) * t ** 2 * P[2] + t ** 3 * P[3]
        ax.plot(B[:-3, 0], B[:-3, 1], color=OTH, lw=0.8, ls=(0, (2.5, 1.5)), zorder=4)
        S.arrow(ax, tuple(B[-6]), tuple(B[-1]), color=OTH, lw=0.8, head=4.5, z=4)
        cx_, cy_ = B[30]; d = B[31] - B[29]
        S.car(ax, cx_, cy_, L=CL, Wd=CW, color=OTH, yaw=float(np.arctan2(d[1], d[0])) * 0.8, z=6)
        # gap at the moment of the cut-in: ego front to the other car's rear, just under the road
        xa_, xb_ = ex + CL / 2, cx_ - CL / 2 * 0.95
        yd = ym - lane - 0.055
        for xx in (xa_, xb_):
            ax.plot([xx, xx], [yd - 0.025, yd + 0.025], color=st.DARK, lw=0.5, zorder=4)
        ax.plot([xa_, xb_], [yd, yd], color=st.DARK, lw=0.5, zorder=4)
        S.text(ax, xb_ + 0.04, yd, "10\u201314 m", size=5.4, ha="left", color=st.DARK)
    else:
        S.car(ax, x0 + 0.34, ylo, L=CL, Wd=CW, color=EGO)
        S.car(ax, x0 + 0.74, ylo, L=CL, Wd=CW, color=OTH, brake=True)
        for dy in (-0.035, 0.0, 0.035):                                   # the ego still closing in
            ax.plot([x0 + 0.09, x0 + 0.17], [ylo + dy] * 2, color="#9AA3B2", lw=0.6, solid_capstyle="round", zorder=4)
st.sublabel(fig, 0.5, (HB + 0.13) / H, "(a) Cut-in-and-brake scenario")
S.save(fig, f"{OUT}/fig_setup.pdf", f"{PREV}/preview_fig_setup.png", dpi=300)
print("fig3 done", W, H)
