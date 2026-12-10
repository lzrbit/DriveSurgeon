#!/usr/bin/env python3
"""Fig. 1 (teaser, full width; 2026-12-08 vector redraw, replaces the Astra bitmap and the two result panels).
(a) The repair at a glance, on held-out route S7_h_11 (Town05): the original policy rear-ends the car cutting in,
    DriveSurgeon rewrites 265 of the 69 M weights (one hidden
    unit of the target-speed head) without gradients or expert labels, and the edited policy stops (same route, same
    moment; chase-camera frames of Fig. 6).
(b) Fix and keep in both simulators: held-out success on the failure (CARLA cut-in routes, pass 1; MetaDrive under
    localization drift) and on ordinary driving (141 CARLA ordinary routes; MetaDrive clean), for the original policy,
    WSP without retention and DriveSurgeon (Tables II and III; MetaDrive: mean over sessions).
Sub-figure labels sit under each panel.
    python3 analysis/make_fig1.py   -> paper/overleaf/figures/fig1_teaser.pdf"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as st
st.use()
import schem as S
from matplotlib.patches import Polygon, Circle, FancyArrowPatch

OUT, PREV = "paper/overleaf/figures", "paper/figs_src"
W, H = st.TEXT_W, 1.64
CAP = 0.20                                                     # band for the sub-figure labels
fig, ax = S.canvas(W, H)
NAVY, ORIG, MIDT = st.BLUE, st.ORIG, "#6B7280"

# ------------------------------------------------------------------ (a) frames and the agent
FCROP = (60, 40, 460, 290)
fw = 1.36; fh = fw * (FCROP[3] - FCROP[1]) / (FCROP[2] - FCROP[0])
fy0 = 0.41
L0, R0 = 0.04, 4.56 - 1.36
bx0, bx1 = L0 + fw + 0.28, R0 - 0.28


def px(x0, u, v):
    """Pixel (u, v) of the 520 x 390 frame -> inches, for a frame drawn at x0."""
    return x0 + (u - FCROP[0]) / (FCROP[2] - FCROP[0]) * fw, fy0 + (1 - (v - FCROP[1]) / (FCROP[3] - FCROP[1])) * fh


S.thumb(ax, "paper/figs_src/frames/fig4/base/S7_h_11_demo_cine_00141.jpg", L0, fy0, fw, h=fh, crop=FCROP, ec="#C3CAD5", lw=0.5)
S.thumb(ax, "paper/figs_src/frames/fig4/edit/S7_h_11_demo_cine_00143.jpg", R0, fy0, fw, h=fh, crop=FCROP, ec="#C3CAD5", lw=0.5)
# contact point (rear of the cut-in car meets the ego's bonnet) and, after the edit, the gap the ego keeps
cx_, cy_ = px(L0, 250, 168)
ax.add_patch(Circle((cx_, cy_), 0.085, fill=False, ec=st.RED, lw=1.1, zorder=5))
g0, g1 = px(R0, 247, 112), px(R0, 247, 144)
ax.add_patch(FancyArrowPatch(g0, g1, arrowstyle="<|-|>", mutation_scale=4.5, color=st.GREEN, lw=0.9, zorder=5,
                             shrinkA=0, shrinkB=0))
# titles above the frames, outcome pills on the right
ty = fy0 + fh + 0.1
S.text(ax, L0, ty, "Original policy", size=6.8, ha="left", weight="bold")
S.pill(ax, L0 + fw - 0.03, ty, "collision", st.RED, size=5.8, ha="right", pad=0.16)
S.text(ax, R0, ty, "Edited policy", size=6.8, ha="left", weight="bold", color=NAVY)
S.pill(ax, R0 + fw - 0.03, ty, "stops in time", st.GREEN, size=5.8, ha="right", pad=0.16)
S.text(ax, L0 + fw / 2, fy0 - 0.09, "rear-ends the car cutting in", size=5.7, color=MIDT)
S.text(ax, R0 + fw / 2, fy0 - 0.09, "the same moment, after the edit", size=5.7, color=MIDT)

# the agent
by0, by1 = fy0, ty + 0.08
S.box(ax, bx0, by0, bx1 - bx0, by1 - by0, fc=S.NAVY_T, ec="#C6CEDF", lw=0.6, r=0.06, z=1)
lx_ = S.logo(ax, bx0 + 0.07, by1 - 0.14, 0.20)                 # the method's logo and short name head the agent box
S.grad_text(ax, lx_ + 0.05, by1 - 0.14, "DriveSurgeon", 7.2)
# network glyph: decoder output -> hidden units -> speed classes; one unit rewritten and wired to the brake class
lx = [bx0 + 0.18, bx0 + 0.55, bx0 + 0.90]
gy = 0.98                                                       # below the logo header
ins = gy + np.array([0.16, 0.08, 0.0, -0.08, -0.16])
hid = gy + np.array([0.16, 0.08, 0.0, -0.08, -0.16]); U = 2
outs = gy + np.array([0.12, 0.04, -0.04, -0.12])
for j, yh in enumerate(hid):
    for yi in ins:
        ax.plot([lx[0], lx[1]], [yi, yh], color=NAVY if j == U else "#C9D0DB", lw=0.6 if j == U else 0.35, zorder=2 + (j == U))
    for k, yo in enumerate(outs):
        if j == U and k == 0:
            ax.plot([lx[1], lx[2]], [yh, yo], color=NAVY, lw=1.5, zorder=3, solid_capstyle="round")
        elif j != U:
            ax.plot([lx[1], lx[2]], [yh, yo], color="#C9D0DB", lw=0.35, zorder=2)
for yi in ins:
    ax.add_patch(Circle((lx[0], yi), 0.022, fc="#AEB6C3", ec="none", zorder=4))
for j, yh in enumerate(hid):
    ax.add_patch(Circle((lx[1], yh), 0.03 if j == U else 0.022, fc=NAVY if j == U else "#AEB6C3", ec="none", zorder=4))
for k, yo in enumerate(outs):
    ax.add_patch(Circle((lx[2], yo), 0.022, fc=st.RED if k == 0 else "#AEB6C3", ec="none", zorder=4))
S.text(ax, lx[2] + 0.05, outs[0], "brake", size=5.4, ha="left", color=st.RED)
S.icon(ax, "pencil-line", lx[1] + 0.03, hid[U] + 0.135, 0.12, color=NAVY)
S.text(ax, (bx0 + bx1) / 2, by0 + 0.21, "edits 265 of 69 M weights", size=6.0, weight="bold", color=NAVY)
S.text(ax, (bx0 + bx1) / 2, by0 + 0.09, "no gradients, no expert labels", size=5.6, color=MIDT, style="italic")
S.text(ax, (bx0 + bx1) / 2, fy0 - 0.09, "closed-loop practice, retention checks", size=5.7, color=MIDT)
ya = fy0 + fh / 2
S.arrow(ax, (L0 + fw + 0.04, ya), (bx0 - 0.03, ya), lw=1.0, head=6)
S.arrow(ax, (bx1 + 0.03, ya), (R0 - 0.04, ya), lw=1.0, head=6)
st.sublabel(fig, (L0 + (R0 + fw - L0) / 2) / W, (CAP - 0.04) / H, "(a) Repair by weight space editing")

# ------------------------------------------------------------------ (b) fix and keep, both simulators (radar)
cx, cy, r = 5.88, 0.89, 0.50
AX = [("CARLA cut-in", "fix", 90), ("CARLA ordinary", "keep", 0), ("MetaDrive clean", "keep", -90),
      ("MetaDrive drift", "fix", 180)]
SER = [("Original policy", [25.0, 100.0, 100.0, 21.0], ORIG, 0.9, (0, (3, 1.6)), 0.0),
       ("WSP without retention", [50.0, 70.9, 68.9, 56.0], st.ORANGE, 1.0, "-", 0.10),
       ("DriveSurgeon (ours)", [83.3, 93.6, 98.8, 42.9], NAVY, 1.6, "-", 0.20)]
ang = np.deg2rad([a[2] for a in AX])


def pt(v, k):
    return cx + r * v / 100 * np.cos(ang[k]), cy + r * v / 100 * np.sin(ang[k])


for g in (25, 50, 75, 100):
    ax.add_patch(Polygon([pt(g, k) for k in range(4)], closed=True, fill=False, ec="#CBD1D9" if g == 100 else "#E3E6EA",
                         lw=0.6 if g == 100 else 0.45, zorder=1))
for k in range(4):
    ax.plot([cx, pt(100, k)[0]], [cy, pt(100, k)[1]], color="#D5DAE1", lw=0.45, zorder=1)
S.text(ax, cx + r * 0.5, cy - 0.03, "50", size=4.8, color="#9AA3B2", va="top")
for name, v, col, lw, ls, fa in SER:
    P = [pt(vv, k) for k, vv in enumerate(v)]
    if fa:
        ax.add_patch(Polygon(P, closed=True, fc=col, ec="none", alpha=fa, zorder=2))
    ax.add_patch(Polygon(P, closed=True, fill=False, ec=col, lw=lw, ls=ls, joinstyle="round", zorder=3 + lw))
    for p in P:
        ax.add_patch(Circle(p, 0.026 if col == NAVY else 0.018, fc=col, ec="white", lw=0.3, zorder=5 + lw))
# values of DriveSurgeon at its vertices
vo = SER[2][1]
for k, (dx, dy, ha) in enumerate([(0.05, 0.0, "left"), (0.0, 0.075, "center"), (0.05, 0.02, "left"), (-0.03, -0.065, "right")]):
    x, y = pt(vo[k], k)
    S.text(ax, x + dx, y + dy, f"{vo[k]:.1f}", size=5.6, color=NAVY, weight="bold", ha=ha, z=9,
           bbox=dict(boxstyle="square,pad=0.03", fc="white", ec="none", alpha=0.85))
# axis names: simulator and metric, then what the axis asks for
for k, (nm, what, a) in enumerate(AX):
    x, y = pt(100, k)
    if a == 90:
        S.text(ax, x + 0.06, y + 0.05, f"{nm} ({what})", size=5.9, ha="left", va="bottom")
    elif a == -90:
        S.text(ax, x, y - 0.075, f"{nm} ({what})", size=5.9, va="top")
    elif a == 0:
        S.text(ax, x + 0.07, y, f"{nm.split()[0]}\n{nm.split()[1]} ({what})", size=5.9, ha="left", linespacing=1.15)
    else:
        S.text(ax, x - 0.07, y, f"{nm.split()[0]}\n{nm.split()[1]} ({what})", size=5.9, ha="right", linespacing=1.15)
# legend, top right
lgx, lgy = 4.70, 1.55
for i, (name, v, col, lw, ls, fa) in enumerate(SER[::-1]):
    yy = lgy - i * 0.125
    ax.plot([lgx, lgx + 0.17], [yy, yy], color=col, lw=lw, ls=ls, solid_capstyle="butt", zorder=4)
    ax.add_patch(Circle((lgx + 0.085, yy), 0.024 if col == NAVY else 0.017, fc=col, ec="white", lw=0.3, zorder=5))
    S.text(ax, lgx + 0.22, yy, name, size=5.7, ha="left", weight="bold" if col == NAVY else "normal",
           color=NAVY if col == NAVY else st.DARK)
st.sublabel(fig, 5.90 / W, (CAP - 0.04) / H, "(b) Fix the failure, keep ordinary driving")

S.save(fig, f"{OUT}/fig1_teaser.pdf", f"{PREV}/preview_fig1.png", dpi=300)
print("fig1 done", W, H)
