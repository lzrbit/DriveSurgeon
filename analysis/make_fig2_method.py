#!/usr/bin/env python3
"""Fig. 2 (method overview), drawn as vector graphics (2026-12-08; replaces the Astra bitmap of fig2_method_v7).
Left: the frozen policy with its editable tensors and, enlarged, the target-speed head with the rewritten unit 5.
Centre: the LLM agent's diagnose / write / verify loop. Right: the broker (rollouts, regression test, ledger).
Bottom: submission, retention gate, held-out evaluation. Notation follows Section III.
    python3 analysis/make_fig2_method.py   -> paper/overleaf/figures/fig2_method.pdf"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as st
st.use()
import schem as S

OUT, PREV = "paper/overleaf/figures", "paper/figs_src"
W, H = st.TEXT_W, 2.42
fig, ax = S.canvas(W, H)
NAVY, GRAY, MIDT = st.BLUE, "#9AA3B2", "#4B5563"
EDIT_EC = st.BLUE
# higher-contrast palette: each panel a tint of its hue with a full-hue border
POL_FC, POL_EC = "#EDF0F4", "#7D8796"          # driving policy (grey)
AG_FC, AG_EC = "#DCE4F2", NAVY                 # LLM agent (navy)
BR_FC, BR_EC = "#DCF1EC", st.GREEN             # broker and gate, outside the sandbox (teal)
TEAL_D = "#00745E"                             # teal for text and icons
FROZ_FC, FROZ_EC, SNOW = "#D2D8E1", "#6F7A8A", "#56606F"
NET_LINE, NET_NODE = "#B1B9C6", "#939DAE"
CARD_EC, LINE_EC = "#7487B6", "#7D8796"

# ------------------------------------------------------------------ panels
yA0, yA1 = 0.50, 2.38
A = (0.04, 2.60); B = (2.92, 4.72); C = (5.04, 7.12)
for (x0, x1), fc, ec in ((A, POL_FC, POL_EC), (B, AG_FC, AG_EC), (C, BR_FC, BR_EC)):
    S.box(ax, x0, yA0, x1 - x0, yA1 - yA0, fc=fc, ec=ec, lw=0.9, r=0.06, z=0)


def header(x, y, s, ic=None, color=st.DARK):
    if ic:
        S.icon(ax, ic, x + 0.09, y, 0.17, color=color)
        x += 0.22
    S.text(ax, x, y, s, size=7, ha="left", weight="bold", color=color)


header(A[0] + 0.08, 2.24, r"Driving policy $\pi_\theta$ (frozen except $\theta_{\mathrm{e}}$)", None)
header(B[0] + 0.07, 2.24, "LLM agent in a sandbox", "bot", NAVY)
header(C[0] + 0.07, 2.24, "Broker, outside the sandbox", "server", TEAL_D)

# ------------------------------------------------------------------ A: pipeline
yc, bh = 1.88, 0.30
S.icon(ax, "camera", 0.24, yc + 0.03, 0.21, color=st.DARK)
S.text(ax, 0.24, yc - 0.15, "cameras", size=5.6, color=MIDT)
blocks = [(0.46, 0.92, "Backbone", False), (1.04, 1.60, "Decoder", False)]
for x0, x1, name, ed in blocks:
    S.box(ax, x0, yc - bh / 2, x1 - x0, bh, fc=FROZ_FC, ec=FROZ_EC, lw=0.7, r=0.04, z=2)
    S.text(ax, (x0 + (1.49 if name == "Decoder" else x1)) / 2 + 0.02, yc, name, size=6.2)
    S.snowflake(ax, x0 + 0.055, yc + bh / 2 - 0.05, r=0.028, color=SNOW)
# last decoder block editable in the wide scope: dashed navy strip at the right end of the decoder
S.box(ax, 1.49, yc - bh / 2 + 0.03, 0.08, bh - 0.06, fc="white", ec=EDIT_EC, lw=0.8, r=0.015, ls=(0, (2, 1.2)), z=3)
for xa, xb in ((0.36, 0.46), (0.92, 1.04)):
    S.arrow(ax, (xa, yc), (xb, yc), lw=0.7, head=4.5)
# heads
hx0, hx1 = 1.78, 2.50
for yy, name in ((yc + 0.20, "Route head"), (yc - 0.20, "Speed head")):
    S.box(ax, hx0, yy - 0.12, hx1 - hx0, 0.24, fc="white", ec=EDIT_EC, lw=0.9, r=0.04, ls=(0, (2.5, 1.5)), z=2)
    S.text(ax, (hx0 + hx1) / 2, yy, name, size=6.2)
    S.arrow(ax, (1.60, yc), (hx0, yy), lw=0.7, head=4.5)
# the rewritten unit, small, inside the speed head box
ax.add_patch(S.Circle((hx1 - 0.07, yc - 0.20), 0.028, fc=NAVY, ec="none", zorder=4))

# ------------------------------------------------------------------ A: enlarged speed head
zx0, zx1, zy0, zy1 = 0.14, 2.52, 0.74, 1.50
S.box(ax, zx0, zy0, zx1 - zx0, zy1 - zy0, fc="white", ec=LINE_EC, lw=0.7, r=0.04, z=1)
for (xs, ys), (xd, yd) in (((hx0, yc - 0.32), (zx0 + 0.9, zy1)), ((hx1, yc - 0.32), (zx1, zy1))):
    ax.plot([xs, xd], [ys, yd], color=LINE_EC, lw=0.6, ls=(0, (2, 1.5)), zorder=1)
qx, hxc, ox = 0.50, 1.30, 2.02
ymid = 1.10                                                     # network raised: labels below stay clear
qy = ymid + np.array([0.21, 0.14, 0.07, 0.0, -0.07, -0.14, -0.21])
hy = ymid + np.array([0.22, 0.13, 0.04, -0.05, -0.14, -0.23])           # unit 5 is the third
oy = ymid + np.linspace(0.22, -0.22, 8)
U = 2
for j, y in enumerate(hy):
    for yq in qy:
        ax.plot([qx + 0.03, hxc - 0.04], [yq, y], color=NAVY if j == U else NET_LINE, lw=0.55 if j == U else 0.35,
                alpha=0.85 if j == U else 1, zorder=2 if j != U else 3)
    for k, yo in enumerate(oy):
        if j == U:
            if k == 0:
                ax.plot([hxc + 0.04, ox - 0.03], [y, yo], color=NAVY, lw=1.4, zorder=3)
        else:
            ax.plot([hxc + 0.04, ox - 0.03], [y, yo], color=NET_LINE, lw=0.35, zorder=2)
for yq in qy:
    ax.add_patch(S.Rectangle((qx - 0.03, yq - 0.03), 0.06, 0.06, fc=NET_NODE, ec="none", zorder=4))
for j, y in enumerate(hy):
    ax.add_patch(S.Circle((hxc, y), 0.038, fc=NAVY if j == U else NET_NODE, ec="none", zorder=4))
for k, yo in enumerate(oy):
    ax.add_patch(S.Circle((ox, yo), 0.026, fc=st.RED if k == 0 else NET_NODE, ec="none", zorder=4))
S.text(ax, ox + 0.06, oy[0], "stop", size=5.6, ha="left", color=st.RED)
S.text(ax, qx, zy0 + 0.06, r"decoder output $q$", size=5.6, color=st.DARK)
S.text(ax, hxc, zy0 + 0.06, "256 hidden units", size=5.6, color=st.DARK)
S.text(ax, ox + 0.08, zy0 + 0.06, "8 speed classes", size=5.6, color=st.DARK)
S.text(ax, (qx + hxc) / 2, zy1 - 0.09, r"$W_1, b_1$", size=6, color=MIDT)
S.text(ax, (hxc + ox) / 2, zy1 - 0.09, r"$W_2$", size=6, color=MIDT)
S.text(ax, hxc + 0.03, hy[U] - 0.085, "unit 5", size=5.8, color=NAVY, ha="left", weight="bold",
       bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.95))
S.text(ax, (hxc + ox) / 2 + 0.03, (hy[U] + oy[0]) / 2 + 0.07, r"$g$", size=6.4, color=NAVY)
S.pill(ax, zx1 - 0.07, zy1 - 0.085, r"$\Delta$: 265 of 69 M weights", NAVY, size=5.6, ha="right", pad=0.15)

# ------------------------------------------------------------------ B: agent loop
cx0, cx1 = B[0] + 0.08, B[1] - 0.30
S.text(ax, B[0] + 0.07, 2.10, "no gradients, no expert labels", size=5.6, color=MIDT, ha="left", style="italic")
cards = [("scan-eye", "Diagnose", r"read $\theta_{\mathrm{e}}$, recordings $\mathcal{R}$", r"and results $y_{1:k}$"),
         ("file-code-2", "Write", r"closed form, Eq. (2):", r"$\Delta=f(\theta_{\mathrm{e}},\mathcal{R},y_{1:k})$"),
         ("shield-check", "Verify", r"request $q_k$: regress,", "replay or rollout")]
ch, gap, ytop = 0.40, 0.08, 2.00
cy = []
for i, (ic, title, sub, sub2) in enumerate(cards):
    y1 = ytop - i * (ch + gap); y0 = y1 - ch; cy.append((y0, y1))
    S.box(ax, cx0, y0, cx1 - cx0, ch, fc="white", ec=CARD_EC, lw=0.7, r=0.05, z=2)
    S.icon(ax, ic, cx0 + 0.15, (y0 + y1) / 2, 0.2, color=NAVY)
    S.text(ax, cx0 + 0.31, y1 - 0.095, title, size=6.6, ha="left", weight="bold", color=NAVY)
    S.text(ax, cx0 + 0.31, y1 - 0.225, sub, size=5.5, ha="left")
    S.text(ax, cx0 + 0.31, y1 - 0.335, sub2, size=5.5, ha="left")
for i in range(2):
    S.arrow(ax, ((cx0 + cx1) / 2 - 0.25, cy[i][0]), ((cx0 + cx1) / 2 - 0.25, cy[i + 1][1]), lw=0.7, head=4.5, color=NAVY)
# loop back: Verify -> Diagnose, on the right of the cards
S.arrow(ax, (cx1 + 0.01, (cy[2][0] + cy[2][1]) / 2), (cx1 + 0.01, (cy[0][0] + cy[0][1]) / 2), rad=0.45, lw=0.8, head=5,
        color=NAVY)
S.text(ax, cx1 + 0.115, (cy[1][0] + cy[1][1]) / 2, r"$k\leq B$", size=5.6, color=NAVY, rotation=90)

# ------------------------------------------------------------------ C: broker
tx = C[0] + 0.10
fr = "paper/figs_src/frames/fig4/base/S7_h_11_demo_cine_00131.jpg"
th_w = 0.98
th_h = S.thumb(ax, fr, tx, 1.40, th_w, crop=(60, 40, 460, 290), ec=LINE_EC, lw=0.6)
lx = tx + th_w + 0.08
S.text(ax, lx, 1.40 + th_h - 0.07, "Closed-loop rollouts", size=6.4, ha="left", weight="bold")
S.text(ax, lx, 1.40 + th_h - 0.22, r"practice routes $\mathcal{P}_{\mathrm{F}}$ (14),", size=5.6, ha="left")
S.text(ax, lx, 1.40 + th_h - 0.34, r"$\mathcal{P}_{\mathrm{O}}$ (20) in CARLA, on a", size=5.6, ha="left")
S.text(ax, lx, 1.40 + th_h - 0.46, "separate GPU server", size=5.6, ha="left")
rows = [("eye-off", "Regression test", r"hidden frames $\mathcal{X}$, Eq. (3)", 1.08),
        ("link", "Hash-chained ledger", r"$\ell_k=\mathrm{SHA256}(e_k,\ell_{k-1})$", 0.72)]
for ic, title, sub, y in rows:
    S.icon(ax, ic, tx + 0.12, y, 0.19, color=TEAL_D)
    S.text(ax, tx + 0.30, y + 0.07, title, size=6.4, ha="left", weight="bold")
    S.text(ax, tx + 0.30, y - 0.08, sub, size=5.6, ha="left")
S.pill(ax, C[1] - 0.08, 2.24, r"budget $B$", TEAL_D, size=5.6, ha="right", pad=0.15)

# ------------------------------------------------------------------ arrows between panels
ya = (cy[0][0] + cy[0][1]) / 2
S.arrow(ax, (hx1 + 0.03, yc), (cx0, yc), lw=0.8, head=5, color=st.DARK)
S.text(ax, (A[1] + B[0]) / 2, yc + 0.08, "read", size=5.8, color=st.DARK)
yw = (cy[1][0] + cy[1][1]) / 2
S.arrow(ax, (cx0, yw + 0.04), (hx1 + 0.03, yc - 0.24), lw=1.1, head=6, color=NAVY)
S.text(ax, (A[1] + B[0]) / 2 - 0.01, yw - 0.06, r"write $\Delta$", size=6, color=NAVY, weight="bold")
yq, yy = (cy[2][0] + cy[2][1]) / 2, ya
S.arrow(ax, (B[1] - 0.02, yq), (C[0] + 0.02, yq), lw=0.8, head=5)
S.text(ax, (B[1] + C[0]) / 2, yq + 0.09, r"$q_k$", size=6.2)
S.arrow(ax, (C[0] + 0.02, yy), (B[1] - 0.02, yy), lw=0.8, head=5)
S.text(ax, (B[1] + C[0]) / 2, yy + 0.09, r"$y_k$", size=6.2)

# ------------------------------------------------------------------ bottom: submit, gate, held-out evaluation
yb = 0.22
sx = (cx0 + cx1) / 2 - 0.25
S.arrow(ax, (sx, cy[2][0]), (sx, yb + 0.15), lw=0.9, head=5)
S.text(ax, sx + 0.06, (yA0 + yb + 0.15) / 2, "submit once", size=5.8, ha="left")       # below the panel border
gx0, gx1 = 3.18, 4.62
S.box(ax, gx0, yb - 0.15, gx1 - gx0, 0.30, fc=BR_FC, ec=st.GREEN, lw=1.0, r=0.05, z=2)
S.icon(ax, "shield-check", gx0 + 0.15, yb, 0.18, color=TEAL_D)
S.text(ax, gx0 + 0.30, yb, "Submission gate, Eq. (4)", size=6.4, ha="left", weight="bold", color=st.DARK)
ex0, ex1 = 5.10, 7.12
S.arrow(ax, (gx1, yb), (ex0, yb), lw=0.9, head=5)
S.text(ax, (gx1 + ex0) / 2, yb + 0.09, r"$\theta^\star$", size=6.4)
S.box(ax, ex0, yb - 0.15, ex1 - ex0, 0.30, fc="white", ec=LINE_EC, lw=0.8, r=0.05, z=2)
S.icon(ax, "route", ex0 + 0.15, yb, 0.18, color=st.DARK)
S.text(ax, ex0 + 0.30, yb, r"Held-out routes $\mathcal{H}_{\mathrm{F}}, \mathcal{H}_{\mathrm{O}}$ in unseen towns", size=6.2, ha="left")
# legend for panel A
lx0, ly = 0.12, yb
S.box(ax, lx0, ly - 0.06, 0.16, 0.12, fc=FROZ_FC, ec=FROZ_EC, lw=0.7, r=0.02)
S.text(ax, lx0 + 0.21, ly, r"frozen $\theta_{\mathrm{f}}$", size=5.8, ha="left")
S.box(ax, lx0 + 0.78, ly - 0.06, 0.16, 0.12, fc="white", ec=EDIT_EC, lw=0.8, r=0.02, ls=(0, (2, 1.2)))
S.text(ax, lx0 + 0.99, ly, r"editable $\theta_{\mathrm{e}}$", size=5.8, ha="left")
ax.add_patch(S.Circle((lx0 + 1.72, ly), 0.04, fc=NAVY, ec="none"))
S.text(ax, lx0 + 1.80, ly, "edited", size=5.8, ha="left")

S.save(fig, f"{OUT}/fig2_method.pdf", f"{PREV}/preview_fig2_method.png")
print("fig2 method done")
