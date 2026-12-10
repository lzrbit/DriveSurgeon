#!/usr/bin/env python3
"""Case-study figures from the recorded re-runs (light per-step dumps + extracted video frames).
    python3 analysis/make_fig4.py cutin      -> overleaf/figures/fig4_case_cutin.pdf   (held-out route, original vs edited)
    python3 analysis/make_fig4.py retention  -> overleaf/figures/fig5_case_retention.pdf (ordinary route, scenario-only vs full edit)
Run from the project root."""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as st, recdata as rd
import schem as SC
from rec_summary import BASE, EDIT, SPAWN, MODEL, scenario_car, collision, cutin_path

st.use()
OUT = "paper/overleaf/figures"; PREV = "paper/figs_src"
DT = 0.05


def load(run_dir, rid):
    run = rd.load_run(f"{run_dir}/light/{rid}"); s = rd.signals(run, BASE, EDIT)
    col = collision(f"{run_dir}/routes/{rid}")
    s["col_step"] = col["step"] if col else None
    if rid.startswith("S7"):
        car = scenario_car(run, SPAWN.get((os.path.basename(run_dir), rid)), col, MODEL.get(rid))
        i, lat, gap = cutin_path(run, car)
        s["cut_step"], s["lat"], s["gapc"] = i, lat, gap
    return s


def strip(fig, rect, files, labels):
    x0, y0, w, h = rect; n = len(files); fw = w / n
    for k, (f, lab) in enumerate(zip(files, labels)):
        ax = fig.add_axes([x0 + k * fw + 0.003, y0, fw - 0.006, h]); ax.imshow(Image.open(f)); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(0.04, 0.06, lab, transform=ax.transAxes, fontsize=5.6, color="white", va="bottom",
                bbox=dict(boxstyle="square,pad=0.18", fc=st.DARK, ec="none", alpha=0.75))


# cut-in car in each chase-camera frame (pixel box in the 520 x 390 frame, read off the frames by eye); None: not shown
CAR = {"base": [(203, 74, 240, 106), (189, 102, 258, 153), (182, 114, 266, 183), (179, 116, 263, 186)],
       "edit": [(203, 74, 240, 104), (204, 84, 256, 119), (218, 77, 264, 109), None]}
EGO = {"base": (232, 146, 292, 238), "edit": (232, 146, 292, 238)}
FCROP = (60, 40, 460, 290)                                       # frame crop: the road around the ego and the other car


def pill(fig, x, y, txt, fc, **kw):
    return fig.text(x, y, txt, fontsize=6.2, color="white", fontweight="bold", ha="left", va="center",
                    bbox=dict(boxstyle="round,pad=0.2,rounding_size=0.25", fc=fc, ec="none"), **kw)


def cutin():
    """Held-out route S7_h_11: chase-camera frames of both runs (left) and their signals overlaid, aligned at the
    cut-in (right)."""
    rid = "S7_h_11"; win = (-4.0, 6.0)
    runs = [("paper/data/rec/rec_base_F_ne1", "Original", "rear-ends the car", st.ORIG, st.RED, "base", 1.0),
            ("paper/data/rec/rec_r3_F_ne1", "DriveSurgeon", "stops before it enters the lane", st.BLUE, st.GREEN, "edit", 1.3)]
    W, H = st.TEXT_W, 1.73
    fig = plt.figure(figsize=(W, H))
    # ---------------------------------------------------------------- (a) frames: one row per run
    xa, wa = 0.03, 3.74; gx = 0.03; fw = (wa - 3 * gx) / 4
    fh = fw * (FCROP[3] - FCROP[1]) / (FCROP[2] - FCROP[0]); hdr = 0.15; bot = 0.2
    sig = []
    for r, (d, name, outcome, colr, ocol, tag, lw) in enumerate(runs):
        s = load(d, rid); sig.append(s); i0 = s["cut_step"]
        y0 = H - 0.03 - (r + 1) * (hdr + fh) - r * 0.05
        t_ = pill(fig, xa / W, (y0 + fh + hdr / 2) / H, name, st.ORIG_D if colr == st.ORIG else colr)
        fig.canvas.draw(); bb = t_.get_window_extent().transformed(fig.transFigure.inverted())
        fig.text(bb.x1 + 0.006, (y0 + fh + hdr / 2) / H, outcome, fontsize=6.4, color=ocol, ha="left", va="center")
        files = sorted(glob.glob(f"paper/figs_src/frames/fig4/{tag}/*.jpg"))
        for k, f in enumerate(files):
            ax = fig.add_axes([(xa + k * (fw + gx)) / W, y0 / H, fw / W, fh / H])
            ax.imshow(Image.open(f).crop(FCROP), interpolation="lanczos"); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            n = int(os.path.basename(f).split("_")[-1][:-4]) + 1
            ax.text(0.03, 0.06, f"{(n - i0) * DT:+.1f} s".replace("+0.0", "0.0").replace("-", "\u2212"), transform=ax.transAxes, fontsize=5.8,
                    color="white", va="bottom", bbox=dict(boxstyle="round,pad=0.15,rounding_size=0.2", fc=st.DARK, ec="none", alpha=0.8))
            bx = CAR[tag][k]
            if bx:
                x1, y1, x2, y2 = bx[0] - FCROP[0], bx[1] - FCROP[1], bx[2] - FCROP[0], bx[3] - FCROP[1]
                ax.add_patch(plt.Rectangle((x1 - 3, y1 - 3), x2 - x1 + 6, y2 - y1 + 6, fill=False, ec=st.ORANGE, lw=0.9))
            if k == 0:
                if bx:
                    ax.text((x1 + x2) / 2, y2 + 5, "other car", fontsize=5.4, color=st.ORANGE, ha="center", va="top",
                            fontweight="bold", bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
                e = EGO[tag]
                ax.text(e[2] - FCROP[0] + 4, (e[1] + e[3]) / 2 - FCROP[1], "ego", fontsize=5.4, color=st.ORIG_D if colr == st.ORIG else colr, ha="left",
                        va="center", fontweight="bold", bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
            tc_ = s["col_step"]
            if tag == "base" and tc_ is not None and abs((n - i0) * DT - (tc_ - 1 - i0) * DT) < 0.11:
                ax.text(0.97, 0.06, "collision", transform=ax.transAxes, fontsize=5.6, color="white", fontweight="bold",
                        ha="right", va="bottom", bbox=dict(boxstyle="round,pad=0.15,rounding_size=0.2", fc=st.RED, ec="none"))
    st.sublabel(fig, (xa + wa / 2) / W, 0.13 / H, "(a) Chase camera; time from the start of the cut-in")
    # ---------------------------------------------------------------- (b) signals, both runs overlaid
    xb = 4.78; wb = W - xb - 0.06; ytop = H - 0.15
    rows = [("gap", 0.28), ("unit", 0.26), ("speed", 0.28), ("brake", 0.15)]; g = 0.06
    tot = sum(h for _, h in rows) + g * (len(rows) - 1); y = ytop
    axs = {}
    for k, (nm, h) in enumerate(rows):
        y -= h; axs[nm] = fig.add_axes([xb / W, (y) / H, wb / W, h / H]); y -= g
    T = {}
    for (d, name, outcome, colr, ocol, tag, lw), s in zip(runs, sig):
        t = (np.arange(len(s["t"])) - s["cut_step"]) * DT; m = (t >= win[0]) & (t <= win[1]); T[tag] = (t, m)
        gp = np.clip(s["gapc"], 0, None)
        axs["gap"].plot(t[m], gp[m], color=colr, lw=lw)
        axs["speed"].plot(t[m], s["ego_speed"][m], color=colr, lw=lw)
    tb, mb = T["base"]; te, me = T["edit"]; sb, se = sig
    tc = (sb["col_step"] - 1 - sb["cut_step"]) * DT
    kc = int(np.argmin(np.abs(tb - tc)))
    axs["gap"].plot(tc, np.clip(sb["gapc"][kc], 0, None), "X", ms=4.2, color=st.RED, mec="white", mew=0.4, zorder=5)
    axs["gap"].text(tc - 0.25, 1.2, "collision", color=st.RED, fontsize=5.8, va="bottom", ha="right")
    axs["gap"].set_ylim(0, 16); axs["gap"].set_yticks([0, 8, 16])
    # unit 5
    au = axs["unit"]
    au.plot(te[me], se["act_edit"][me], color=st.BLUE, lw=1.3)
    au.plot(tb[mb], sb["act_base"][mb], color=st.ORIG, lw=1.1)
    au.plot(tb[mb], sb["act_edit"][mb], color=st.BLUE, lw=0.7, ls=(0, (2.2, 1.6)), alpha=0.8)
    au.set_ylim(-0.03, 0.97); au.set_yticks([0, 0.4, 0.8]); au.set_yticklabels(["0", ".4", ".8"])
    st.label(au, 2.3, 0.1, "original: never active", st.ORIG_D, fontsize=5.6,
             bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.85))
    st.label(au, 1.9, 0.72, "dashed: the edit on the\noriginal run's inputs", st.BLUE, fontsize=5.6, linespacing=1.0)
    # speed
    axs["speed"].set_ylim(0, 15); axs["speed"].set_yticks([0, 7, 14])
    # brake raster: P(stop) > 0.9
    ab = axs["brake"]
    for r, ((d, name, outcome, colr, ocol, tag, lw), s) in enumerate(zip(runs, sig)):
        t, m = T[tag]; on = (s["p_stop"] > 0.9) & m; yy = 1 - r
        ab.fill_between(t, yy - 0.34, yy + 0.34, where=on, color=colr, lw=0, step="mid")
        ab.plot(win, [yy, yy], color="#E6E8EB", lw=0.5, zorder=0)
    ab.set_ylim(-0.6, 1.6); ab.set_yticks([]); ab.tick_params(axis="y", length=0)
    ab.spines["left"].set_visible(False)
    ab.set_xlabel("Time from the start of the cut-in (s)", labelpad=1)
    for nm, a in axs.items():
        a.set_xlim(*win)
        a.axvline(tc, color=st.RED, lw=0.6, alpha=0.6, zorder=0)
        a.grid(axis="y", color="#E6E8EB", lw=0.4) if nm != "brake" else None; a.set_axisbelow(True)
        if nm != "brake":
            a.tick_params(axis="x", labelbottom=False)
    for nm, txt in [("gap", "Gap to the\nother car (m)"), ("unit", "Unit 5"), ("speed", "Speed (m/s)"), ("brake", "Brake:\nP(stop) > 0.9")]:
        bb = axs[nm].get_position()
        fig.text(bb.x0 - 0.2 / W, (bb.y0 + bb.y1) / 2, txt, fontsize=6.2, ha="right", va="center", linespacing=1.0, color=st.DARK)
    from matplotlib.lines import Line2D
    axs["gap"].legend([Line2D([], [], color=st.ORIG, lw=1.1), Line2D([], [], color=st.BLUE, lw=1.3)], ["Original", "DriveSurgeon"],
                      loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=5.8, handlelength=1.4, columnspacing=1.0,
                      borderaxespad=0.1, handletextpad=0.4)
    st.sublabel(fig, (xb + wb / 2 - 0.25) / W, 0.13 / H, "(b) Both runs, aligned at the cut-in")
    os.makedirs(OUT, exist_ok=True)
    SC.save(fig, f"{OUT}/fig4_case_cutin.pdf", f"{PREV}/preview_fig4.png", dpi=300)
    print("fig4 done")


def retention():
    """Ordinary route K_083: frames of the three policies at t = 15 s, speed over time, and when each one brakes."""
    rid = "K_083"; tsnap = 15.0
    runs = [("rec_base_K_ne1", "Original", st.ORIG, 1.1),
            ("rec_r1_K", "Scenario only", st.ORANGE, 1.0),
            ("rec_r3_K", "DriveSurgeon", st.BLUE, 1.2)]
    W = st.COL_W; fw = (W - 0.04) / 3; crop = (140, 350, 580, 640)
    fh = fw * (crop[3] - crop[1]) / (crop[2] - crop[0])
    hs, hb, gap, bot = 0.56, 0.31, 0.12, 0.29                 # speed axes, brake raster, gap, bottom margin (in)
    Hh = 0.03 + fh + 0.16 + hs + gap + hb + bot
    fig = plt.figure(figsize=(W, Hh))
    sig = []
    for k, (d, lab, colr, _) in enumerate(runs):
        s = load(f"paper/data/rec/{d}", rid); sig.append(s); idx = int(np.argmin(np.abs(s["t"] - tsnap)))
        im = Image.open(f"paper/figs_src/frames/v5/{d}/K_083_demo_cine_00300.jpg").crop(crop)
        ax = fig.add_axes([k * (fw + 0.02) / W, (Hh - 0.03 - fh) / Hh, fw / W, fh / Hh]); ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(colr); sp.set_linewidth(1.2)
        tcol = st.ORIG_D if colr == st.ORIG else colr
        ax.text(0.03, 0.96, lab, transform=ax.transAxes, fontsize=5.8, color="white", fontweight="bold", va="top",
                bbox=dict(boxstyle="round,pad=0.15,rounding_size=0.2", fc=tcol, ec="none"))
        v = float(s["ego_speed"][idx])
        ax.text(0.97, 0.05, f"{v:.1f} m/s", transform=ax.transAxes, fontsize=5.8, color=tcol, fontweight="bold", ha="right",
                bbox=dict(boxstyle="round,pad=0.15,rounding_size=0.2", fc="white", ec="none", alpha=0.9))
    L = 0.205
    a1 = fig.add_axes([L, bot / Hh, 0.975 - L, hb / Hh])
    a0 = fig.add_axes([L, (bot + hb + gap) / Hh, 0.975 - L, hs / Hh], sharex=a1)
    T = 30.0
    for (d, lab, colr, lw), s in zip(runs, sig):
        t = s["t"]; m = t <= T
        a0.plot(t[m], s["ego_speed"][m], color=colr, lw=lw)
    # brake raster: one row per policy, filled where P(stop) > 0.9 (the policy's brake rule)
    for r, ((d, lab, colr, lw), s) in enumerate(zip(runs, sig)):
        t = s["t"]; m = t <= T; on = (s["p_stop"] > 0.9) & m; y = 2 - r
        a1.fill_between(t, y - 0.32, y + 0.32, where=on, color=colr, lw=0, step="mid")
        a1.plot([0, T], [y, y], color="#E6E8EB", lw=0.5, zorder=0)
    a1.set_yticks([2, 1, 0]); a1.set_yticklabels([r[1] for r in runs], fontsize=5.8); a1.set_ylim(-0.6, 2.6)
    for tl, (_, _, colr, _) in zip(a1.get_yticklabels(), runs):
        tl.set_color(st.ORIG_D if colr == st.ORIG else colr)
    a1.tick_params(axis="y", length=0); a1.spines["left"].set_visible(False)
    a1.text(1.0, 1.0, "brake on: P(stop) > 0.9", transform=a1.transAxes, fontsize=5.6, ha="right", va="bottom", color=st.DARK)
    for a in (a0, a1):
        a.axvline(tsnap, color=st.DARK, lw=0.5, ls=(0, (2, 2)))
    a0.set_ylabel("Speed (m/s)"); a0.set_ylim(-0.5, 11.2); a0.set_yticks([0, 4, 8]); plt.setp(a0.get_xticklabels(), visible=False)
    a0.annotate("stays stopped until the\nroute is aborted at 60 s", xy=(T, 0.1), xytext=(T - 0.3, 2.4), ha="right", va="center",
                fontsize=5.6, color=st.ORANGE, linespacing=1.0,
                arrowprops=dict(arrowstyle="-|>", color=st.ORANGE, lw=0.6, mutation_scale=5, shrinkA=0, shrinkB=1))
    a0.plot([7.0, 7.0, 11.6, 11.6], [9.3, 9.7, 9.7, 9.3], color=st.DARK, lw=0.5)
    a0.text(8.4, 9.95, "all three stop behind a car", fontsize=5.6, color=st.DARK, ha="center", va="bottom")
    for (d, lab, colr, lw), s in zip(runs, sig):
        if s["t"][-1] < T:
            a0.plot(s["t"][-1], s["ego_speed"][-1], "o", ms=3.0, mfc="white", mec=colr, mew=0.9, zorder=5)
    a0.text(17.0, 5.4, "route completed", fontsize=5.6, color=st.DARK, ha="left", va="center")
    a1.set_xlabel("Time (s)"); a1.set_xlim(0, T); a1.set_xticks([0, 10, 20, 30])
    fig.align_ylabels([a0])
    SC.save(fig, f"{OUT}/fig5_case_retention.pdf", f"{PREV}/preview_fig5.png", dpi=220, pdf_dpi=500)
    print("fig5 done")


if __name__ == "__main__":
    {"cutin": cutin, "retention": retention}[sys.argv[1]]()
