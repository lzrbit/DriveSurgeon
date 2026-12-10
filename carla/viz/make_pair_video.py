#!/usr/bin/env python
"""DriveSurgeon (2026-11-26): side-by-side comparison video of two recorded runs of the same route (record_trial.sh
output: LEAD demo video + light per-step dump), with a synchronized signal strip.
    python make_pair_video.py --route S7_h_11 --left rec_base_F_ne1 "Original policy" --right rec_r3_F_ne1 "Edited policy" \
        --out <file.mp4> [--edit-npz <submitted head>] [--fonts <dir with Arial.ttf, Arial Bold.ttf>]
Layout 1280x720: title bar, two third-person views (640x480 each), strip with P(stop) and unit-5 activation per side.
Both runs are aligned at the route start (planning step 1 = video frame 0); the shorter one holds its last frame."""
import argparse, glob, json, os, subprocess
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

WSP_ROOT = os.environ.get("WSP_ROOT", "/opt/wsp-drive")  # install root (code/, data/, envs/)
R = f"{WSP_ROOT}/data/outputs/recordings"; B = f"{WSP_ROOT}/data/sims/b2d"
FF = os.environ.get("FFMPEG", f"{WSP_ROOT}/envs/lead/bin/ffmpeg")
BLUE, ORANGE, GREEN, RED, DARK, MID, LIGHT = "#3B6FB6", "#E07B39", "#3F9B6C", "#C4453A", "#222222", "#8A8F98", "#F1F3F5"
P0, UNIT, THR = "planning_decoder.target_speed_decoder.", 5, 0.6


def load_light(trial, rid):
    fs = sorted(glob.glob(f"{R}/{trial}/light/{rid}/chunk_*.npz"))
    parts = [dict(np.load(f)) for f in fs]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    o = np.argsort(d["t_wall"], kind="stable"); d = {k: v[o] for k, v in d.items()}
    st = np.flatnonzero(d["n"] == 1)
    return {k: v[st[-1]:] for k, v in d.items()} if len(st) else d


def outcome(trial, rid):
    f = f"{R}/{trial}/outcomes.json"
    v = json.load(open(f))["routes"].get(rid, {})
    inf = v.get("infractions") or {}
    if v.get("strict_success"):
        return "completed, no collision", GREEN
    if "collisions_vehicle" in inf:
        return "collision", RED
    return (v.get("status") or "failed").replace("Failed - ", ""), RED


def signals(d, edit):
    lg = d["speed_logits"].astype(np.float64); lg -= lg.max(1, keepdims=True); p = np.exp(lg); p /= p.sum(1, keepdims=True)
    q = d["speed_query"].astype(np.float64)
    w, b = edit[P0 + "0.weight"][UNIT].astype(np.float64), float(edit[P0 + "0.bias"][UNIT])
    return p[:, 0], np.maximum(q @ w + b, 0.0)


def find_trial_dir(trial, rid):
    return f"{B}/clean_trial_{trial}/{rid}/{rid}_demo.mp4"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", required=True)
    ap.add_argument("--left", nargs=2, required=True); ap.add_argument("--right", nargs=2, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--edit-npz", default=f"{WSP_ROOT}/data/outputs/final_eval/cands/s7_wsp_r3_final.npz")
    ap.add_argument("--fonts", default=f"{WSP_ROOT}/data/sims/fonts")
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    edit = dict(np.load(a.edit_npz))
    fr = ImageFont.truetype(f"{a.fonts}/Arial.ttf", 20); fb = ImageFont.truetype(f"{a.fonts}/Arial Bold.ttf", 22)
    fs = ImageFont.truetype(f"{a.fonts}/Arial.ttf", 15)
    sides = []
    for trial, label in (a.left, a.right):
        d = load_light(trial, a.route); ps, act = signals(d, edit)
        cap = cv2.VideoCapture(find_trial_dir(trial, a.route))
        col_step = None
        try:
            inf = json.load(open(f"{B}/clean_trial_{trial}/{a.route}/infractions.json"))
            rows = inf if isinstance(inf, list) else inf.get("infractions", [])
            cs = [r.get("step") for r in rows if "COLLISION" in str(r.get("event_type", "")).upper()]
            col_step = min(cs) if cs else None
        except Exception:
            pass
        sides.append(dict(trial=trial, label=label, ps=ps, act=act, cap=cap, n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                          out=outcome(trial, a.route), last=None, col=col_step))
    N = max(s["n"] for s in sides)
    W, H, TB, VH, SH = 1280, 720, 60, 480, 180
    proc = subprocess.Popen([FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "20",
                             "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "medium",
                             "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
    # static strip background per side
    for k in range(N):
        img = Image.new("RGB", (W, H), "white"); dr = ImageDraw.Draw(img)
        dr.text((16, 14), a.title or f"Route {a.route}", font=fb, fill=DARK)
        dr.text((W - 16, 18), f"t = {k * 0.05:5.1f} s", font=fr, fill=MID, anchor="ra")
        for j, s in enumerate(sides):
            x0 = j * 640
            if k < s["n"]:
                ok, f = s["cap"].read()
                if ok:
                    f = f[:, : f.shape[1] // 2]                     # third-person view (left half of the demo video)
                    f = f[200:200 + 810]                             # crop sky
                    f = cv2.resize(f, (640, VH), interpolation=cv2.INTER_AREA)
                    s["last"] = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            if s["last"] is not None:
                img.paste(s["last"], (x0, TB))
            col = s["out"][1]
            if s["col"] is not None and k + 1 >= s["col"]:
                tag, tcol = "collision", RED
            elif k >= s["n"] - 1:
                tag, tcol = s["out"]
            else:
                tag, tcol = "", DARK
            wl = dr.textlength(s["label"], font=fb); wt = dr.textlength(tag, font=fr) if tag else 0
            dr.rectangle([x0 + 8, TB + 8, x0 + 24 + max(wl, wt), TB + (62 if tag else 40)], fill="white")
            dr.text((x0 + 16, TB + 12), s["label"], font=fb, fill=DARK)
            if tag:
                dr.text((x0 + 16, TB + 38), tag, font=fr, fill=tcol)
            dr.line([x0 + 4, TB + 4, x0 + 4, TB + VH - 4], fill=col, width=0)
            # signal strip
            y0, y1 = TB + VH + 18, H - 22; xl, xr = x0 + 50, x0 + 620
            dr.rectangle([xl, y0, xr, y1], outline=LIGHT)
            n = len(s["ps"]); T = max(N, 1)
            def px(i): return xl + (xr - xl) * i / T
            def py(v, top=1.0): return y1 - (y1 - y0) * min(v, top) / top
            yt = py(0.9); dr.line([xl, yt, xr, yt], fill=MID, width=1)
            dr.text((x0 + 6, yt - 8), "0.9", font=fs, fill=MID)
            pts = [(px(i), py(s["ps"][i])) for i in range(0, min(n, k + 1))]
            if len(pts) > 1: dr.line(pts, fill=RED, width=2)
            pa = [(px(i), py(s["act"][i], 1.0)) for i in range(0, min(n, k + 1))]
            if len(pa) > 1: dr.line(pa, fill=ORANGE, width=2)
            dr.line([px(k), y0, px(k), y1], fill=DARK, width=1)
            dr.text((xl, y0 - 17), "P(stop)", font=fs, fill=RED)
            dr.text((xl + 70, y0 - 17), "unit 5" + (" (edited weights)" if j == 1 else " (if rewritten)"), font=fs, fill=ORANGE)
        dr.line([640, TB, 640, H], fill="white", width=4)
        proc.stdin.write(np.asarray(img).tobytes())
    proc.stdin.close(); proc.wait()
    print("wrote", a.out, N, "frames")


if __name__ == "__main__":
    main()
