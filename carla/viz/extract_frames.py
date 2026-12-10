#!/usr/bin/env python
"""DriveSurgeon (2026-11-26): cut single frames out of a recorded demo/input video (record_trial.sh) for figures.
    python extract_frames.py <video.mp4> <out_dir> <idx,idx,...> [--view cine|bev|full] [--crop x0,y0,x1,y1] [--width W]
Frame k of the video belongs to step k+1 of the light dump. The demo video is [third-person view | bird's-eye view],
960x1080 each. Writes <out_dir>/<video stem>_<view>_<idx>.jpg."""
import argparse, os, sys
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("out"); ap.add_argument("idx")
ap.add_argument("--view", default="full", choices=["cine", "bev", "full"])
ap.add_argument("--crop", default=""); ap.add_argument("--width", type=int, default=0); ap.add_argument("--quality", type=int, default=92)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
cap = cv2.VideoCapture(a.video); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
stem = os.path.splitext(os.path.basename(a.video))[0]
for i in [int(x) for x in a.idx.split(",") if x.strip()]:
    i = max(0, min(n - 1, i)); cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, fr = cap.read()
    if not ok:
        print("cannot read frame", i, file=sys.stderr); continue
    h, w = fr.shape[:2]
    if a.view == "cine": fr = fr[:, : w // 2]
    elif a.view == "bev": fr = fr[:, w // 2:]
    if a.crop:
        x0, y0, x1, y1 = [int(v) for v in a.crop.split(",")]; fr = fr[y0:y1, x0:x1]
    if a.width and fr.shape[1] != a.width:
        fr = cv2.resize(fr, (a.width, int(round(fr.shape[0] * a.width / fr.shape[1]))), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(a.out, f"{stem}_{a.view}_{i:05d}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
print("frames in video:", n)
