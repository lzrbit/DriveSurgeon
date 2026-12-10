#!/usr/bin/env python3
"""Setup figure: road centre lines of the six CARLA towns (from OpenDRIVE, offline, no simulator) and
the waypoints of every route set, saved to one npz for plotting.
    python analysis/paper_maps.py  -> $WSP_ROOT/data/outputs/paper_materials/fig3_maps.npz"""
import glob, os, xml.etree.ElementTree as ET
import sys
import numpy as np, carla
D = os.path.join(os.environ.get("WSP_ROOT", "/opt/wsp-drive"), "data")
sys.path.insert(0, f"{D}/sims/CARLA_0.9.15/PythonAPI/carla")
from agents.navigation.global_route_planner import GlobalRoutePlanner

XODR = f"{D}/sims/CARLA_0.9.15/CarlaUE4/Content/Carla/Maps/OpenDrive"
R = f"{D}/sims/wspad_routes"
TOWNS = ["Town01", "Town02", "Town03", "Town04", "Town05", "Town10HD"]
out = {}; MAPS = {}
for t in TOWNS:
    m = carla.Map(t, open(f"{XODR}/{t}.xodr").read()); MAPS[t] = GlobalRoutePlanner(m, 2.0)
    lines = []
    for a, _ in m.get_topology():
        pts = [a] + a.next_until_lane_end(2.0)
        lines.append(np.array([[w.transform.location.x, w.transform.location.y] for w in pts], np.float32))
    out[f"roads_{t}"] = np.concatenate([np.vstack([l, [[np.nan, np.nan]]]) for l in lines])
    print(t, len(lines))
sets = {"cut_practice": sorted(glob.glob(f"{R}/_P_S7KP/S7_*.xml")), "ord_practice": sorted(glob.glob(f"{R}/_P_S7KP/KP_*.xml")),
        "cut_heldout": sorted(glob.glob(f"{R}/_F_S7/*.xml"))}
klist = [l.strip() for l in open(f"{D}/outputs/final_eval/s7_wsp_r3_K/routes.txt") if l.strip()]
sets["ord_heldout"] = [f"{R}/K_cand/{k}.xml" for k in klist]
for name, files in sets.items():
    for k, f in enumerate(files):
        r = ET.parse(f).getroot().find("route")
        kp = [carla.Location(float(q.get("x")), float(q.get("y")), float(q.get("z", 0))) for q in r.find("waypoints")]
        dense = []                                      # interpolate the sparse key points along the road network
        for a, b in zip(kp[:-1], kp[1:]):
            dense += [[w.transform.location.x, w.transform.location.y] for w, _ in MAPS[r.get("town")].trace_route(a, b)]
        p = np.array(dense if dense else [[l.x, l.y] for l in kp], np.float32)
        out[f"{name}__{k:03d}__{r.get('town')}"] = p
    print(name, len(files))
os.makedirs(f"{D}/outputs/paper_materials", exist_ok=True)
np.savez_compressed(f"{D}/outputs/paper_materials/fig3_maps.npz", **out)
print("saved")
