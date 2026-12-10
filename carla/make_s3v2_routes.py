# wsp-drive 2026-11-17: S3 v2 routes. v1 put the route scenario trigger point 24 m behind the parked lead car; the
# route triggers a scenario only when the ego is within 2 m of that point, and TFv6 stops about 28 m behind a
# standing car, i.e. ~4 m before the trigger: the scenario never started (deadlock). v2 moves the trigger point to
# the second route waypoint (the scenario starts right away) and sets lead_start_m = 45 (the lead starts driving
# once the ego is within 45 m). Everything else (lead and brake positions, lights, waypoints) is unchanged.
import math, os, re, shutil, sys
src, dst = sys.argv[1:3]
os.makedirs(dst, exist_ok=False)
n = 0
for f in sorted(os.listdir(src)):
    p = os.path.join(src, f)
    if not f.endswith(".xml"):
        if os.path.isfile(p): shutil.copy(p, os.path.join(dst, f))
        continue
    x = open(os.path.realpath(p)).read()
    if "WspadLeadHardBrake" not in x:
        continue
    wps = re.findall(r'<position x="([-0-9.]+)" y="([-0-9.]+)" z="([-0-9.]+)" />', x)
    lx = float(re.search(r'lead_x value="([-0-9.]+)"', x).group(1)); ly = float(re.search(r'lead_y value="([-0-9.]+)"', x).group(1))
    d0 = math.hypot(float(wps[0][0]) - lx, float(wps[0][1]) - ly)
    w = wps[1]
    x2 = re.sub(r'<trigger_point x="[-0-9.]+" y="[-0-9.]+" z="[-0-9.]+"', f'<trigger_point x="{w[0]}" y="{w[1]}" z="{w[2]}"', x, count=1)
    x2 = x2.replace('<lead_drive ', '<lead_start_m value="45" /><lead_drive ', 1)
    assert x2 != x and "lead_start_m" in x2
    open(os.path.join(dst, f), "w").write(x2); n += 1
    print(f[:-4], "route start to lead %.1f m" % d0)
print("wrote", n, "routes to", dst)
