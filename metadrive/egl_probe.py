"""Which display pipe / GPU does panda3d use headless? Prints pipe, renderer and this PID's GPU lines.

    EGL_DEVICE_ID=4 python scripts/md/egl_probe.py [--headless]
"""
import os
import subprocess
import sys
import time

from panda3d.core import loadPrcFileData

dev = os.environ["EGL_DEVICE_ID"]
cfg = f"egl-device-index {dev}\nwindow-type offscreen\naudio-library-name null\n"
if "--headless" in sys.argv:
    cfg = "load-display p3headlessgl\naux-display p3headlessgl\n" + cfg
loadPrcFileData("", cfg)
from direct.showbase.ShowBase import ShowBase  # noqa: E402

b = ShowBase(windowType="offscreen")
b.graphicsEngine.renderFrame()
gsg = b.win.getGsg()
print("pipe:", b.pipe.getInterfaceName(), type(b.pipe).__name__)
print("renderer:", gsg.getDriverRenderer(), "| vendor:", gsg.getDriverVendor())
time.sleep(1)
pid = str(os.getpid())
out = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
print("gpu lines:", [line.strip() for line in out.splitlines() if f" {pid} " in line])
print("pid:", pid, flush=True)
time.sleep(float(os.environ.get("PROBE_HOLD", "0")))
b.destroy()
