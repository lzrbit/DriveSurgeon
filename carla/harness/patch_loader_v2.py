#!/usr/bin/env python
# wsp-drive (2026-11-16): switch the WSPAD_HEAD_OVERRIDE loader in lead/inference/open_loop_inference.py to the shared
# validator carla/harness/headio.py (exact 8-tensor key set, shapes, finite, |w| bound; bytes read once and hashed
# before loading; accepts .pt or .npz). Idempotent; keeps a .pre_headio backup.
import re, shutil, sys
WSP_ROOT = __import__("os").environ.get("WSP_ROOT", "/opt/wsp-drive")  # install root (code/, data/, envs/)
P = f"{WSP_ROOT}/data/sims/lead/lead/inference/open_loop_inference.py"
s = open(P).read()
if "headio" in s:
    print("already patched"); sys.exit(0)
start = s.index("                    _wspad_allowed = (")
end = s.index('                    print("WSPAD_HEAD_OVERRIDE applied')
new = '''                    import sys as _wspad_sys
                    _wspad_sys.path.insert(0, __import__("os").environ.get("WSP_ROOT", "/opt/wsp-drive") + "/code/carla/harness")
                    from headio import load_override as _wspad_load  # noqa: E402
                    _wspad_sd, _wspad_sha = _wspad_load(_wspad_override)
                    _wspad_params = dict(net.named_parameters())
                    with torch.no_grad():
                        for _k, _v in _wspad_sd.items():
                            _wspad_params[_k].copy_(_v.to(_wspad_params[_k].device, _wspad_params[_k].dtype))
'''
shutil.copyfile(P, P + ".pre_headio")
s = s[:start] + new + s[end:]
compile(s, P, "exec")
open(P, "w").write(s)
print("patched")
