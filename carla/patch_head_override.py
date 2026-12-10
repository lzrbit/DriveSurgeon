# wsp-drive (2026-11-15): add an opt-in head-weight override to LEAD's open_loop_inference.py (TFv6 weight loading).
# With env WSPAD_HEAD_OVERRIDE=<file.pt> (a dict of tensors), after the normal load the listed tensors replace the
# model's; only the three editable parts are accepted, shapes must match, the file's sha256 is logged.
# Without the variable nothing changes. Keeps a .orig backup. Usage: python -I patch_head_override.py <path>
import sys, shutil, os
p = sys.argv[1]
s = open(p).read()
if "WSPAD_HEAD_OVERRIDE" in s:
    print("already patched"); sys.exit(0)
anchor = """                net.load_state_dict(
                    state_dict,
                    strict=config_open_loop.strict_weight_load,
                )
"""
assert anchor in s, "anchor not found"
add = anchor + """                # --- wsp-drive: opt-in override of the three editable planning parts (no-op unless set) ---
                _wspad_override = os.environ.get("WSPAD_HEAD_OVERRIDE", "")
                if _wspad_override:
                    import hashlib as _wspad_hashlib
                    _wspad_allowed = ("planning_decoder.planning_context_encoder.tp_encoder.",
                                      "planning_decoder.route_decoder.",
                                      "planning_decoder.target_speed_decoder.")
                    _wspad_sd = torch.load(_wspad_override, map_location=self.device, weights_only=True)
                    _wspad_params = dict(net.named_parameters())
                    for _k, _v in _wspad_sd.items():
                        if not _k.startswith(_wspad_allowed) or _k not in _wspad_params:
                            raise RuntimeError("WSPAD override: tensor not allowed or unknown: %s" % _k)
                        if tuple(_v.shape) != tuple(_wspad_params[_k].shape):
                            raise RuntimeError("WSPAD override: shape mismatch for %s" % _k)
                    with torch.no_grad():
                        for _k, _v in _wspad_sd.items():
                            _wspad_params[_k].copy_(_v.to(_wspad_params[_k].dtype))
                    _wspad_sha = _wspad_hashlib.sha256(open(_wspad_override, "rb").read()).hexdigest()
                    print("WSPAD_HEAD_OVERRIDE applied: %d tensors from %s sha256 %s"
                          % (len(_wspad_sd), _wspad_override, _wspad_sha), flush=True)
                    LOG.info("WSPAD head override %s (%d tensors, sha256 %s)", _wspad_override, len(_wspad_sd), _wspad_sha)
"""
s = s.replace(anchor, add)
if not os.path.exists(p + ".orig"):
    shutil.copy2(p, p + ".orig")
open(p, "w").write(s)
print("patched", p)
