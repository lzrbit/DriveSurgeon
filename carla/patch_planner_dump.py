# wsp-drive (2026-11-15): add an opt-in dump of TFv6 planning-decoder inputs/outputs to LEAD's open_loop_inference.py,
# for the hidden open-loop regression set R (prereg section 7). With env WSPAD_DUMP_PLANNER=<dir> (frames go to
# <dir>/<BENCHMARK_ROUTE_ID>/) every
# WSPAD_DUMP_EVERY-th decoder call (default 10, i.e. 2 Hz at 20 Hz) is saved as <dir>/frame_<n>.pt holding the BEV
# features (fp16), the context inputs the planning context encoder reads, and the decoder outputs. No-op unless set.
# Run after patch_head_override.py. Usage: python -I patch_planner_dump.py <path to open_loop_inference.py>
import sys
p = sys.argv[1]
s = open(p).read()
if "WSPAD_DUMP_PLANNER" in s:
    print("already patched"); sys.exit(0)
anchor = """                net.cuda(device=self.device).eval()
                self.nets.append(net)
"""
assert anchor in s, "anchor not found"
add = """                # --- wsp-drive: opt-in dump of planning-decoder inputs/outputs (no-op unless set) ---
                _wspad_dump = os.environ.get("WSPAD_DUMP_PLANNER", "")
                if _wspad_dump:
                    _wspad_dump = os.path.join(_wspad_dump, os.environ.get("BENCHMARK_ROUTE_ID", "route"))
                    os.makedirs(_wspad_dump, exist_ok=True)
                    _wspad_every = int(os.environ.get("WSPAD_DUMP_EVERY", "10"))
                    _wspad_state = {"n": 0}
                    _wspad_keys = ("speed", "command", "acceleration", "target_point",
                                   "target_point_previous", "target_point_next")

                    def _wspad_hook(module, args, kwargs, output, _dir=_wspad_dump, _every=_wspad_every,
                                    _st=_wspad_state, _keys=_wspad_keys):
                        _st["n"] += 1
                        if (_st["n"] - 1) % _every:
                            return
                        bev = args[0] if len(args) > 0 else kwargs.get("bev_features")
                        data = args[3] if len(args) > 3 else kwargs.get("data", {})
                        rec = {"bev_features": bev.detach().to("cpu", torch.float16),
                               "data": {k: data[k].detach().cpu() for k in _keys
                                        if k in data and torch.is_tensor(data[k])},
                               "out": [o.detach().float().cpu() if torch.is_tensor(o) else None for o in output]}
                        torch.save(rec, os.path.join(_dir, "frame_%06d.pt" % _st["n"]))

                    net.planning_decoder.register_forward_hook(_wspad_hook, with_kwargs=True)
                    print("WSPAD_DUMP_PLANNER every %d decoder calls -> %s" % (_wspad_every, _wspad_dump), flush=True)
""" + anchor
s = s.replace(anchor, add)
open(p, "w").write(s)
print("patched", p)
