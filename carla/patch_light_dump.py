# DriveSurgeon (2026-11-26): add an opt-in LIGHT per-step dump to LEAD's open_loop_inference.py, for figures and videos.
# With env WSPAD_DUMP_LIGHT=<dir> every planning-decoder call appends one small row (the 256-d target-speed query that
# feeds target_speed_decoder, the speed logits, the driven target speed, the predicted route, the context inputs and,
# for plots only, privileged simulator state: ego pose/speed and the nearest vehicles ahead). Rows are written to
# <dir>/<BENCHMARK_ROUTE_ID>/chunk_<k>.npz every 100 steps and at exit. Nothing here is fed back to the policy, and
# every part is wrapped in try/except, so a failure can never change the driving. No-op unless the variable is set.
# Run after patch_head_override.py and patch_planner_dump.py. Usage: python -I patch_light_dump.py <open_loop_inference.py>
import sys
p = sys.argv[1]
s = open(p).read()
if "WSPAD_DUMP_LIGHT" in s:
    print("already patched"); sys.exit(0)
anchor = """                net.cuda(device=self.device).eval()
                self.nets.append(net)
"""
assert s.count(anchor) == 1, "anchor not found exactly once"
add = """                # --- DriveSurgeon: opt-in light per-step dump for figures/videos (no-op unless set) ---
                _wspad_light = os.environ.get("WSPAD_DUMP_LIGHT", "")
                if _wspad_light:
                    import atexit as _wspad_atexit
                    import time as _wspad_time
                    import numpy as _wspad_np
                    _wspad_light = os.path.join(_wspad_light, os.environ.get("BENCHMARK_ROUTE_ID", "route"))
                    os.makedirs(_wspad_light, exist_ok=True)
                    _wspad_ls = {"n": 0, "rows": {}, "chunk": 0, "q": None}

                    def _wspad_light_flush(_st=_wspad_ls, _dir=_wspad_light, _np=_wspad_np):
                        try:
                            if _st["rows"]:
                                _np.savez(os.path.join(_dir, "chunk_%05d.npz" % _st["chunk"]),
                                          **{k: _np.stack(v) for k, v in _st["rows"].items()})
                                _st["rows"] = {}
                                _st["chunk"] += 1
                        except Exception as _e:  # noqa: BLE001
                            print("WSPAD_DUMP_LIGHT flush failed: %r" % (_e,), flush=True)

                    def _wspad_light_pre(module, args, _st=_wspad_ls):
                        try:
                            _st["q"] = args[0].detach().float().cpu().numpy()[0]
                        except Exception:  # noqa: BLE001
                            _st["q"] = None

                    def _wspad_light_sim(_np=_wspad_np):
                        # privileged simulator state, for plots only
                        out = {"sim_t": _np.float64("nan"), "ego_xy": _np.full(2, _np.nan), "ego_yaw": _np.float64("nan"),
                               "ego_speed": _np.float64("nan"), "ahead": _np.full((4, 4), _np.nan)}
                        try:
                            import math
                            from srunner.scenariomanager.carla_data_provider import CarlaDataProvider as _C
                            w = _C.get_world()
                            out["sim_t"] = _np.float64(w.get_snapshot().timestamp.elapsed_seconds)
                            actors = w.get_actors().filter("vehicle.*")
                            ego = None
                            for a in actors:
                                if a.attributes.get("role_name", "") == "hero":
                                    ego = a
                                    break
                            if ego is None:
                                return out
                            tf = ego.get_transform(); v = ego.get_velocity()
                            yaw = math.radians(tf.rotation.yaw); c, s_ = math.cos(yaw), math.sin(yaw)
                            out["ego_xy"] = _np.array([tf.location.x, tf.location.y])
                            out["ego_yaw"] = _np.float64(tf.rotation.yaw)
                            out["ego_speed"] = _np.float64(math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z))
                            rows = []
                            for a in actors:
                                if a.id == ego.id:
                                    continue
                                l = a.get_location(); dx, dy = l.x - tf.location.x, l.y - tf.location.y
                                fx, fy = c * dx + s_ * dy, -s_ * dx + c * dy   # ego frame: x forward, y right
                                if 0.0 < fx < 80.0 and abs(fy) < 8.0:
                                    va = a.get_velocity()
                                    rows.append((fx, fy, math.sqrt(va.x * va.x + va.y * va.y + va.z * va.z), float(a.id)))
                            rows.sort()
                            for i, r in enumerate(rows[:4]):
                                out["ahead"][i] = r
                        except Exception:  # noqa: BLE001
                            pass
                        return out

                    def _wspad_light_hook(module, args, kwargs, output, _st=_wspad_ls, _np=_wspad_np):
                        try:
                            _st["n"] += 1
                            data = args[3] if len(args) > 3 else kwargs.get("data", {})
                            row = {"n": _np.int64(_st["n"]), "t_wall": _np.float64(_wspad_time.time())}
                            row["speed_query"] = (_st["q"] if _st["q"] is not None else _np.full(256, _np.nan)).astype(_np.float32)
                            route, _wps, dist, scalar = output[0], output[1], output[2], output[3]
                            row["speed_logits"] = (dist.detach().float().cpu().numpy()[0] if dist is not None
                                                   else _np.full(8, _np.nan)).astype(_np.float32)
                            row["target_speed"] = _np.float32(scalar.detach().float().cpu().numpy().reshape(-1)[0]
                                                              if scalar is not None else _np.nan)
                            row["route"] = (route.detach().float().cpu().numpy()[0] if route is not None
                                            else _np.full((10, 2), _np.nan)).astype(_np.float32)
                            for k, d in (("speed", 1), ("command", 6), ("target_point", 2)):
                                x = data.get(k) if hasattr(data, "get") else None
                                x = x.detach().float().cpu().numpy().reshape(-1) if torch.is_tensor(x) else _np.full(d, _np.nan)
                                row["in_" + k] = x.astype(_np.float32)
                            row.update(_wspad_light_sim())
                            for k, v in row.items():
                                _st["rows"].setdefault(k, []).append(_np.asarray(v))
                            if _st["n"] % 100 == 0:
                                _wspad_light_flush()
                        except Exception as _e:  # noqa: BLE001
                            if _st["n"] < 3:
                                print("WSPAD_DUMP_LIGHT hook failed: %r" % (_e,), flush=True)

                    net.planning_decoder.target_speed_decoder.register_forward_pre_hook(_wspad_light_pre)
                    net.planning_decoder.register_forward_hook(_wspad_light_hook, with_kwargs=True)
                    _wspad_atexit.register(_wspad_light_flush)
                    print("WSPAD_DUMP_LIGHT -> %s" % _wspad_light, flush=True)
""" + anchor
s = s.replace(anchor, add)
open(p, "w").write(s)
print("patched", p)
