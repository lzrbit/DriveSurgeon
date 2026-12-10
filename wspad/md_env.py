"""MetaDrive camera-driving environment for the WSP pilot.

Observation given to the policy at every 0.1 s step:
  image  : front RGB camera, 128x64, uint8
  meas   : [speed_mps, tp_x, tp_y]  -- tp = route target point 15 m ahead, ego frame (x forward, y left)
Action: [steering, throttle/brake] in [-1, 1] (MetaDrive convention).

Shift A ("localisation bias"): an Ornstein-Uhlenbeck bias with time constant TAU and stationary std
sigma (metres) is added to tp_x and tp_y independently, seeded per episode, so the bias is reproducible.

Hardened success (SR*): the episode ends at the destination, with no crash of any kind, never out of
road / out of the planned route (TERM_MODES["route"], the pilot default), and within the step limit.
Pilot setting (2026-11-13): no traffic (WSPAD_TRAFFIC=0); see docs/progress.md for why.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

IMG_W, IMG_H = 128, 64
LOOKAHEAD_M = 15.0
TAU_S = 8.0
DT = 0.1


TERM_MODES = {
    # Pilot default: fail when the car leaves the planned route's lanes or the road surface, or collides.
    # Solid-line contacts are not terminal (the IDM expert itself grazes them when turning).
    "route": dict(out_of_route_done=True),
    # MetaDrive default: any solid-line / sidewalk contact also ends the episode.
    "strict": dict(out_of_route_done=False, on_continuous_line_done=True),
    # Only leaving the road surface (or a collision) ends the episode.
    "lenient": dict(out_of_route_done=False, on_continuous_line_done=False),
}


def make_env(seed_start: int, num_scenarios: int, traffic_density: float = 0.0, horizon: int = 1500,
             extra: dict | None = None, term: str | None = None):
    import os

    from panda3d.core import loadPrcFileData

    # panda3d ignores egl-device-index on this host and would render on physical GPU 0 (someone else's).
    # Every MetaDrive process must therefore run under scripts/gpu_jail.sh, which exposes exactly one GPU.
    if not os.environ.get("WSPAD_GPU_JAIL"):
        raise RuntimeError("run MetaDrive only via `bash scripts/gpu_jail.sh <gpu> python ...`")
    loadPrcFileData("", "egl-device-index 0")
    from metadrive.component.sensors.rgb_camera import RGBCamera
    from metadrive.envs.metadrive_env import MetaDriveEnv

    cfg = dict(
        use_render=False,
        image_observation=True,
        norm_pixel=False,
        stack_size=1,
        sensors=dict(rgb_camera=(RGBCamera, IMG_W, IMG_H)),
        # No navigation markers in the images: the route must reach the policy only via the target point.
        vehicle_config=dict(image_source="rgb_camera", show_navi_mark=False, show_dest_mark=False,
                            show_line_to_dest=False, show_line_to_navi_mark=False),
        interface_panel=[],
        start_seed=seed_start,
        num_scenarios=num_scenarios,
        map=3,
        traffic_density=traffic_density,
        horizon=horizon,
        log_level=50,
    )
    cfg.update(TERM_MODES[term or os.environ.get("WSPAD_TERM", "route")])
    cfg.update(extra or {})
    return MetaDriveEnv(cfg)


def target_point(vehicle, lookahead: float = LOOKAHEAD_M) -> tuple[float, float]:
    """Route point `lookahead` metres ahead along the reference lane, in the ego frame."""
    nav = vehicle.navigation
    refs = nav.current_ref_lanes
    lane = vehicle.lane if vehicle.lane in refs else refs[0]
    idx = refs.index(lane)
    s, _ = lane.local_coordinates(vehicle.position)
    s_t = s + lookahead
    if s_t <= lane.length:
        p = lane.position(s_t, 0)
    else:
        nxt = nav.next_ref_lanes
        if nxt:
            l2 = nxt[min(idx, len(nxt) - 1)]
            p = l2.position(min(s_t - lane.length, l2.length), 0)
        else:
            p = lane.position(lane.length, 0)
    dx, dy = p[0] - vehicle.position[0], p[1] - vehicle.position[1]
    h = vehicle.heading_theta
    return (math.cos(h) * dx + math.sin(h) * dy, -math.sin(h) * dx + math.cos(h) * dy)


class OUBias:
    """2-D Ornstein-Uhlenbeck bias, stationary std `sigma` metres, time constant TAU_S."""

    def __init__(self, sigma: float, seed: int):
        self.sigma = float(sigma)
        self.rng = np.random.default_rng(seed)
        self.b = self.rng.normal(0.0, self.sigma, size=2) if self.sigma > 0 else np.zeros(2)
        self.a = math.exp(-DT / TAU_S)

    def step(self) -> np.ndarray:
        if self.sigma > 0:
            self.b = self.a * self.b + self.sigma * math.sqrt(1 - self.a ** 2) * self.rng.normal(size=2)
        return self.b


def get_obs(env, obs, bias: np.ndarray | None):
    img = obs["image"][..., -1] if obs["image"].ndim == 4 else obs["image"]
    v = env.agent
    tx, ty = target_point(v)
    if bias is not None:
        tx, ty = tx + float(bias[0]), ty + float(bias[1])
    speed = float(v.speed) / 3.6 if getattr(v, "speed_km_h", None) is None else float(v.speed_km_h) / 3.6
    return np.ascontiguousarray(img, dtype=np.uint8), np.array([speed, tx, ty], dtype=np.float32)


@dataclass
class EpisodeResult:
    seed: int
    success: bool
    arrive_dest: bool
    crash: bool
    out_of_road: bool
    timeout: bool
    route_completion: float
    steps: int
    reason: str


def episode_outcome(seed: int, info: dict, steps: int, horizon: int) -> EpisodeResult:
    crash = bool(info.get("crash", False) or info.get("crash_vehicle", False) or info.get("crash_object", False)
                 or info.get("crash_building", False) or info.get("crash_human", False)
                 or info.get("crash_sidewalk", False))
    oor = bool(info.get("out_of_road", False))
    arrive = bool(info.get("arrive_dest", False))
    timeout = (not arrive) and (steps >= horizon or bool(info.get("max_step", False)))
    success = arrive and not crash and not oor
    if success:
        reason = "success"
    elif crash:
        reason = "crash"
    elif oor:
        reason = "out_of_road"
    elif timeout:
        reason = "timeout"
    else:
        reason = "other"
    rc = float(info.get("route_completion", np.nan))
    return EpisodeResult(seed, success, arrive, crash, oor, timeout, rc, steps, reason)
