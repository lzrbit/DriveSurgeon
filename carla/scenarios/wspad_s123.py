#!/usr/bin/env python
# wsp-drive self-built planning-level scenarios S1-S3, version 2 (2026-11-15 evening, after the code review; prereg
# refine-logs/carla_hybrid_prereg_2026-11-15.md addendum 6). Routes are built by carla/build_s123_routes.py from
# junction-free map stretches; every scenario position comes from the route XML as absolute coordinates on that path.
# Standard CARLA / scenario_runner building blocks and standard assets only; no Fail2Drive code, routes or assets.
#
#   WspadFullyBlocked      S1: a parked vehicle in EVERY lane of the cross-section at (block_x, block_y) (driving,
#                          bidirectional, parking, shoulder >= 2 m; both directions). Removed wait_s seconds after the
#                          ego is within 15 m, or within 60 m and stopped for 2 s.
#   WspadPedestriansOnRoad S2: 1-3 pedestrians start at (walker_x, walker_y) in the ego lane and walk along the lane
#                          (direction re-read from the map every tick) at walker_speed for walk_s seconds once the ego
#                          is within 30 m, then leave the road.
#   WspadLeadHardBrake     S3: a lead car (a model with working lights) at (lead_x, lead_y, lead_yaw) starts when the ego
#                          is within 25 m, drives at 10 m/s and brakes at full force at (brake_x, brake_y); brake lights
#                          on or off. It leaves once the ego has stopped within 40 m of it, or 30 s after the stop.
# All three register in CarlaDataProvider.active_scenarios in the expert runner and clear themselves at the end.
# Install: symlink into <scenario_runner>/srunner/scenarios/ of both runners.

from __future__ import print_function

import carla
import py_trees

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import (ActorDestroy, Idle, AtomicBehavior,
                                                                      WaypointFollower, StopVehicle)
from srunner.scenariomanager.scenarioatomics.atomic_trigger_conditions import (InTriggerDistanceToLocation,
                                                                               InTriggerDistanceToVehicle,
                                                                               DriveDistance, StandStill)
from srunner.scenarios.basic_scenario import BasicScenario

BLOCKABLE = (carla.LaneType.Driving, carla.LaneType.Bidirectional, carla.LaneType.Parking, carla.LaneType.Shoulder)


def _param(config, name, cast):
    if name not in config.other_parameters:
        raise ValueError("WSPAD: route parameter %s missing" % name)
    return cast(config.other_parameters[name]['value'])


def _location(config, prefix):
    return carla.Location(x=_param(config, prefix + "_x", float), y=_param(config, prefix + "_y", float),
                          z=_param(config, prefix + "_z", float))


def _register_for_expert(scenario, config, first_actor=None):
    if not hasattr(CarlaDataProvider, "active_scenarios"):
        return
    try:
        from srunner.scenariomanager.carla_data_provider import ActiveScenario
        CarlaDataProvider.active_scenarios.append(ActiveScenario(
            type(scenario).__name__, first_actor=first_actor, scenario_id=id(scenario),
            trigger_location=config.trigger_points[0].location))
    except Exception as e:
        print("WSPAD: could not register %s for the expert: %s" % (type(scenario).__name__, e))


def _clear_for_expert(scenario):
    try:
        from srunner.tools.background_manager import ClearScenarioType
        return ClearScenarioType(id(scenario))
    except Exception:
        return None


def _destroy(actors):
    for a in actors:
        try:
            a.destroy()
        except Exception:
            pass


class SetLights(AtomicBehavior):
    """Set a vehicle's light state once and log what the simulator reports back."""

    def __init__(self, actor, state, name="SetLights"):
        super(SetLights, self).__init__(name, actor)
        self._state = state

    def update(self):
        self._actor.set_light_state(carla.VehicleLightState(self._state))
        print("WSPAD S3: lead light state now %s" % self._actor.get_light_state(), flush=True)
        return py_trees.common.Status.SUCCESS


class WalkAlongLane(AtomicBehavior):
    """Walk a pedestrian along its lane at a given speed for a given time (direction from the map every tick)."""

    def __init__(self, walker, speed, duration, name="WalkAlongLane"):
        super(WalkAlongLane, self).__init__(name, walker)
        self._speed, self._duration, self._start = speed, duration, None
        self._map = CarlaDataProvider.get_map()

    def initialise(self):
        self._start = CarlaDataProvider.get_world().get_snapshot().timestamp.elapsed_seconds
        super(WalkAlongLane, self).initialise()

    def update(self):
        now = CarlaDataProvider.get_world().get_snapshot().timestamp.elapsed_seconds
        if now - self._start >= self._duration:
            self._actor.apply_control(carla.WalkerControl(speed=0.0))
            return py_trees.common.Status.SUCCESS
        here = self._actor.get_location()
        wp = self._map.get_waypoint(here)
        nxt = wp.next(3.0) if wp else None
        if not nxt:
            return py_trees.common.Status.SUCCESS
        d = nxt[0].transform.location - here
        n = (d.x ** 2 + d.y ** 2) ** 0.5 or 1.0
        self._actor.apply_control(carla.WalkerControl(direction=carla.Vector3D(d.x / n, d.y / n, 0.0), speed=self._speed))
        return py_trees.common.Status.RUNNING


class WspadFullyBlocked(BasicScenario):
    """S1: every lane of the road cross-section is blocked by parked vehicles for a while."""

    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False, criteria_enable=True,
                 timeout=180):
        self._world = world
        self._map = CarlaDataProvider.get_map()
        self._wait = _param(config, 'wait_s', float)
        self._model = _param(config, 'blocker_model', str)
        self._block_location = _location(config, 'block')
        self.timeout = timeout
        super(WspadFullyBlocked, self).__init__("WspadFullyBlocked", ego_vehicles, config, world, debug_mode,
                                                criteria_enable=criteria_enable)

    @staticmethod
    def _lanes(wp):
        lanes, seen = [], set()
        for step in ("get_left_lane", "get_right_lane"):
            cur = wp
            for _ in range(10):
                key = (cur.road_id, cur.section_id, cur.lane_id)
                if key not in seen:
                    seen.add(key)
                    wide = cur.lane_type != carla.LaneType.Shoulder or cur.lane_width >= 2.0
                    if cur.lane_type in BLOCKABLE and wide:
                        lanes.append(cur)
                cur = getattr(cur, step)()
                if cur is None or cur.lane_type in (carla.LaneType.Sidewalk, carla.LaneType.NONE):
                    break
        return lanes

    def _initialize_actors(self, config):
        wp = self._map.get_waypoint(self._block_location)
        if wp is None or wp.is_junction:
            raise ValueError("WSPAD S1: block location not on a driving lane outside junctions")
        spawned = []
        try:
            for lane in self._lanes(wp):
                t = lane.transform
                actor = CarlaDataProvider.request_new_actor(self._model, carla.Transform(t.location, t.rotation),
                                                            rolename='scenario no lights')
                if actor is None:
                    raise ValueError("WSPAD S1: could not spawn a blocker in lane %d" % lane.lane_id)
                actor.apply_control(carla.VehicleControl(hand_brake=True))
                spawned.append(actor)
        except Exception:
            _destroy(spawned)
            raise
        self.other_actors.extend(spawned)
        print("WSPAD S1: %d lanes blocked at (%.1f, %.1f), removed %.0f s after the ego arrives"
              % (len(spawned), self._block_location.x, self._block_location.y, self._wait), flush=True)
        _register_for_expert(self, config, spawned[0])

    def _create_behavior(self):
        ego = self.ego_vehicles[0]
        arrived = py_trees.composites.Parallel("EgoAtBlock", policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)
        arrived.add_child(InTriggerDistanceToLocation(ego, self._block_location, 15.0))
        stopped = py_trees.composites.Sequence("EgoStoppedBeforeBlock")
        stopped.add_child(InTriggerDistanceToLocation(ego, self._block_location, 60.0))
        stopped.add_child(StandStill(ego, name="StandStill", duration=2.0))
        arrived.add_child(stopped)
        seq = py_trees.composites.Sequence("WspadFullyBlocked")
        seq.add_child(arrived)
        seq.add_child(Idle(self._wait))
        for actor in self.other_actors:
            seq.add_child(ActorDestroy(actor))
        seq.add_child(DriveDistance(ego, 15.0))
        clear = _clear_for_expert(self)
        if clear is not None:
            seq.add_child(clear)
        return seq

    def _create_test_criteria(self):
        return []

    def __del__(self):
        self.remove_all_actors()


class WspadPedestriansOnRoad(BasicScenario):
    """S2: pedestrians walk along the ego lane ahead of the ego for a while, then leave the road."""

    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False, criteria_enable=True,
                 timeout=180):
        self._world = world
        self._map = CarlaDataProvider.get_map()
        self._n = int(_param(config, 'walkers', float))
        self._speed = _param(config, 'walker_speed', float)
        self._walk = _param(config, 'walk_s', float)
        self._start_location = _location(config, 'walker')
        self.timeout = timeout
        super(WspadPedestriansOnRoad, self).__init__("WspadPedestriansOnRoad", ego_vehicles, config, world,
                                                     debug_mode, criteria_enable=criteria_enable)

    def _initialize_actors(self, config):
        wp = self._map.get_waypoint(self._start_location)
        if wp is None or wp.is_junction:
            raise ValueError("WSPAD S2: walker start not on a driving lane outside junctions")
        right, yaw = wp.transform.get_right_vector(), wp.transform.rotation.yaw
        spawned = []
        try:
            for i in range(self._n):
                ahead = wp.next(2.5 * i)[0] if i > 0 else wp
                lateral = (-0.6 if i % 2 == 0 else 0.6) if self._n > 1 else 0.0
                loc = ahead.transform.location + carla.Location(x=right.x * lateral, y=right.y * lateral, z=1.0)
                walker = CarlaDataProvider.request_new_actor('walker.*', carla.Transform(loc, carla.Rotation(yaw=yaw)))
                if walker is None:
                    raise ValueError("WSPAD S2: could not spawn pedestrian %d" % i)
                spawned.append(walker)
        except Exception:
            _destroy(spawned)
            raise
        self.other_actors.extend(spawned)
        print("WSPAD S2: %d pedestrians at (%.1f, %.1f), %.1f m/s for %.0f s"
              % (len(spawned), self._start_location.x, self._start_location.y, self._speed, self._walk), flush=True)
        _register_for_expert(self, config, spawned[0])

    def _create_behavior(self):
        seq = py_trees.composites.Sequence("WspadPedestriansOnRoad")
        seq.add_child(InTriggerDistanceToLocation(self.ego_vehicles[0], self._start_location, 30.0))
        walk = py_trees.composites.Parallel("Walk", policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ALL)
        for walker in self.other_actors:
            walk.add_child(WalkAlongLane(walker, self._speed, self._walk))
        seq.add_child(walk)
        for walker in self.other_actors:
            seq.add_child(ActorDestroy(walker))
        seq.add_child(DriveDistance(self.ego_vehicles[0], 15.0))
        clear = _clear_for_expert(self)
        if clear is not None:
            seq.add_child(clear)
        return seq

    def _create_test_criteria(self):
        return []

    def __del__(self):
        self.remove_all_actors()


class WspadLeadHardBrake(BasicScenario):
    """S3: a lead car drives ahead of the ego and brakes at full force at a fixed point."""
    LEAD_MODELS = ("vehicle.nissan.patrol_2021", "vehicle.tesla.model3", "vehicle.lincoln.mkz_2020")

    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False, criteria_enable=True,
                 timeout=180):
        self._world = world
        self._map = CarlaDataProvider.get_map()
        self._lights = _param(config, 'brake_lights', str).lower() == 'on'
        self._lead_location = _location(config, 'lead')
        self._lead_yaw = _param(config, 'lead_yaw', float)
        self._brake_location = _location(config, 'brake')
        self._start_m = (float(config.other_parameters['lead_start_m']['value'])
                         if 'lead_start_m' in config.other_parameters else 45.0)  # S3 v2 (2026-11-17)
        self.timeout = timeout
        super(WspadLeadHardBrake, self).__init__("WspadLeadHardBrake", ego_vehicles, config, world, debug_mode,
                                                 criteria_enable=criteria_enable)

    def _initialize_actors(self, config):
        lib = CarlaDataProvider._blueprint_library
        model = None
        for m in self.LEAD_MODELS:
            bps = lib.filter(m)
            if bps and bps[0].has_attribute('has_lights') and bps[0].get_attribute('has_lights').as_bool():
                model = m
                break
        if model is None:
            raise ValueError("WSPAD S3: no lead model with working lights")
        t = carla.Transform(self._lead_location + carla.Location(z=0.2), carla.Rotation(yaw=self._lead_yaw))
        lead = CarlaDataProvider.request_new_actor(model, t)
        if lead is None:
            raise ValueError("WSPAD S3: could not spawn the lead car")
        lead.set_light_state(carla.VehicleLightState(carla.VehicleLightState.NONE))
        self.other_actors.append(lead)
        print("WSPAD S3: lead car %s, brake lights %s" % (model, "on" if self._lights else "off"), flush=True)
        _register_for_expert(self, config, lead)

    def _create_behavior(self):
        lead, ego = self.other_actors[0], self.ego_vehicles[0]
        drive = py_trees.composites.Parallel("LeadDrives", policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)
        drive.add_child(WaypointFollower(lead, 10.0))
        drive.add_child(InTriggerDistanceToLocation(lead, self._brake_location, 2.0))
        seq = py_trees.composites.Sequence("WspadLeadHardBrake")
        # 2026-11-17 (S3 v2): v1 used 25 m, but TFv6 stops about 28 m behind a standing car, so the parked lead never
        # started and the ego was blocked forever (scenario deadlock, not a braking failure). The lead now starts when
        # the ego is within lead_start_m (route parameter, default 45 m) and then drives ahead of it.
        seq.add_child(InTriggerDistanceToVehicle(lead, ego, distance=self._start_m, name="EgoClose"))
        seq.add_child(drive)
        if self._lights:
            seq.add_child(SetLights(lead, carla.VehicleLightState.Brake, name="BrakeLightsOn"))
        seq.add_child(StopVehicle(lead, 1.0))
        leave = py_trees.composites.Parallel("LeadLeaves", policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)
        behind = py_trees.composites.Sequence("EgoStoppedBehind")
        behind.add_child(InTriggerDistanceToVehicle(lead, ego, distance=40, name="Near"))
        behind.add_child(StandStill(ego, name="StandStill", duration=1))
        leave.add_child(behind)
        leave.add_child(Idle(30))
        seq.add_child(leave)
        seq.add_child(ActorDestroy(lead))
        seq.add_child(DriveDistance(ego, 15.0))
        clear = _clear_for_expert(self)
        if clear is not None:
            seq.add_child(clear)
        return seq

    def _create_test_criteria(self):
        return []

    def __del__(self):
        self.remove_all_actors()
