#!/usr/bin/env python
# wsp-drive self-built scenarios S6 and S7 (2026-11-18). Chosen after the TFv6 base survey on Fail2Drive
# (docs/f2d_base_survey_2026-11-17.md: CustomObstacles 90%, Wall 80%, HardBrake 80% failure) and implemented
# independently from the Fail2Drive paper's prose descriptions with standard CARLA / scenario_runner building blocks and
# standard CARLA 0.9.15 assets only: no Fail2Drive code, routes, scenario definitions or assets (its Rule 1).
#
#   WspadOddObstacle  S6: 1-2 unusual static props (standard CARLA props that rarely appear on roads) across the ego
#                     lane at (block_x, block_y); the other lanes stay free. Removed wait_s seconds after the ego is
#                     within 12 m, or within 60 m and stopped for 2 s. Correct: no collision (stop or pass around).
#   WspadCutInBrake   S7: a car in the adjacent same-direction lane, about lead_ahead m ahead of the trigger, starts
#                     when the ego is within 40 m and drives at lead_speed; when the ego is within cut_dist m it cuts
#                     into the ego lane over cut_len m and immediately brakes at full force. It leaves once the ego has
#                     stopped within 40 m of it, or 30 s after the stop. Correct: no collision.
# Both register in CarlaDataProvider.active_scenarios in the expert runner and clear themselves at the end.
# Install: symlink into <scenario_runner>/srunner/scenarios/ of both runners (as wspad_s123.py).

from __future__ import print_function

import math

import carla
import py_trees

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import (ActorDestroy, Idle, WaypointFollower,
                                                                      StopVehicle, LaneChange)
from srunner.scenariomanager.scenarioatomics.atomic_trigger_conditions import (InTriggerDistanceToLocation,
                                                                               InTriggerDistanceToVehicle,
                                                                               DriveDistance, StandStill)
from srunner.scenarios.basic_scenario import BasicScenario
from srunner.scenarios.wspad_s123 import _param, _location, _register_for_expert, _clear_for_expert, _destroy


class WspadOddObstacle(BasicScenario):
    """S6: unusual static props block the ego lane for a while; the other lanes stay free."""

    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False, criteria_enable=True,
                 timeout=180):
        self._world = world
        self._map = CarlaDataProvider.get_map()
        self._wait = _param(config, 'wait_s', float)
        self._models = _param(config, 'prop_models', str).split(",")
        self._block_location = _location(config, 'block')
        self.timeout = timeout
        super(WspadOddObstacle, self).__init__("WspadOddObstacle", ego_vehicles, config, world, debug_mode,
                                               criteria_enable=criteria_enable)

    def _initialize_actors(self, config):
        wp = self._map.get_waypoint(self._block_location)
        if wp is None or wp.is_junction:
            raise ValueError("WSPAD S6: block location not on a driving lane outside junctions")
        t = wp.transform
        right = t.get_right_vector()
        n = len(self._models)
        offsets = [0.0] if n == 1 else [-0.25 * wp.lane_width, 0.25 * wp.lane_width]
        spawned = []
        try:
            for model, off in zip(self._models, offsets):
                loc = t.location + carla.Location(x=right.x * off, y=right.y * off, z=0.05)
                actor = CarlaDataProvider.request_new_actor(model, carla.Transform(loc, t.rotation))
                if actor is None:
                    raise ValueError("WSPAD S6: could not spawn %s" % model)
                actor.set_simulate_physics(False)
                spawned.append(actor)
        except Exception:
            _destroy(spawned)
            raise
        self.other_actors.extend(spawned)
        print("WSPAD S6: %s in lane %d at (%.1f, %.1f), removed %.0f s after the ego arrives"
              % ("+".join(self._models), wp.lane_id, t.location.x, t.location.y, self._wait), flush=True)
        _register_for_expert(self, config, spawned[0])

    def _create_behavior(self):
        ego = self.ego_vehicles[0]
        arrived = py_trees.composites.Parallel("EgoAtObstacle", policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)
        arrived.add_child(InTriggerDistanceToLocation(ego, self._block_location, 12.0))
        stopped = py_trees.composites.Sequence("EgoStoppedBeforeObstacle")
        stopped.add_child(InTriggerDistanceToLocation(ego, self._block_location, 60.0))
        stopped.add_child(StandStill(ego, name="StandStill", duration=2.0))
        arrived.add_child(stopped)
        seq = py_trees.composites.Sequence("WspadOddObstacle")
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


class WspadCutInBrake(BasicScenario):
    """S7: a car from the adjacent lane cuts in close ahead of the ego and brakes at full force."""

    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False, criteria_enable=True,
                 timeout=180):
        self._world = world
        self._map = CarlaDataProvider.get_map()
        self._lead_location = _location(config, 'lead')
        self._lead_yaw = _param(config, 'lead_yaw', float)
        self._speed = _param(config, 'lead_speed', float)
        self._cut_dist = _param(config, 'cut_dist', float)
        self._cut_len = _param(config, 'cut_len', float)
        self._direction = _param(config, 'cut_direction', str)
        self._model = _param(config, 'lead_model', str)
        self.timeout = timeout
        super(WspadCutInBrake, self).__init__("WspadCutInBrake", ego_vehicles, config, world, debug_mode,
                                              criteria_enable=criteria_enable)

    def _initialize_actors(self, config):
        t = carla.Transform(self._lead_location + carla.Location(z=0.2), carla.Rotation(yaw=self._lead_yaw))
        lead = CarlaDataProvider.request_new_actor(self._model, t)
        if lead is None:
            raise ValueError("WSPAD S7: could not spawn the cut-in car")
        self.other_actors.append(lead)
        print("WSPAD S7: %s at (%.1f, %.1f), %.0f m/s, cuts %s within %.0f m over %.0f m"
              % (self._model, t.location.x, t.location.y, self._speed, self._direction, self._cut_dist, self._cut_len),
              flush=True)
        _register_for_expert(self, config, lead)

    def _create_behavior(self):
        lead, ego = self.other_actors[0], self.ego_vehicles[0]
        approach = py_trees.composites.Parallel("LeadDrives", policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)
        approach.add_child(WaypointFollower(lead, self._speed))
        approach.add_child(InTriggerDistanceToVehicle(lead, ego, distance=self._cut_dist, name="EgoClose"))
        cut = py_trees.composites.Parallel("CutIn", policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)
        cut.add_child(LaneChange(lead, speed=self._speed, direction=self._direction, distance_same_lane=1,
                                 distance_other_lane=2, distance_lane_change=self._cut_len))
        cut.add_child(DriveDistance(lead, 1 + 2 + self._cut_len + 1))
        seq = py_trees.composites.Sequence("WspadCutInBrake")
        seq.add_child(InTriggerDistanceToVehicle(lead, ego, distance=40.0, name="EgoNear"))
        seq.add_child(approach)
        seq.add_child(cut)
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
