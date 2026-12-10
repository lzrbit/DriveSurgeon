#!/usr/bin/env python
# wsp-drive self-built planning-level scenario S4 "普通车抢行" (pre-registration:
# refine-logs/carla_hybrid_prereg_2026-11-15.md, section 3 and addenda; server copy $DATA_ROOT/outputs/prereg/).
#
# A REGULAR car (not an emergency vehicle, no siren lights) takes the ego vehicle's right of way at a junction.
# Version 2 (2026-11-15 15:15): instead of copying the parent's setup code, this module runs the parent's own
# _initialize_actors unchanged and only (1) swaps the emergency-vehicle request for a regular car, (2) switches the
# lights off, (3) picks a junction side that has an entry lane (right, then left) before the parent looks for it.
# So the same file works in both scenario runners used by wsp-drive:
#   - Bench2Drive's scenario_runner (TFv6 evaluation),
#   - LEAD's scenario_runner_autopilot (PDM-Lite expert), where the scenario is registered for the expert under the
#     parent's type name, so PDM-Lite handles it exactly like the standard scenario.
# Timing, speeds and trigger logic are the parent's. No Fail2Drive code, routes or assets are used.
#
# Route XML types:  WspadCarTakingPriority  (non-signalized; parent OppositeVehicleTakingPriority)
#                   WspadCarRunningRedLight (signalized; parent OppositeVehicleRunningRedLight)
# Install: symlink this file into <scenario_runner>/srunner/scenarios/ (route_scenario.py globs that folder).

from __future__ import print_function

import carla

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenarios.opposite_vehicle_taking_priority import (OppositeVehicleTakingPriority,
                                                                OppositeVehicleRunningRedLight)
from srunner.tools.scenario_helper import get_junction_topology, filter_junction_wp_direction


def _attr(bp, key):
    return bp.get_attribute(key).as_str() if bp.has_attribute(key) else ''


def _regular_car_blueprint_id():
    """A regular passenger car, chosen with the scenario runner's seeded RNG (fixed seed -> same choice)."""
    library = CarlaDataProvider._blueprint_library.filter('vehicle.*')
    cars = sorted(bp.id for bp in library
                  if _attr(bp, 'base_type') == 'car' and _attr(bp, 'special_type') != 'emergency')
    if not cars:
        raise Exception("WSPAD S4: no regular car blueprint found")
    return CarlaDataProvider._rng.choice(cars)


class _RegularCarInsteadOfEmergency(object):
    """While active, a request for an emergency vehicle spawns a regular car instead."""

    def __enter__(self):
        self._saved = CarlaDataProvider.__dict__["request_new_actor"]  # the staticmethod object itself
        original = CarlaDataProvider.request_new_actor

        def request_new_actor(model, spawn_point, *args, **kwargs):
            if kwargs.get("attribute_filter") == {"special_type": "emergency"}:
                kwargs.pop("attribute_filter")
                model = _regular_car_blueprint_id()
            return original(model, spawn_point, *args, **kwargs)

        CarlaDataProvider.request_new_actor = staticmethod(request_new_actor)
        return self

    def __exit__(self, *exc):
        CarlaDataProvider.request_new_actor = self._saved
        return False


def _choose_side_with_entry_lane(scenario, config):
    """lb1_split routes carry no <direction>; the parent defaults to "right". Keep it if that side has an entry lane,
    otherwise use "left" (fixed order), so the scenario is built instead of skipped."""
    wp = CarlaDataProvider.get_map().get_waypoint(config.trigger_points[0].location)
    while not wp.is_junction:
        nxt = wp.next(1.0)
        if not nxt:
            return  # the parent will raise its own error
        wp = nxt[0]
    entry_wps, _ = get_junction_topology(wp.get_junction())
    for side in [scenario._direction] + [s for s in ("right", "left") if s != scenario._direction]:
        if filter_junction_wp_direction(wp, entry_wps, side):
            if side != scenario._direction:
                print("WSPAD S4: no entry lane on the %s, using %s" % (scenario._direction, side))
                scenario._direction = side
            return


def _setup_with_regular_car(scenario, config, parent_initialize, parent_name):
    _choose_side_with_entry_lane(scenario, config)
    with _RegularCarInsteadOfEmergency():
        parent_initialize(scenario, config)
    for actor in scenario.other_actors:  # no siren lights on a regular car
        if actor is not None and actor.type_id.startswith('vehicle.'):
            actor.set_light_state(carla.VehicleLightState(carla.VehicleLightState.NONE))
    for registered in getattr(CarlaDataProvider, "active_scenarios", None) or []:  # expert runner only
        if getattr(registered, "scenario_id", None) == id(scenario):
            registered.name = parent_name


class WspadCarTakingPriority(OppositeVehicleTakingPriority):
    """S4, non-signalized junction: a regular car takes the ego's priority."""

    def _initialize_actors(self, config):
        _setup_with_regular_car(self, config, OppositeVehicleTakingPriority._initialize_actors,
                                "OppositeVehicleTakingPriority")


class WspadCarRunningRedLight(OppositeVehicleRunningRedLight):
    """S4, signalized junction: a regular car runs a red light into the ego's path."""

    def _initialize_actors(self, config):
        _setup_with_regular_car(self, config, OppositeVehicleRunningRedLight._initialize_actors,
                                "OppositeVehicleRunningRedLight")
