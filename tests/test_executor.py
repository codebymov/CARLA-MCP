# -*- coding: utf-8 -*-
"""Tests for the CarlaMCP executor layer (the docstring exemplar file).

This module is the reference for how the rest of the codebase documents itself:
every test uses a Google-style docstring (per the Sphinx Napoleon spec) with a
one-line summary and, where useful, ``Args``/``Returns`` sections describing the
fixtures it consumes and the behaviour it asserts.

The whole suite runs **without a CARLA simulator**. ``conftest.py`` injects a
fake ``carla`` module (see :mod:`tests.fakes`) into ``sys.modules`` before any
``carlamcp`` import, so these tests exercise the real executor logic — spawn
geometry, velocities, ordering, error handling — entirely offline.

Example:
    Run just this file::

        $ pytest tests/test_executor.py -v
"""

from __future__ import annotations

import pytest

from carlamcp.config import LANE_OFFSET_M, NPC_BEHIND_M, SIM_TICKS
from carlamcp.enums import CARLAMap, Side, WeatherCondition
from carlamcp.executors import execute_cut_in, execute_pedestrian, execute_weather
from carlamcp.executors import manifest as manifest_module
from carlamcp.executors.manifest import execute_manifest
from carlamcp.primitives import (
    CutInManeuver,
    PedestrianCross,
    ScenarioManifest,
    WeatherOverlay,
)
from carlamcp.results import ScenarioResult
from carlamcp.world import clear_all_actors, find_ego, load_map
from tests import fakes


# ---- world helpers --------------------------------------------------------

def test_find_ego_returns_hero(world, ego):
    """find_ego returns the vehicle tagged with role_name='hero'.

    Args:
        world (fakes.World): Empty test world fixture.
        ego (fakes.Actor): A hero vehicle spawned into ``world``.
    """
    assert find_ego(world) is ego


def test_find_ego_returns_none_when_absent(world):
    """find_ego returns None when no hero vehicle has been spawned."""
    assert find_ego(world) is None


def test_load_map_clears_dynamic_actors(client, world):
    """load_map clears pre-existing dynamic actors and returns the world.

    Args:
        client (fakes.Client): Client bound to ``world``.
        world (fakes.World): World seeded with a stray vehicle.
    """
    bp = world.get_blueprint_library().find("vehicle.tesla.model3")
    world.try_spawn_actor(bp, fakes.Transform())
    assert len(world.get_actors()) == 1

    returned = load_map(client, CARLAMap.TOWN04)

    assert returned is world
    assert len(world.get_actors()) == 0


def test_clear_all_actors_survives_destroy_errors(world):
    """clear_all_actors keeps going when an individual destroy raises.

    Args:
        world (fakes.World): World containing an actor whose destroy fails.
    """
    bp = world.get_blueprint_library().find("vehicle.tesla.model3")
    actor = world.try_spawn_actor(bp, fakes.Transform())

    def _raise():
        raise RuntimeError("already destroyed")

    actor.destroy = _raise  # simulate an RPC failure on destroy

    clear_all_actors(world)  # must not propagate the RuntimeError


# ---- weather --------------------------------------------------------------

def test_execute_weather_applies_correct_params(world):
    """execute_weather pushes the derived parameters onto the world.

    Args:
        world (fakes.World): Test world fixture.
    """
    overlay = WeatherOverlay(condition=WeatherCondition.RAIN, intensity=1.0)

    ok, message, ids = execute_weather(world, overlay)

    assert ok is True
    assert ids == []
    assert world.weather.params["precipitation"] == pytest.approx(100.0)
    assert "rain" in message


# ---- cut-in ---------------------------------------------------------------

def test_execute_cut_in_spawns_ego_when_missing(client, world):
    """execute_cut_in spawns a hero ego on autopilot when none exists.

    Args:
        client (fakes.Client): Client bound to ``world``.
        world (fakes.World): Empty test world fixture.
    """
    params = CutInManeuver(speed_kmh=100.0, ttc_s=1.5, side=Side.RIGHT)

    ok, _, ids = execute_cut_in(client, world, params)

    assert ok is True
    ego = find_ego(world)
    assert ego is not None
    assert ego.autopilot is True
    assert ego.id in ids


def test_execute_cut_in_spawns_npc_behind_and_beside_ego(client, world):
    """The NPC spawns one lane over and NPC_BEHIND_M behind the ego.

    Also verifies the NPC's target velocity matches the requested speed and
    that a lane change is forced toward the requested side.

    Args:
        client (fakes.Client): Client bound to ``world`` (provides the TM).
        world (fakes.World): Empty test world fixture.
    """
    params = CutInManeuver(speed_kmh=108.0, ttc_s=1.2, side=Side.RIGHT)

    ok, _, ids = execute_cut_in(client, world, params)

    assert ok is True
    npc = world.get_actor(ids[-1])
    transform = npc.get_transform()
    assert transform.location.x == pytest.approx(-NPC_BEHIND_M)
    assert transform.location.y == pytest.approx(LANE_OFFSET_M)  # RIGHT
    assert npc.target_velocity.x == pytest.approx(108.0 / 3.6)

    tm = client.get_trafficmanager()
    assert tm.lane_changes[-1] == (npc.id, False)  # RIGHT -> not to_left


def test_execute_cut_in_left_side_uses_negative_offset(client, world):
    """A left-side cut-in mirrors the lateral offset and lane-change flag.

    Args:
        client (fakes.Client): Client bound to ``world``.
        world (fakes.World): Empty test world fixture.
    """
    params = CutInManeuver(speed_kmh=90.0, ttc_s=2.0, side=Side.LEFT)

    _, _, ids = execute_cut_in(client, world, params)

    npc = world.get_actor(ids[-1])
    assert npc.get_transform().location.y == pytest.approx(-LANE_OFFSET_M)
    assert client.get_trafficmanager().lane_changes[-1] == (npc.id, True)


# ---- pedestrian -----------------------------------------------------------

def test_execute_pedestrian_requires_ego(world):
    """execute_pedestrian fails clearly when there is no ego to anchor to.

    Args:
        world (fakes.World): Empty test world fixture (no ego).
    """
    params = PedestrianCross(gap_acceptance_s=2.0, crossing_distance_m=30.0)

    ok, message, ids = execute_pedestrian(world, params)

    assert ok is False
    assert ids == []
    assert "ego" in message.lower()


def test_execute_pedestrian_spawns_walker_and_controller(world, ego):
    """A pedestrian and its AI controller are spawned and driven across.

    Args:
        world (fakes.World): Test world fixture.
        ego (fakes.Actor): Hero vehicle the crossing is measured against.
    """
    params = PedestrianCross(gap_acceptance_s=2.0, crossing_distance_m=30.0)

    ok, _, ids = execute_pedestrian(world, params)

    assert ok is True
    walkers = world.get_actors().filter("walker.pedestrian.*")
    controllers = world.get_actors().filter("controller.ai.walker")
    assert len(walkers) == 1
    assert len(controllers) == 1
    assert controllers[0].controller_started is True
    assert controllers[0].max_speed == pytest.approx(params.pedestrian_speed_mps)


def test_execute_pedestrian_occluded_spawns_parked_car(world, ego):
    """Requesting occlusion spawns an extra parked vehicle.

    Args:
        world (fakes.World): Test world fixture.
        ego (fakes.Actor): Hero vehicle the crossing is measured against.
    """
    params = PedestrianCross(
        gap_acceptance_s=2.0, crossing_distance_m=30.0, occluded=True
    )

    execute_pedestrian(world, params)

    cars = world.get_actors().filter("vehicle.mercedes.coupe")
    assert len(cars) == 1


# ---- manifest -------------------------------------------------------------

@pytest.fixture
def patched_client(monkeypatch, client):
    """Point the manifest executor at the test client.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        client (fakes.Client): Client bound to the shared test world.

    Returns:
        fakes.Client: The same client the executor will now use.
    """
    monkeypatch.setattr(manifest_module, "get_client", lambda: client)
    return client


def test_execute_manifest_runs_primitives_in_order(patched_client):
    """A compound manifest runs its primitives and reports clean metrics.

    Args:
        patched_client (fakes.Client): Client wired into the executor.
    """
    manifest = ScenarioManifest(
        nl_prompt="cut-in in the rain",
        cut_in=CutInManeuver(speed_kmh=110.0, ttc_s=1.2, side=Side.RIGHT),
        weather=WeatherOverlay(condition=WeatherCondition.RAIN, intensity=0.7),
    )

    result = execute_manifest(manifest)

    assert result["success"] is True
    assert result["map_loaded"] == CARLAMap.TOWN04.value
    assert result["primitives_executed"] == ["weather", "cut_in"]
    assert result["metrics"]["ticks_run"] == SIM_TICKS
    assert result["metrics"]["collision_detected"] is False


def test_execute_manifest_detects_collisions(patched_client, world):
    """A scripted collision flips the collision metric to True.

    Args:
        patched_client (fakes.Client): Client wired into the executor.
        world (fakes.World): Shared world, told to emit one collision.
    """
    world.scripted_collisions = 1
    manifest = ScenarioManifest(
        nl_prompt="cut-in",
        cut_in=CutInManeuver(speed_kmh=110.0, ttc_s=1.2, side=Side.RIGHT),
    )

    result = execute_manifest(manifest)

    assert result["metrics"]["collision_detected"] is True
    assert result["metrics"]["collision_count"] == 1


def test_execute_manifest_dry_run_when_carla_unavailable(monkeypatch):
    """When CARLA is unavailable the manifest fails gracefully, not fatally.

    Args:
        monkeypatch: Pytest monkeypatch fixture used to simulate a missing
            simulator.
    """
    monkeypatch.setattr("carlamcp.carla_client.CARLA_AVAILABLE", False)
    manifest = ScenarioManifest(
        nl_prompt="weather only",
        weather=WeatherOverlay(condition=WeatherCondition.FOG, intensity=0.5),
    )

    result = execute_manifest(manifest)

    assert result["success"] is False
    assert result["map_loaded"] == "unknown"
    assert "carla" in result["error"].lower()
    assert result["metrics"] == {}


# ---- result type ----------------------------------------------------------

def test_scenario_result_to_dict_roundtrip():
    """ScenarioResult.to_dict exposes every field with matching keys."""
    result = ScenarioResult(
        scenario_id="abcd1234",
        success=True,
        map_loaded="Town04",
        primitives_executed=["weather"],
        metrics={"ticks_run": 100},
    )

    payload = result.to_dict()

    assert payload == {
        "scenario_id": "abcd1234",
        "success": True,
        "map_loaded": "Town04",
        "primitives_executed": ["weather"],
        "error": None,
        "metrics": {"ticks_run": 100},
    }
