"""Pytest fixtures and the fake-``carla`` injection for the CarlaMCP suite.

The fake ``carla`` module must be installed into ``sys.modules`` **before** any
``carlamcp`` module is imported, because :mod:`carlamcp.carla_client` performs
``import carla`` at import time. This file does that injection at collection
time, then exposes fixtures that hand tests a controllable world and client.
"""

from __future__ import annotations

import sys
import time

import pytest

from tests import fakes

# Install the fake as the real `carla` before carlamcp imports it.
sys.modules.setdefault("carla", fakes.build_module())


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    """Make ``time.sleep`` a no-op so timed executors run instantly."""
    monkeypatch.setattr(time, "sleep", lambda *args, **kwargs: None)


@pytest.fixture
def world() -> fakes.World:
    """Return a fresh fake CARLA world on Town04 with one spawn point."""
    return fakes.World(map_name="Town04")


@pytest.fixture
def client(world) -> fakes.Client:
    """Return a fake client bound to the test :func:`world` fixture."""
    return fakes.Client(world=world)


@pytest.fixture
def ego(world) -> fakes.Actor:
    """Spawn and return a hero (ego) vehicle in the test world."""
    blueprint = world.get_blueprint_library().find("vehicle.tesla.model3")
    blueprint.set_attribute("role_name", "hero")
    return world.try_spawn_actor(blueprint, fakes.Transform(fakes.Location(0, 0, 0)))
