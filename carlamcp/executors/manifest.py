"""Top-level manifest executor — the entry point used by the MCP server.

Runs the primitives in a :class:`ScenarioManifest` in a fixed, safe order
(weather, then cut-in, then pedestrian), advances the simulation for a fixed
window while monitoring for collisions, and returns a serialisable
:class:`ScenarioResult`.
"""

from __future__ import annotations

import uuid
import logging
from contextlib import contextmanager
from typing import Iterator, Optional

from ..carla_client import carla, get_client
from ..config import SIM_TICKS
from ..enums import CARLAMap
from ..primitives import ScenarioManifest
from ..results import ScenarioResult
from ..world import find_ego, load_map, set_synchronous_mode
from .cut_in import execute_cut_in
from .pedestrian import execute_pedestrian
from .weather import execute_weather

logger = logging.getLogger(__name__)


def _target_map(manifest: ScenarioManifest) -> CARLAMap:
    """Pick the map to run on, preferring the cut-in then pedestrian map.

    Args:
        manifest (ScenarioManifest): The manifest being executed.

    Returns:
        CARLAMap: The chosen map, defaulting to ``Town03``.
    """
    if manifest.cut_in:
        return manifest.cut_in.map
    if manifest.pedestrian:
        return manifest.pedestrian.map
    return CARLAMap.TOWN03


@contextmanager
def _collision_monitor(world: "carla.World") -> Iterator[list]:
    """Attach a collision sensor to the ego for the duration of the block.

    Yields a list that accumulates collision events. If no ego is present the
    list simply stays empty. The sensor is always stopped and destroyed on exit.

    Args:
        world (carla.World): The world whose ego should be monitored.

    Yields:
        list: Collision events recorded while the context is active.
    """
    events: list = []
    ego = find_ego(world)
    sensor = None
    if ego is not None:
        bp = world.get_blueprint_library().find("sensor.other.collision")
        sensor = world.spawn_actor(bp, carla.Transform(), attach_to=ego)
        sensor.listen(events.append)
    try:
        yield events
    finally:
        if sensor is not None:
            sensor.stop()
            sensor.destroy()


def execute_manifest(manifest: ScenarioManifest) -> dict:
    """Execute every primitive in a manifest and report the outcome.

    Primitives run in a deterministic order so that world-level effects are in
    place before agents are spawned:

    1. weather (world-level, no actors)
    2. cut_in
    3. pedestrian

    The simulation is then advanced for :data:`carlamcp.config.SIM_TICKS` ticks
    in synchronous mode while a collision sensor watches the ego.

    Args:
        manifest (ScenarioManifest): The validated manifest to execute.

    Returns:
        dict: A :meth:`ScenarioResult.to_dict` payload describing the run.
    """
    scenario_id = str(uuid.uuid4())[:8]
    executed: list[str] = []
    all_actor_ids: list[int] = []
    error: Optional[str] = None
    map_name = "unknown"
    metrics: dict = {}

    try:
        client = get_client()
        target = _target_map(manifest)
        world = load_map(client, target)
        map_name = target.value

        if manifest.weather:
            ok, msg, ids = execute_weather(world, manifest.weather)
            all_actor_ids.extend(ids)
            if ok:
                executed.append("weather")
            else:
                logger.warning("Weather failed: %s", msg)

        if manifest.cut_in:
            ok, msg, ids = execute_cut_in(client, world, manifest.cut_in)
            all_actor_ids.extend(ids)
            if ok:
                executed.append("cut_in")
            else:
                error = f"cut_in failed: {msg}"

        if manifest.pedestrian:
            ok, msg, ids = execute_pedestrian(world, manifest.pedestrian)
            all_actor_ids.extend(ids)
            if ok:
                executed.append("pedestrian")
            else:
                error = f"pedestrian failed: {msg}"

        # Advance the simulation while monitoring for collisions.
        set_synchronous_mode(world, True)
        with _collision_monitor(world) as collisions:
            for _ in range(SIM_TICKS):
                world.tick()
            collision_count = len(collisions)
        set_synchronous_mode(world, False)

        metrics = {
            "ticks_run": SIM_TICKS,
            "actors_spawned": len(all_actor_ids),
            "collision_detected": collision_count > 0,
            "collision_count": collision_count,
        }

    except RuntimeError as exc:
        error = str(exc)

    return ScenarioResult(
        scenario_id=scenario_id,
        success=error is None,
        map_loaded=map_name,
        primitives_executed=executed,
        error=error,
        metrics=metrics,
    ).to_dict()
