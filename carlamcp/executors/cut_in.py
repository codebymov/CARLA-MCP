"""Executor for the :class:`CutInManeuver` primitive.

Translates a validated cut-in primitive into CARLA API calls: it locates (or
spawns) the ego, spawns an NPC one lane over and slightly behind, drives it at
the requested speed, and forces a lane change after the time-to-collision.
"""

from __future__ import annotations

import time
import logging

from ..carla_client import carla
from ..config import (
    DEFAULT_EGO_BLUEPRINT,
    HERO_ROLE_NAME,
    LANE_OFFSET_M,
    NPC_BEHIND_M,
    SPAWN_HEIGHT_M,
)
from ..enums import Side
from ..primitives import CutInManeuver
from ..world import find_ego

logger = logging.getLogger(__name__)


def execute_cut_in(
    client: "carla.Client",
    world: "carla.World",
    params: CutInManeuver,
) -> tuple[bool, str, list[int]]:
    """Spawn an NPC alongside the ego and trigger a lane-change cut-in.

    If no ego (``role_name='hero'``) vehicle exists yet, a Tesla Model 3 is
    spawned at the first spawn point and set to autopilot to act as the ego.

    Args:
        client (carla.Client): Connected client (needed for the traffic manager).
        world (carla.World): The world to spawn into.
        params (CutInManeuver): Validated cut-in parameters.

    Returns:
        tuple[bool, str, list[int]]: ``(success, message, spawned_actor_ids)``.
        ``spawned_actor_ids`` are returned even on partial failure so the caller
        can clean them up.
    """
    blueprint_lib = world.get_blueprint_library()
    spawn_points = world.get_map().get_spawn_points()
    spawned_ids: list[int] = []

    if not spawn_points:
        return False, "No spawn points on map", []

    ego = find_ego(world)
    if ego is None:
        ego_bp = blueprint_lib.find(DEFAULT_EGO_BLUEPRINT)
        ego_bp.set_attribute("role_name", HERO_ROLE_NAME)
        ego = world.try_spawn_actor(ego_bp, spawn_points[0])
        if ego is None:
            return False, "Failed to spawn ego vehicle", []
        spawned_ids.append(ego.id)
        ego.set_autopilot(True)
        logger.info("Spawned ego vehicle id=%s", ego.id)

    # NPC blueprint, falling back to any Tesla if the requested one is missing.
    npc_bp = blueprint_lib.find(params.npc_vehicle_type)
    if npc_bp is None:
        npc_bp = blueprint_lib.filter("vehicle.tesla.*")[0]

    # Place the NPC one lane over and slightly behind the ego.
    ego_transform = ego.get_transform()
    offset_y = -LANE_OFFSET_M if params.side == Side.LEFT else LANE_OFFSET_M
    npc_location = carla.Location(
        x=ego_transform.location.x - NPC_BEHIND_M,
        y=ego_transform.location.y + offset_y,
        z=ego_transform.location.z + SPAWN_HEIGHT_M,
    )
    npc_transform = carla.Transform(npc_location, ego_transform.rotation)
    npc = world.try_spawn_actor(npc_bp, npc_transform)
    if npc is None:
        return (
            False,
            "Failed to spawn NPC vehicle — spawn point occupied",
            spawned_ids,
        )
    spawned_ids.append(npc.id)

    # Drive the NPC forward at the requested speed.
    speed_mps = params.speed_kmh / 3.6
    fwd = ego_transform.get_forward_vector()
    npc.set_target_velocity(
        carla.Vector3D(x=fwd.x * speed_mps, y=fwd.y * speed_mps, z=0.0)
    )

    # Nudge it slightly faster than traffic, then force the lane change after
    # the time-to-collision. In a full implementation this would be tick-driven.
    tm = client.get_trafficmanager()
    tm.vehicle_percentage_speed_difference(npc, -20.0)
    time.sleep(params.ttc_s)
    tm.force_lane_change(npc, params.side == Side.LEFT)

    logger.info(
        "CutIn executed: NPC id=%s, speed=%skm/h, ttc=%ss, side=%s",
        npc.id,
        params.speed_kmh,
        params.ttc_s,
        params.side.value,
    )
    return True, f"Cut-in NPC spawned (id={npc.id})", spawned_ids
