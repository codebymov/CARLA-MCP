"""Executor for the :class:`PedestrianCross` primitive.

Spawns a pedestrian (optionally behind an occluding parked car) at a configured
distance ahead of the ego and walks it across the road using an AI walker
controller.
"""

from __future__ import annotations

import time
import random
import logging

from ..carla_client import carla
from ..config import (
    OCCLUDER_OFFSET_M,
    PED_CROSS_SPAN_M,
    PED_KERB_OFFSET_M,
    SPAWN_HEIGHT_M,
)
from ..primitives import PedestrianCross
from ..world import find_ego

logger = logging.getLogger(__name__)

# Fraction of the accepted gap actually waited before stepping off; a full gap
# would stall the scenario for too long.
_GAP_WAIT_SCALE = 0.3


def execute_pedestrian(
    world: "carla.World",
    params: PedestrianCross,
) -> tuple[bool, str, list[int]]:
    """Spawn a pedestrian that crosses the road ahead of the ego.

    Requires an ego vehicle to already exist (run a cut-in scenario first, or
    spawn a vehicle tagged ``role_name='hero'``), since the crossing point is
    measured relative to the ego.

    Args:
        world (carla.World): The world to spawn into.
        params (PedestrianCross): Validated pedestrian parameters.

    Returns:
        tuple[bool, str, list[int]]: ``(success, message, spawned_actor_ids)``.
        Includes the optional occluder vehicle and the walker's AI controller.
    """
    blueprint_lib = world.get_blueprint_library()
    spawned_ids: list[int] = []

    ego = find_ego(world)
    if ego is None:
        return (
            False,
            "No ego vehicle found — spawn a cut-in scenario first or set "
            "role_name=hero",
            [],
        )

    ego_transform = ego.get_transform()
    fwd = ego_transform.get_forward_vector()

    # Position the pedestrian ahead of the ego, starting on the kerb.
    spawn_location = carla.Location(
        x=ego_transform.location.x + fwd.x * params.crossing_distance_m,
        y=ego_transform.location.y + fwd.y * params.crossing_distance_m + PED_KERB_OFFSET_M,
        z=ego_transform.location.z + SPAWN_HEIGHT_M,
    )

    if params.occluded:
        spawned_ids.extend(_spawn_occluder(world, blueprint_lib, spawn_location, ego_transform))

    ped_bps = blueprint_lib.filter("walker.pedestrian.*")
    if not ped_bps:
        return False, "No pedestrian blueprints found", spawned_ids

    ped_bp = random.choice(ped_bps)
    ped_spawn = carla.Transform(spawn_location, ego_transform.rotation)
    ped = world.try_spawn_actor(ped_bp, ped_spawn)
    if ped is None:
        return False, "Failed to spawn pedestrian", spawned_ids
    spawned_ids.append(ped.id)

    _drive_pedestrian_across(world, blueprint_lib, ped, spawn_location, params, spawned_ids)

    # Respect gap acceptance, scaled so the scenario does not stall.
    time.sleep(params.gap_acceptance_s * _GAP_WAIT_SCALE)

    logger.info(
        "Pedestrian spawned id=%s, distance=%sm, occluded=%s",
        ped.id,
        params.crossing_distance_m,
        params.occluded,
    )
    return True, f"Pedestrian spawned (id={ped.id})", spawned_ids


def _spawn_occluder(
    world: "carla.World",
    blueprint_lib: "carla.BlueprintLibrary",
    spawn_location: "carla.Location",
    ego_transform: "carla.Transform",
) -> list[int]:
    """Spawn a parked car that occludes the pedestrian, if possible.

    Args:
        world (carla.World): The world to spawn into.
        blueprint_lib (carla.BlueprintLibrary): Source of vehicle blueprints.
        spawn_location (carla.Location): The pedestrian's spawn location.
        ego_transform (carla.Transform): The ego transform (for rotation).

    Returns:
        list[int]: The occluder's actor id, or an empty list if none was spawned.
    """
    car_bps = blueprint_lib.filter("vehicle.mercedes.coupe")
    if not car_bps:
        return []
    occ_transform = carla.Transform(
        carla.Location(
            x=spawn_location.x - OCCLUDER_OFFSET_M,
            y=spawn_location.y - OCCLUDER_OFFSET_M,
            z=spawn_location.z,
        ),
        ego_transform.rotation,
    )
    occ = world.try_spawn_actor(car_bps[0], occ_transform)
    if occ is None:
        return []
    logger.info("Occlusion vehicle spawned id=%s", occ.id)
    return [occ.id]


def _drive_pedestrian_across(
    world: "carla.World",
    blueprint_lib: "carla.BlueprintLibrary",
    pedestrian: "carla.Actor",
    spawn_location: "carla.Location",
    params: PedestrianCross,
    spawned_ids: list[int],
) -> None:
    """Attach an AI controller and walk the pedestrian across the road.

    Args:
        world (carla.World): The world the pedestrian belongs to.
        blueprint_lib (carla.BlueprintLibrary): Source of the controller blueprint.
        pedestrian (carla.Actor): The spawned walker actor.
        spawn_location (carla.Location): The walker's start location.
        params (PedestrianCross): Validated pedestrian parameters.
        spawned_ids (list[int]): Mutated in place to record the controller id.
    """
    controller_bp = blueprint_lib.find("controller.ai.walker")
    controller = world.try_spawn_actor(controller_bp, carla.Transform(), pedestrian)
    if controller is None:
        return
    spawned_ids.append(controller.id)
    controller.start()
    target = carla.Location(
        x=spawn_location.x,
        y=spawn_location.y - PED_CROSS_SPAN_M,  # cross to the other side
        z=spawn_location.z,
    )
    controller.go_to_location(target)
    controller.set_max_speed(params.pedestrian_speed_mps)
