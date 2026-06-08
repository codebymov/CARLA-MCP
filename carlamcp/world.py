"""World-level helpers for preparing and cleaning a CARLA session.

These functions operate on an already-connected ``carla.World`` and contain no
scenario-specific logic. They are deliberately kept separate from the
per-primitive executors so that map handling, actor cleanup, and ego discovery
can be reused and tested in isolation.
"""

from __future__ import annotations

import time
import logging

from .carla_client import carla
from .config import HERO_ROLE_NAME, SIM_DELTA_SECONDS
from .enums import CARLAMap

logger = logging.getLogger(__name__)

# Time to let the simulator settle after destroying a batch of actors.
_SETTLE_SECONDS = 0.5


def find_ego(world: "carla.World") -> "carla.Actor | None":
    """Return the ego (hero) vehicle in the world, if one exists.

    The ego is identified by its ``role_name`` attribute matching
    :data:`carlamcp.config.HERO_ROLE_NAME`.

    Args:
        world (carla.World): The world to search.

    Returns:
        carla.Actor | None: The hero vehicle, or None if no vehicle is tagged
        as the ego.
    """
    for actor in world.get_actors().filter("vehicle.*"):
        if actor.attributes.get("role_name") == HERO_ROLE_NAME:
            return actor
    return None


def clear_all_actors(world: "carla.World") -> None:
    """Destroy every dynamic actor in the world.

    Removes vehicles, walkers, and their AI controllers so that a fresh
    scenario starts from a clean slate. Individual destroy failures are logged
    and skipped rather than aborting the cleanup.

    Args:
        world (carla.World): The world to clear.
    """
    for pattern in ("vehicle.*", "walker.*", "controller.*"):
        for actor in world.get_actors().filter(pattern):
            try:
                actor.destroy()
            except RuntimeError as exc:  # actor already gone / RPC hiccup
                logger.debug("Failed to destroy actor %s: %s", actor.id, exc)
    time.sleep(_SETTLE_SECONDS)
    logger.info(
        "World cleared. Remaining actors: %d", len(list(world.get_actors()))
    )


def load_map(client: "carla.Client", map_name: CARLAMap) -> "carla.World":
    """Return the current world, cleared of dynamic actors.

    The map is intentionally **not** reloaded mid-session: calling
    ``reload_world``/``load_world`` drops all client connections and crashes the
    MCP server. Instead the current map is reused and its dynamic actors are
    cleared. A mismatch between the requested and current map is logged as a
    warning. Map switching is expected to be done once, manually, at startup.

    Args:
        client (carla.Client): A connected CARLA client.
        map_name (CARLAMap): The map the caller would like to run on.

    Returns:
        carla.World: The current world, ready for a new scenario.
    """
    world = client.get_world()
    current_map = world.get_map().name.split("/")[-1]  # e.g. "Town04"
    if current_map != map_name.value:
        logger.warning(
            "Requested map %s but current is %s. Skipping map reload to "
            "preserve connection — clearing actors instead.",
            map_name.value,
            current_map,
        )
    clear_all_actors(world)
    return world


def set_synchronous_mode(
    world: "carla.World",
    enabled: bool,
    delta_seconds: float = SIM_DELTA_SECONDS,
) -> None:
    """Toggle the world's synchronous (fixed time-step) mode.

    Args:
        world (carla.World): The world to configure.
        enabled (bool): True to enable synchronous mode, False to return to
            asynchronous (real-time) mode.
        delta_seconds (float): Fixed time step used while synchronous. Ignored
            when ``enabled`` is False. Defaults to
            :data:`carlamcp.config.SIM_DELTA_SECONDS`.
    """
    settings = world.get_settings()
    settings.synchronous_mode = enabled
    settings.fixed_delta_seconds = delta_seconds if enabled else None
    world.apply_settings(settings)


def cleanup_actors(world: "carla.World", actor_ids: list[int]) -> None:
    """Destroy a specific set of actors by id.

    Args:
        world (carla.World): The world the actors belong to.
        actor_ids (list[int]): Ids of actors to destroy. Ids that no longer
            resolve to a live actor are skipped.
    """
    for actor_id in actor_ids:
        actor = world.get_actor(actor_id)
        if actor and actor.is_alive:
            actor.destroy()
