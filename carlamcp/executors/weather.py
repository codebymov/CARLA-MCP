"""Executor for the :class:`WeatherOverlay` primitive.

Applies a weather/lighting preset to the world. No actors are spawned, so this
executor is the cheapest primitive and is always run first in a manifest.
"""

from __future__ import annotations

import logging

from ..carla_client import carla
from ..primitives import WeatherOverlay

logger = logging.getLogger(__name__)


def execute_weather(
    world: "carla.World",
    params: WeatherOverlay,
) -> tuple[bool, str, list[int]]:
    """Apply a weather overlay to the world.

    Args:
        world (carla.World): The world to apply weather to.
        params (WeatherOverlay): Validated weather parameters.

    Returns:
        tuple[bool, str, list[int]]: ``(success, message, spawned_actor_ids)``.
        The id list is always empty since weather spawns no actors.
    """
    weather = carla.WeatherParameters(**params.to_carla_weather_params())
    world.set_weather(weather)
    logger.info(
        "Weather applied: %s intensity=%s", params.condition.value, params.intensity
    )
    return (
        True,
        f"Weather set to {params.condition.value} (intensity={params.intensity})",
        [],
    )
