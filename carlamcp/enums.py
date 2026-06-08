"""Shared enumerations for CarlaMCP primitives.

These string-valued enums are the controlled vocabulary that the LLM selects
from when parameterising a scenario. Keeping them in a single module lets both
the Pydantic primitives and the CARLA executors import them without creating a
dependency cycle.
"""

from __future__ import annotations

from enum import Enum


class CARLAMap(str, Enum):
    """CARLA towns supported by CarlaMCP.

    Each member's value is the exact map name expected by
    ``carla.World.load_world`` / reported by ``carla.Map.name``.
    """

    TOWN01 = "Town01"
    TOWN02 = "Town02"
    TOWN03 = "Town03"
    TOWN04 = "Town04"
    TOWN05 = "Town05"
    TOWN10HD = "Town10HD"


class Side(str, Enum):
    """The side of the ego vehicle a manoeuvre originates from."""

    LEFT = "left"
    RIGHT = "right"


class WeatherCondition(str, Enum):
    """Weather and lighting presets that can be applied to the world.

    ``RAIN_NIGHT`` is a compound preset combining precipitation with a
    night-time sun altitude for a maximally adverse scenario.
    """

    CLEAR = "clear"
    RAIN = "rain"
    FOG = "fog"
    NIGHT = "night"
    RAIN_NIGHT = "rain_night"
