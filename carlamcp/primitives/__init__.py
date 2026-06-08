"""Validated behavioral primitives for CarlaMCP scenarios.

Each primitive is a Pydantic model whose fields carry LLM-facing descriptions
and range constraints. The LLM selects and parameterises these primitives; it
never writes raw ScenarioRunner code. Importing from this package gives access
to every primitive and the composing :class:`ScenarioManifest`.
"""

from __future__ import annotations

from .cut_in import CutInManeuver
from .pedestrian import PedestrianCross
from .weather import WeatherOverlay
from .manifest import ScenarioManifest

__all__ = [
    "CutInManeuver",
    "PedestrianCross",
    "WeatherOverlay",
    "ScenarioManifest",
]
