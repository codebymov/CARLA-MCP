"""CarlaMCP — natural language to executable CARLA driving scenarios.

CarlaMCP is an MCP (Model Context Protocol) server that lets a language model
generate and run safety-critical driving scenarios in the CARLA simulator. The
package is organised in layers:

* :mod:`carlamcp.primitives` — validated Pydantic scenario primitives.
* :mod:`carlamcp.executors` — translation of primitives into CARLA API calls.
* :mod:`carlamcp.world` / :mod:`carlamcp.carla_client` — session helpers.
* :mod:`carlamcp.storage` — save/replay of scenario specs.
* :mod:`carlamcp.server` — the MCP server exposing tools to the model.

Example:
    Run the MCP server::

        $ python -m carlamcp.server
"""

from __future__ import annotations

from .primitives import (
    CutInManeuver,
    PedestrianCross,
    WeatherOverlay,
    ScenarioManifest,
)
from .enums import CARLAMap, Side, WeatherCondition
from .results import ScenarioResult

__version__ = "0.1.0"

__all__ = [
    "CutInManeuver",
    "PedestrianCross",
    "WeatherOverlay",
    "ScenarioManifest",
    "CARLAMap",
    "Side",
    "WeatherCondition",
    "ScenarioResult",
    "__version__",
]
