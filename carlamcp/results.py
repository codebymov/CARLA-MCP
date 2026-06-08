"""Result types returned by the CarlaMCP executor layer.

The executors never return raw CARLA objects to the MCP server (they are not
JSON-serialisable and would leak simulator handles). Instead they return a
:class:`ScenarioResult`, which carries everything the server needs to report
back to the model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ScenarioResult:
    """Outcome of executing a single scenario manifest.

    Attributes:
        scenario_id (str): Short unique identifier for this run.
        success (bool): True if the scenario executed without a fatal error.
        map_loaded (str): Name of the CARLA map the scenario ran on.
        primitives_executed (list[str]): Names of the primitives that ran, in
            execution order (e.g. ``["weather", "cut_in"]``).
        error (Optional[str]): Human-readable error message, or None on success.
        metrics (dict): Free-form metrics collected during the run, such as
            ``ticks_run``, ``actors_spawned``, and ``collision_detected``.
    """

    scenario_id: str
    success: bool
    map_loaded: str
    primitives_executed: list[str]
    error: Optional[str] = None
    metrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Return a plain ``dict`` suitable for JSON serialisation.

        Returns:
            dict: The result with the same keys as the dataclass fields.
        """
        return {
            "scenario_id": self.scenario_id,
            "success": self.success,
            "map_loaded": self.map_loaded,
            "primitives_executed": self.primitives_executed,
            "error": self.error,
            "metrics": self.metrics,
        }
