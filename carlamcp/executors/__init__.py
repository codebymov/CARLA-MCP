"""CARLA execution layer for CarlaMCP.

These functions translate validated primitives into ``carla`` Python API calls.
They are the only place that touches the live simulator, and they never receive
raw LLM output — the MCP server passes them validated Pydantic models.
"""

from __future__ import annotations

from .cut_in import execute_cut_in
from .pedestrian import execute_pedestrian
from .weather import execute_weather
from .manifest import execute_manifest

__all__ = [
    "execute_cut_in",
    "execute_pedestrian",
    "execute_weather",
    "execute_manifest",
]
