"""MCP server exposing CARLA scenario tools to a language model.

This module wires the validated primitives and the executor layer into a
:class:`FastMCP` server. Each ``@mcp.tool()`` function is a capability the model
can call; the flat parameter style (rather than nested JSON) keeps tool calls
reliable. Run it with ``python -m carlamcp.server``.

Example:
    Wire into Claude Desktop (``claude_desktop_config.json``)::

        {
          "mcpServers": {
            "carlamcp": {
              "command": "python",
              "args": ["-m", "carlamcp.server"]
            }
          }
        }
"""

from __future__ import annotations

import json
import logging
from typing import Optional

from mcp.server.fastmcp import FastMCP

from .carla_client import CARLA_AVAILABLE, get_client
from .enums import CARLAMap, Side, WeatherCondition
from .executors import execute_manifest
from .primitives import (
    CutInManeuver,
    PedestrianCross,
    ScenarioManifest,
    WeatherOverlay,
)
from .storage import load_manifest, save_manifest

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("carlamcp")

mcp = FastMCP(
    "CarlaMCP",
    instructions=(
        "You are connected to CarlaMCP, a tool for generating and executing "
        "safety-critical driving scenarios in the CARLA simulator. "
        "Always validate parameters before running scenarios. "
        "Use run_scenario for compound scenarios, or individual tools for "
        "single primitives. Use get_status to check if CARLA is reachable "
        "before running scenarios."
    ),
)


@mcp.tool()
def get_status() -> dict:
    """Check whether the CARLA server is reachable and return version info.

    Always call this first before running scenarios.

    Returns:
        dict: ``carla_available``/``ready`` flags plus version info or an error
        hint describing how to start the simulator.
    """
    if not CARLA_AVAILABLE:
        return {
            "carla_available": False,
            "error": "carla Python package not installed. Run: pip install carla==0.9.15",
        }
    try:
        client = get_client()
        return {
            "carla_available": True,
            "server_version": client.get_server_version(),
            "client_version": client.get_client_version(),
            "ready": True,
        }
    except RuntimeError as exc:
        return {
            "carla_available": True,
            "ready": False,
            "error": str(exc),
            "hint": "Start CARLA: ~/carla/CarlaUE4.sh -RenderOffScreen -quality-level=Low",
        }


@mcp.tool()
def list_maps() -> dict:
    """List the CARLA maps supported by CarlaMCP.

    Returns:
        dict: A ``maps`` mapping of map name to a short description of its
        characteristics.
    """
    return {
        "maps": {
            "Town01": "Small town, 4-lane roads, good for pedestrian scenarios",
            "Town02": "Small town, simpler layout, low traffic",
            "Town03": "Urban, intersections, kerbs — best for pedestrian scenarios",
            "Town04": "Motorway + town hybrid — best for cut-in/highway scenarios",
            "Town05": "Large grid layout, multi-lane — good for lane change testing",
            "Town10HD": "High-detail urban, diverse architecture",
        }
    }


def _build_manifest(
    nl_prompt: str,
    cut_in_speed_kmh: Optional[float],
    cut_in_ttc_s: Optional[float],
    cut_in_side: Optional[str],
    cut_in_ego_speed_kmh: float,
    cut_in_map: str,
    pedestrian_gap_s: Optional[float],
    pedestrian_distance_m: Optional[float],
    pedestrian_occluded: bool,
    weather_condition: Optional[str],
    weather_intensity: Optional[float],
) -> ScenarioManifest:
    """Build a validated manifest from flat tool parameters.

    Args:
        nl_prompt (str): The original natural-language prompt.
        cut_in_speed_kmh (Optional[float]): NPC cut-in speed; presence enables
            the cut-in primitive.
        cut_in_ttc_s (Optional[float]): Cut-in time-to-collision (required with
            ``cut_in_speed_kmh``).
        cut_in_side (Optional[str]): ``"left"`` or ``"right"`` (required with
            ``cut_in_speed_kmh``).
        cut_in_ego_speed_kmh (float): Ego speed for the cut-in.
        cut_in_map (str): Map name for the cut-in.
        pedestrian_gap_s (Optional[float]): Gap acceptance; presence enables the
            pedestrian primitive.
        pedestrian_distance_m (Optional[float]): Crossing distance (required with
            ``pedestrian_gap_s``).
        pedestrian_occluded (bool): Whether a parked car occludes the pedestrian.
        weather_condition (Optional[str]): Weather preset; presence enables the
            weather overlay.
        weather_intensity (Optional[float]): Weather intensity (required with
            ``weather_condition``).

    Returns:
        ScenarioManifest: The validated manifest.

    Raises:
        ValueError: If a primitive is partially specified or a value is out of
            range.
    """
    cut_in = None
    pedestrian = None
    weather = None

    if cut_in_speed_kmh is not None:
        if cut_in_ttc_s is None or cut_in_side is None:
            raise ValueError("cut_in requires cut_in_ttc_s and cut_in_side")
        cut_in = CutInManeuver(
            speed_kmh=cut_in_speed_kmh,
            ttc_s=cut_in_ttc_s,
            side=Side(cut_in_side),
            ego_speed_kmh=cut_in_ego_speed_kmh,
            map=CARLAMap(cut_in_map),
        )

    if pedestrian_gap_s is not None:
        if pedestrian_distance_m is None:
            raise ValueError("pedestrian requires pedestrian_distance_m")
        pedestrian = PedestrianCross(
            gap_acceptance_s=pedestrian_gap_s,
            crossing_distance_m=pedestrian_distance_m,
            occluded=pedestrian_occluded,
        )

    if weather_condition is not None:
        if weather_intensity is None:
            raise ValueError("weather requires weather_intensity (0.0-1.0)")
        weather = WeatherOverlay(
            condition=WeatherCondition(weather_condition),
            intensity=weather_intensity,
        )

    return ScenarioManifest(
        nl_prompt=nl_prompt,
        cut_in=cut_in,
        pedestrian=pedestrian,
        weather=weather,
    )


@mcp.tool()
def run_scenario(
    nl_prompt: str,
    cut_in_speed_kmh: Optional[float] = None,
    cut_in_ttc_s: Optional[float] = None,
    cut_in_side: Optional[str] = None,
    cut_in_ego_speed_kmh: float = 80.0,
    cut_in_map: str = "Town04",
    pedestrian_gap_s: Optional[float] = None,
    pedestrian_distance_m: Optional[float] = None,
    pedestrian_occluded: bool = False,
    weather_condition: Optional[str] = None,
    weather_intensity: Optional[float] = None,
    save_as: Optional[str] = None,
) -> dict:
    """Generate and execute a CARLA scenario from natural language.

    Builds a validated :class:`ScenarioManifest` from flat parameters and runs
    it. At least one of the ``cut_in_*``, ``pedestrian_*``, or ``weather_*``
    groups must be provided. Optionally persists the validated spec for replay.

    Args:
        nl_prompt (str): The natural-language description of the scenario.
        cut_in_speed_kmh (Optional[float]): See :func:`_build_manifest`.
        cut_in_ttc_s (Optional[float]): See :func:`_build_manifest`.
        cut_in_side (Optional[str]): See :func:`_build_manifest`.
        cut_in_ego_speed_kmh (float): See :func:`_build_manifest`.
        cut_in_map (str): See :func:`_build_manifest`.
        pedestrian_gap_s (Optional[float]): See :func:`_build_manifest`.
        pedestrian_distance_m (Optional[float]): See :func:`_build_manifest`.
        pedestrian_occluded (bool): See :func:`_build_manifest`.
        weather_condition (Optional[str]): See :func:`_build_manifest`.
        weather_intensity (Optional[float]): See :func:`_build_manifest`.
        save_as (Optional[str]): If given, save the validated spec under this
            name for later replay.

    Returns:
        dict: The execution result, or an ``error``/``hint`` payload if
        validation failed.

    Examples:
        Aggressive cut-in from the right at 120 km/h::

            run_scenario("...", cut_in_speed_kmh=120, cut_in_ttc_s=1.2,
                         cut_in_side="right")

        Occluded pedestrian crossing 30 m ahead::

            run_scenario("...", pedestrian_gap_s=1.5, pedestrian_distance_m=30,
                         pedestrian_occluded=True)
    """
    try:
        manifest = _build_manifest(
            nl_prompt,
            cut_in_speed_kmh,
            cut_in_ttc_s,
            cut_in_side,
            cut_in_ego_speed_kmh,
            cut_in_map,
            pedestrian_gap_s,
            pedestrian_distance_m,
            pedestrian_occluded,
            weather_condition,
            weather_intensity,
        )
    except ValueError as exc:
        return {
            "error": f"Parameter validation failed: {exc}",
            "hint": "Check parameter ranges: speed 30-150km/h, ttc 0.5-5s, intensity 0.0-1.0",
        }

    saved_to = None
    if save_as:
        saved_to = str(save_manifest(manifest, save_as))

    logger.info("Executing manifest: %s", manifest.nl_prompt)
    result = execute_manifest(manifest)
    if saved_to:
        result["saved_to"] = saved_to
    logger.info("Result: %s", result)
    return result


@mcp.tool()
def set_weather(condition: str, intensity: float) -> dict:
    """Apply a weather condition to the world without spawning agents.

    Args:
        condition (str): One of ``clear``, ``rain``, ``fog``, ``night``,
            ``rain_night``.
        intensity (float): Severity from 0.0 (minimal) to 1.0 (maximum).

    Returns:
        dict: The execution result.
    """
    return run_scenario(
        nl_prompt=f"Set weather to {condition} at intensity {intensity}",
        weather_condition=condition,
        weather_intensity=intensity,
    )


@mcp.tool()
def validate_scenario(manifest_json: str) -> dict:
    """Validate a scenario manifest JSON without executing it.

    Args:
        manifest_json (str): JSON string of a :class:`ScenarioManifest`.

    Returns:
        dict: ``{"valid": True, "manifest": ..., "primitives": [...]}`` on
        success, or ``{"valid": False, "error": ...}`` on failure.
    """
    try:
        data = json.loads(manifest_json)
        manifest = ScenarioManifest(**data)
        return {
            "valid": True,
            "manifest": manifest.model_dump(),
            "primitives": [
                name
                for name in ("cut_in", "pedestrian", "weather")
                if getattr(manifest, name) is not None
            ],
        }
    except (json.JSONDecodeError, ValueError) as exc:
        return {"valid": False, "error": str(exc)}


@mcp.tool()
def save_scenario(manifest_json: str, name: str) -> dict:
    """Validate and persist a scenario manifest for later replay.

    Args:
        manifest_json (str): JSON string of a :class:`ScenarioManifest`.
        name (str): Short name to save under (stored as ``scenarios/<name>.json``).

    Returns:
        dict: ``{"saved": True, "path": ...}`` on success, or
        ``{"saved": False, "error": ...}`` if validation failed.
    """
    try:
        data = json.loads(manifest_json)
        manifest = ScenarioManifest(**data)
    except (json.JSONDecodeError, ValueError) as exc:
        return {"saved": False, "error": str(exc)}
    path = save_manifest(manifest, name)
    return {"saved": True, "path": str(path)}


@mcp.tool()
def replay_scenario(path: str) -> dict:
    """Load a previously saved scenario spec and execute it.

    Args:
        path (str): Saved scenario name or path (e.g. ``"demo"`` or
            ``"scenarios/demo.json"``).

    Returns:
        dict: The execution result, or ``{"error": ...}`` if the spec could not
        be loaded.
    """
    try:
        manifest = load_manifest(path)
    except (OSError, ValueError) as exc:
        return {"error": f"Could not load scenario '{path}': {exc}"}
    logger.info("Replaying scenario from %s", path)
    return execute_manifest(manifest)


def main() -> None:
    """Start the CarlaMCP MCP server (console-script entry point)."""
    logger.info("Starting CarlaMCP server...")
    logger.info(
        "Make sure CARLA is running: "
        "~/carla/CarlaUE4.sh -RenderOffScreen -quality-level=Low"
    )
    mcp.run()


if __name__ == "__main__":
    main()
