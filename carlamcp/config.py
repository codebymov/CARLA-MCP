"""Static configuration for CarlaMCP.

This module centralises every tunable constant used across the package so that
connection details, simulation timing, and spawn geometry live in one place
rather than being scattered as magic numbers through the executors.

Attributes:
    CARLA_HOST (str): Hostname of the CARLA RPC server.
    CARLA_PORT (int): TCP port of the CARLA RPC server.
    CARLA_TIMEOUT (float): Client timeout in seconds before a call is abandoned.
    SIM_TICKS (int): Number of synchronous ticks to advance per scenario run.
    SIM_DELTA_SECONDS (float): Fixed simulation step in seconds while in
        synchronous mode. ``SIM_TICKS * SIM_DELTA_SECONDS`` is the wall-clock
        duration each scenario is simulated for.
    LANE_OFFSET_M (float): Lateral distance (metres) between adjacent lanes,
        used to place a cut-in NPC one lane over from the ego.
    NPC_BEHIND_M (float): Longitudinal distance (metres) a cut-in NPC starts
        behind the ego before accelerating into the gap.
    SPAWN_HEIGHT_M (float): Small vertical offset (metres) added to spawn
        points so actors drop onto the road rather than clip through it.
    PED_KERB_OFFSET_M (float): Lateral offset (metres) from the ego's path to
        the kerb where a crossing pedestrian first appears.
    PED_CROSS_SPAN_M (float): Lateral distance (metres) a pedestrian walks to
        reach the far side of the road.
    OCCLUDER_OFFSET_M (float): Offset (metres) used to place an optional parked
        vehicle that occludes a crossing pedestrian.
    SCENARIO_DIR (Path): Default directory for exported scenario specs.
    DEFAULT_EGO_BLUEPRINT (str): CARLA blueprint id used when no ego vehicle is
        already present in the world.
    HERO_ROLE_NAME (str): ``role_name`` attribute marking the ego vehicle.
"""

from __future__ import annotations

from pathlib import Path

# --- CARLA connection ---
CARLA_HOST: str = "localhost"
CARLA_PORT: int = 2000
CARLA_TIMEOUT: float = 10.0

# --- Simulation timing ---
SIM_TICKS: int = 100
SIM_DELTA_SECONDS: float = 0.05

# --- Spawn geometry (metres) ---
LANE_OFFSET_M: float = 3.5
NPC_BEHIND_M: float = 10.0
SPAWN_HEIGHT_M: float = 0.5
PED_KERB_OFFSET_M: float = 4.0
PED_CROSS_SPAN_M: float = 8.0
OCCLUDER_OFFSET_M: float = 2.0

# --- Actor identity ---
DEFAULT_EGO_BLUEPRINT: str = "vehicle.tesla.model3"
HERO_ROLE_NAME: str = "hero"

# --- Export layer ---
SCENARIO_DIR: Path = Path("scenarios")
