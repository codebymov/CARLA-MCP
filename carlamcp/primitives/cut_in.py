"""The CutInManeuver behavioral primitive.

An NPC vehicle drives alongside the ego and aggressively changes lane into the
ego's path. In the SceneForge taxonomy this mirrors IROSA's *SpeedModulation*:
temporal control of an agent with bounded parameters.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from ..enums import CARLAMap, Side


class CutInManeuver(BaseModel):
    """An NPC vehicle drives alongside the ego and cuts into its lane.

    Tool description for LLM:
        Use this when the user specifies a vehicle cutting in, merging
        aggressively, or forcing the ego to brake. Parameterize ``speed_kmh``
        from explicit values or context (e.g. 'highway speed' -> ~110),
        ``ttc_s`` from urgency language ('sudden' -> 0.8, 'close' -> 1.5,
        'moderate' -> 2.5), and ``side`` from spatial references.

    Attributes:
        speed_kmh (float): NPC speed at the moment of cut-in, in km/h (30-150).
        ttc_s (float): Time-to-collision at the start of the lane change, in
            seconds (0.5-5.0). Lower is more aggressive.
        side (Side): Which side the NPC cuts in from, relative to the ego.
        ego_speed_kmh (float): Ego cruise speed during the scenario, in km/h.
        npc_vehicle_type (str): CARLA blueprint id of the NPC vehicle.
        map (CARLAMap): Map to run the scenario on. Town04 has a motorway.
    """

    speed_kmh: float = Field(
        ...,
        ge=30.0,
        le=150.0,
        description=(
            "Speed of the NPC vehicle at the moment of cut-in, in km/h. "
            "Typical highway range 80-130, urban 30-60."
        ),
    )
    ttc_s: float = Field(
        ...,
        ge=0.5,
        le=5.0,
        description=(
            "Time-to-collision between NPC and ego at the moment the NPC "
            "begins the lane change, in seconds. Lower = more aggressive."
        ),
    )
    side: Side = Field(
        ...,
        description="Which side the NPC cuts in from, relative to the ego vehicle.",
    )
    ego_speed_kmh: float = Field(
        default=80.0,
        ge=20.0,
        le=150.0,
        description="Ego vehicle cruise speed during the scenario, in km/h.",
    )
    npc_vehicle_type: str = Field(
        default="vehicle.tesla.model3",
        description=(
            "CARLA blueprint ID of the NPC vehicle. Defaults to a mid-size sedan."
        ),
    )
    map: CARLAMap = Field(
        default=CARLAMap.TOWN04,
        description="CARLA map to run the scenario on. Town04 has a motorway.",
    )

    @model_validator(mode="after")
    def ttc_plausible_given_speed(self) -> "CutInManeuver":
        """Reject physically impossible speed/TTC combinations.

        At very high relative speeds and very low TTC the NPC would need to
        teleport into the gap, so such scenarios are flagged early.

        Returns:
            CutInManeuver: The validated model.

        Raises:
            ValueError: If ``ttc_s`` is below the minimum safe value for the
                given speed delta.
        """
        relative_speed = abs(self.speed_kmh - self.ego_speed_kmh) / 3.6  # m/s
        min_safe_ttc = 0.3 if relative_speed < 5 else 0.5
        if self.ttc_s < min_safe_ttc:
            raise ValueError(
                f"ttc_s={self.ttc_s} is too low for the given speed delta "
                f"({relative_speed:.1f} m/s). Minimum: {min_safe_ttc}s."
            )
        return self
