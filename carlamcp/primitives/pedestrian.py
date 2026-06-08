"""The PedestrianCross behavioral primitive.

A pedestrian steps off the kerb and crosses the road ahead of the ego. In the
SceneForge taxonomy this mirrors IROSA's *Via-point Insertion*: injecting a
spatial constraint into the scene.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from ..enums import CARLAMap


class PedestrianCross(BaseModel):
    """A pedestrian steps off the kerb and crosses the road ahead of the ego.

    Tool description for LLM:
        Use when the user mentions a pedestrian crossing, jaywalking, or someone
        stepping into the road. ``gap_acceptance_s`` controls how cautious the
        pedestrian is — low values mean they step out with little regard for
        traffic (dangerous); high values mean they wait for a generous gap
        (mild). ``crossing_distance_m`` is how far ahead of the ego's current
        position the crossing occurs.

    Attributes:
        gap_acceptance_s (float): Minimum time gap the pedestrian accepts before
            stepping out, in seconds (0.5-8.0). Low = reckless.
        crossing_distance_m (float): Distance ahead of the ego where crossing
            begins, in metres (5-80). Short = less reaction time.
        pedestrian_speed_mps (float): Walking speed in m/s. 1.2 is average.
        occluded (bool): If True, a parked vehicle hides the pedestrian until
            they enter the lane.
        ego_speed_kmh (float): Ego speed in km/h. Urban scenarios 30-60.
        map (CARLAMap): Map to run on. Town03 has urban intersections with kerbs.
    """

    gap_acceptance_s: float = Field(
        ...,
        ge=0.5,
        le=8.0,
        description=(
            "The minimum time gap (seconds) the pedestrian accepts before "
            "stepping out. Low (0.5-1.5) = reckless; high (4-8) = cautious."
        ),
    )
    crossing_distance_m: float = Field(
        ...,
        ge=5.0,
        le=80.0,
        description=(
            "Distance ahead of the ego (in metres) where the pedestrian begins "
            "crossing. Short = less reaction time for ego."
        ),
    )
    pedestrian_speed_mps: float = Field(
        default=1.2,
        ge=0.5,
        le=3.0,
        description="Pedestrian walking speed in m/s. 1.2 is average adult pace.",
    )
    occluded: bool = Field(
        default=False,
        description=(
            "If True, a parked vehicle is placed on the kerb to occlude the "
            "pedestrian until they step into the lane."
        ),
    )
    ego_speed_kmh: float = Field(
        default=50.0,
        ge=10.0,
        le=80.0,
        description="Ego vehicle speed in km/h. Urban scenarios typically 30-60.",
    )
    map: CARLAMap = Field(
        default=CARLAMap.TOWN03,
        description="CARLA map. Town03 has urban intersections with kerbs.",
    )

    @model_validator(mode="after")
    def reaction_time_feasible(self) -> "PedestrianCross":
        """Ensure the ego has a minimum potential reaction time.

        Guarantees at least 0.5s (0.3s when occluded — intentionally harder)
        between the pedestrian becoming visible and the time-to-collision.

        Returns:
            PedestrianCross: The validated model.

        Raises:
            ValueError: If the implied TTC at the crossing is below the minimum.
        """
        ego_speed_mps = self.ego_speed_kmh / 3.6
        ttc = self.crossing_distance_m / ego_speed_mps
        min_ttc = 0.5 if not self.occluded else 0.3  # occluded = harder
        if ttc < min_ttc:
            raise ValueError(
                f"TTC at crossing = {ttc:.2f}s is below minimum {min_ttc}s "
                f"for ego speed {self.ego_speed_kmh} km/h and distance "
                f"{self.crossing_distance_m}m."
            )
        return self
