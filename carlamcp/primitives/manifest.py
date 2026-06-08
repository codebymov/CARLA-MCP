"""The ScenarioManifest — the LLM's tool-call output.

A manifest is the structured intermediate representation produced from a single
natural-language prompt. It composes one or more validated primitives that the
executor runs sequentially in CARLA. This is the SceneForge equivalent of
IROSA's tool-call manifest.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, model_validator

from .cut_in import CutInManeuver
from .pedestrian import PedestrianCross
from .weather import WeatherOverlay


class ScenarioManifest(BaseModel):
    """One or more validated primitives derived from a single NL prompt.

    Attributes:
        nl_prompt (str): The original natural-language input from the user.
        cut_in (Optional[CutInManeuver]): Cut-in primitive, if requested.
        pedestrian (Optional[PedestrianCross]): Pedestrian primitive, if
            requested.
        weather (Optional[WeatherOverlay]): Weather overlay, if requested.
    """

    nl_prompt: str = Field(
        ...,
        description="The original natural language input from the user.",
    )
    cut_in: Optional[CutInManeuver] = None
    pedestrian: Optional[PedestrianCross] = None
    weather: Optional[WeatherOverlay] = None

    @model_validator(mode="after")
    def at_least_one_primitive(self) -> "ScenarioManifest":
        """Reject empty manifests.

        Returns:
            ScenarioManifest: The validated manifest.

        Raises:
            ValueError: If no primitive is present.
        """
        if not any([self.cut_in, self.pedestrian, self.weather]):
            raise ValueError(
                "ScenarioManifest must contain at least one primitive. If the "
                "NL prompt doesn't map to any supported primitive, return an "
                "error to the user rather than an empty manifest."
            )
        return self
