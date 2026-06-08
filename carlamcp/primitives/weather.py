"""The WeatherOverlay behavioral primitive.

Applies a weather and lighting preset to the world. It can be composed with the
other primitives to create compound adverse scenarios. In the SceneForge
taxonomy this mirrors IROSA's *Repulsion Point*: a constraint that modifies the
execution environment rather than an agent's trajectory.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field, model_validator

from ..enums import WeatherCondition


class WeatherOverlay(BaseModel):
    """Applies a weather and lighting preset to the CARLA world.

    Tool description for LLM:
        Use when the user mentions weather, visibility, time of day, or lighting
        conditions. ``intensity`` is a normalised 0-1 scale where 0 = barely
        perceptible and 1 = maximum effect (heavy downpour, pea-soup fog, full
        night). Can be stacked with CutInManeuver or PedestrianCross.

    Attributes:
        condition (WeatherCondition): The primary weather/lighting condition.
        intensity (float): Severity on a 0-1 scale.
        wetness (Optional[float]): Road wetness independent of rain intensity.
            Derived automatically from condition and intensity when omitted.
    """

    condition: WeatherCondition = Field(
        ...,
        description=(
            "The primary weather/lighting condition to apply. 'rain_night' "
            "combines both for a compound adverse scenario."
        ),
    )
    intensity: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Severity of the condition on a 0-1 scale. "
            "0.3 = light drizzle / dusk / thin mist. "
            "0.7 = heavy rain / deep night / dense fog. "
            "1.0 = maximum — use sparingly."
        ),
    )
    wetness: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Road wetness independent of rain intensity. Useful for 'roads "
            "still wet after rain stopped' scenarios. If None, derived "
            "automatically from condition + intensity."
        ),
    )

    @model_validator(mode="after")
    def derive_wetness_if_absent(self) -> "WeatherOverlay":
        """Populate ``wetness`` from the condition when it was not supplied.

        Rainy conditions imply wet roads scaled by intensity; all other
        conditions default to dry.

        Returns:
            WeatherOverlay: The validated model with ``wetness`` set.
        """
        if self.wetness is None:
            if self.condition in (
                WeatherCondition.RAIN,
                WeatherCondition.RAIN_NIGHT,
            ):
                object.__setattr__(self, "wetness", min(1.0, self.intensity * 1.2))
            else:
                object.__setattr__(self, "wetness", 0.0)
        return self

    def to_carla_weather_params(self) -> dict:
        """Convert the overlay to ``carla.WeatherParameters`` keyword arguments.

        Example:
            Apply the overlay to a world::

                params = overlay.to_carla_weather_params()
                world.set_weather(carla.WeatherParameters(**params))

        Returns:
            dict: Keyword arguments accepted by ``carla.WeatherParameters``.
        """
        base: dict = {
            "cloudiness": 0.0,
            "precipitation": 0.0,
            "precipitation_deposits": (self.wetness or 0.0) * 100,
            "wind_intensity": 0.0,
            "fog_density": 0.0,
            "fog_distance": 0.0,
            "wetness": (self.wetness or 0.0) * 100,
            "sun_altitude_angle": 45.0,
        }

        i = self.intensity  # shorthand

        if self.condition == WeatherCondition.CLEAR:
            base["cloudiness"] = i * 20
            base["sun_altitude_angle"] = 45.0

        elif self.condition == WeatherCondition.RAIN:
            base["cloudiness"] = 60 + i * 40
            base["precipitation"] = i * 100
            base["wind_intensity"] = i * 60

        elif self.condition == WeatherCondition.FOG:
            base["fog_density"] = i * 100
            base["fog_distance"] = max(1.0, 80 * (1 - i))
            base["cloudiness"] = i * 80

        elif self.condition == WeatherCondition.NIGHT:
            base["sun_altitude_angle"] = -90.0 + (1 - i) * 20
            base["cloudiness"] = i * 60

        elif self.condition == WeatherCondition.RAIN_NIGHT:
            base["cloudiness"] = 80 + i * 20
            base["precipitation"] = i * 100
            base["wind_intensity"] = i * 50
            base["sun_altitude_angle"] = -90.0 + (1 - i) * 15

        return base
