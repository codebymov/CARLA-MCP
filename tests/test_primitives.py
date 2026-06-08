# -*- coding: utf-8 -*-
"""Tests for the validated primitives and the export/replay layer.

These tests need no fake CARLA at all — they exercise pure Pydantic validation
and JSON round-tripping. They follow the same Google-style docstring convention
as :mod:`tests.test_executor`.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from carlamcp.enums import CARLAMap, Side, WeatherCondition
from carlamcp.primitives import (
    CutInManeuver,
    PedestrianCross,
    ScenarioManifest,
    WeatherOverlay,
)
from carlamcp.storage import load_manifest, save_manifest


# ---- validators -----------------------------------------------------------

def test_cut_in_rejects_ttc_below_minimum():
    """A TTC below the documented 0.5s floor is rejected by field validation."""
    with pytest.raises(ValidationError):
        CutInManeuver(speed_kmh=140.0, ttc_s=0.3, side=Side.LEFT, ego_speed_kmh=60.0)


def test_cut_in_rejects_out_of_range_speed():
    """Speeds outside the documented bounds fail field validation."""
    with pytest.raises(ValidationError):
        CutInManeuver(speed_kmh=10.0, ttc_s=2.0, side=Side.LEFT)


def test_pedestrian_rejects_infeasible_reaction_time():
    """A short, fast crossing with no reaction time is rejected."""
    with pytest.raises(ValidationError):
        PedestrianCross(
            gap_acceptance_s=1.0,
            crossing_distance_m=5.0,
            ego_speed_kmh=80.0,
        )


def test_manifest_requires_at_least_one_primitive():
    """An empty manifest is rejected."""
    with pytest.raises(ValidationError):
        ScenarioManifest(nl_prompt="do nothing")


# ---- weather derivation ---------------------------------------------------

def test_weather_derives_wetness_for_rain():
    """Rain implies wet roads scaled by intensity when wetness is omitted."""
    overlay = WeatherOverlay(condition=WeatherCondition.RAIN, intensity=0.5)
    assert overlay.wetness == pytest.approx(0.6)


def test_weather_dry_for_clear():
    """Clear weather defaults to zero wetness."""
    overlay = WeatherOverlay(condition=WeatherCondition.CLEAR, intensity=0.5)
    assert overlay.wetness == 0.0


def test_to_carla_weather_params_has_expected_keys():
    """The CARLA weather dict exposes every parameter set_weather expects."""
    overlay = WeatherOverlay(condition=WeatherCondition.FOG, intensity=0.8)
    params = overlay.to_carla_weather_params()
    assert {"cloudiness", "precipitation", "fog_density", "sun_altitude_angle"} <= set(params)
    assert params["fog_density"] == pytest.approx(80.0)


# ---- storage round-trip ---------------------------------------------------

def test_save_and_load_manifest_roundtrip(tmp_path):
    """A saved manifest reloads to an equivalent, still-valid manifest.

    Args:
        tmp_path (pathlib.Path): Pytest temporary directory fixture.
    """
    manifest = ScenarioManifest(
        nl_prompt="aggressive cut-in in heavy rain at night",
        cut_in=CutInManeuver(
            speed_kmh=115.0, ttc_s=1.2, side=Side.RIGHT, map=CARLAMap.TOWN04
        ),
        weather=WeatherOverlay(condition=WeatherCondition.RAIN_NIGHT, intensity=0.75),
    )
    path = tmp_path / "scenario.json"

    saved = save_manifest(manifest, str(path))
    loaded = load_manifest(str(saved))

    assert loaded.model_dump() == manifest.model_dump()
