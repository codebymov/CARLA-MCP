# -*- coding: utf-8 -*-
"""Offline tests for the analytic bicycle model and the body-frame extraction.

These tests need no simulator: the pure-Python bicycle model is exercised
directly, and the recorder's extraction path runs against the fake ``carla``
harness (see :mod:`tests.fakes`) that ``conftest.py`` injects. They verify the
verified-spec pieces — slip-angle math, one analytic step, the low-speed
kinematic fallback, and the world→body velocity transform — before any data is
logged against a live CARLA server.

They follow the same Google-style docstring convention as
:mod:`tests.test_executor`.
"""

from __future__ import annotations

import math

import pytest

from carlamcp.dynamics.bicycle import (
    Control,
    State,
    VehicleParams,
    f_analytic,
    kinematic_step,
    slip_angles,
    step_euler,
    step_rk4,
)
from carlamcp.dynamics.logging import (
    TrajectoryRecorder,
    extract_control,
    extract_state,
    max_steer_angle_rad,
    vehicle_params_from_physics_control,
    world_to_body_velocity,
)
from tests import fakes


def _params(**overrides) -> VehicleParams:
    """Return a representative parameter set, with optional field overrides.

    Args:
        **overrides: Fields to override on the baseline params.

    Returns:
        VehicleParams: A mid-size-car parameter set for the tests.
    """
    base = dict(
        m=1500.0,
        i_z=2500.0,
        l_f=1.2,
        l_r=1.6,
        c_f=80000.0,
        c_r=80000.0,
        c_throttle=4000.0,
        c_brake=8000.0,
        c_drag=0.0,
        v_switch=5.0,
    )
    base.update(overrides)
    return VehicleParams(**base)


# ---- slip-angle math ------------------------------------------------------

def test_slip_angles_zero_when_straight_and_no_lateral_motion():
    """Driving straight (no steer, no lateral velocity or yaw) gives zero slip."""
    params = _params()
    alpha_f, alpha_r = slip_angles(State(v_x=20.0, v_y=0.0, r=0.0), delta=0.0, params=params)
    assert alpha_f == pytest.approx(0.0)
    assert alpha_r == pytest.approx(0.0)


def test_slip_angles_match_closed_form():
    """Slip angles equal the documented atan2 expressions exactly."""
    params = _params()
    state = State(v_x=20.0, v_y=0.5, r=0.1)
    delta = 0.05
    alpha_f, alpha_r = slip_angles(state, delta, params)

    expected_f = delta - math.atan2(state.v_y + params.l_f * state.r, state.v_x)
    expected_r = -math.atan2(state.v_y - params.l_r * state.r, state.v_x)
    assert alpha_f == pytest.approx(expected_f)
    assert alpha_r == pytest.approx(expected_r)


def test_steering_produces_front_slip_and_yaw_acceleration():
    """A positive steer with no lateral motion yields positive front slip.

    With ``v_y = r = 0`` the front slip angle reduces to ``delta``, so the front
    tire force and the resulting yaw rate after one step are both positive.
    """
    params = _params()
    state = State(v_x=20.0, v_y=0.0, r=0.0)
    alpha_f, alpha_r = slip_angles(state, delta=0.05, params=params)
    assert alpha_f == pytest.approx(0.05)
    assert alpha_r == pytest.approx(0.0)

    nxt = step_rk4(state, Control(delta=0.05, throttle=0.0, brake=0.0), params, dt=0.01)
    assert nxt.r > 0.0
    assert nxt.v_y > 0.0


# ---- one analytic step ----------------------------------------------------

def test_throttle_accelerates_longitudinally():
    """Throttle increases v_x by F_x/m·dt at first order (Euler, straight line)."""
    params = _params()
    state = State(v_x=20.0, v_y=0.0, r=0.0)
    control = Control(delta=0.0, throttle=1.0, brake=0.0)
    dt = 0.01

    nxt = step_euler(state, control, params, dt)
    expected_vx = state.v_x + dt * (params.c_throttle * 1.0 / params.m)
    assert nxt.v_x == pytest.approx(expected_vx)
    # Pure longitudinal motion leaves the lateral channels untouched.
    assert nxt.v_y == pytest.approx(0.0)
    assert nxt.r == pytest.approx(0.0)


def test_rk4_and_euler_agree_to_first_order():
    """RK4 and Euler differ by O(dt²); at small dt they stay very close."""
    params = _params()
    state = State(v_x=22.0, v_y=0.3, r=0.05)
    control = Control(delta=0.04, throttle=0.5, brake=0.0)
    dt = 0.001

    euler = step_euler(state, control, params, dt)
    rk4 = step_rk4(state, control, params, dt)
    assert rk4.v_x == pytest.approx(euler.v_x, abs=1e-4)
    assert rk4.v_y == pytest.approx(euler.v_y, abs=1e-4)
    assert rk4.r == pytest.approx(euler.r, abs=1e-4)


def test_f_analytic_rejects_unknown_method():
    """An unsupported integrator name is a ValueError (above the switch speed)."""
    params = _params()
    with pytest.raises(ValueError):
        f_analytic(State(20.0, 0.0, 0.0), Control(0.0, 0.0, 0.0), params, dt=0.01, method="midpoint")


# ---- kinematic fallback ---------------------------------------------------

def test_f_analytic_uses_kinematic_below_switch_speed():
    """Below v_switch, f_analytic matches kinematic_step, not the dynamic model."""
    params = _params(v_switch=5.0)
    state = State(v_x=3.0, v_y=0.0, r=0.0)
    control = Control(delta=0.1, throttle=0.5, brake=0.0)
    dt = 0.02

    via_analytic = f_analytic(state, control, params, dt)
    via_kinematic = kinematic_step(state, control, params, dt)
    assert via_analytic == via_kinematic


def test_f_analytic_uses_dynamic_above_switch_speed():
    """Above v_switch, f_analytic matches the dynamic RK4 step."""
    params = _params(v_switch=5.0)
    state = State(v_x=15.0, v_y=0.0, r=0.0)
    control = Control(delta=0.1, throttle=0.5, brake=0.0)
    dt = 0.02

    assert f_analytic(state, control, params, dt) == step_rk4(state, control, params, dt)


def test_kinematic_step_obeys_no_slip_geometry():
    """Kinematic lateral state follows v_y = l_r·r and r = v_x·tanδ/L."""
    params = _params()
    state = State(v_x=4.0, v_y=0.0, r=0.0)
    control = Control(delta=0.1, throttle=0.0, brake=0.0)
    dt = 0.02

    nxt = kinematic_step(state, control, params, dt)
    expected_r = nxt.v_x * math.tan(control.delta) / params.wheelbase
    assert nxt.r == pytest.approx(expected_r)
    assert nxt.v_y == pytest.approx(params.l_r * nxt.r)


def test_kinematic_step_is_finite_at_zero_speed():
    """The kinematic fallback has no 1/v_x term, so v_x = 0 stays finite."""
    params = _params()
    nxt = kinematic_step(State(0.0, 0.0, 0.0), Control(0.3, 0.0, 0.0), params, dt=0.02)
    assert math.isfinite(nxt.v_x)
    assert math.isfinite(nxt.v_y)
    assert math.isfinite(nxt.r)
    # No throttle and no speed → the vehicle stays put.
    assert nxt == State(0.0, 0.0, 0.0)


# ---- body-frame transform -------------------------------------------------

def test_world_to_body_velocity_pure_longitudinal():
    """A world velocity aligned with the heading is purely longitudinal."""
    # Heading 90° (north): a +y world velocity is straight ahead.
    v_x, v_y = world_to_body_velocity(fakes.Vector3D(0.0, 10.0, 0.0), math.radians(90.0))
    assert v_x == pytest.approx(10.0)
    assert v_y == pytest.approx(0.0)


def test_world_to_body_velocity_pure_lateral():
    """A world velocity perpendicular to the heading is purely lateral."""
    # Heading 0° (east): a +y world velocity is to the left of the vehicle.
    v_x, v_y = world_to_body_velocity(fakes.Vector3D(0.0, 10.0, 0.0), math.radians(0.0))
    assert v_x == pytest.approx(0.0)
    assert v_y == pytest.approx(10.0)


def test_extract_state_converts_carla_units(world):
    """extract_state rotates world velocity and converts deg/s yaw rate to rad/s.

    Args:
        world (fakes.World): The fake world fixture from ``conftest``.
    """
    blueprint = world.get_blueprint_library().find("vehicle.tesla.model3")
    ego = world.try_spawn_actor(
        blueprint, fakes.Transform(fakes.Location(0, 0, 0), fakes.Rotation(yaw=90.0))
    )
    ego.velocity = fakes.Vector3D(0.0, 12.0, 0.0)  # world frame, m/s
    ego.angular_velocity = fakes.Vector3D(0.0, 0.0, 30.0)  # deg/s

    state = extract_state(ego)
    assert state.v_x == pytest.approx(12.0)  # aligned with the 90° heading
    assert state.v_y == pytest.approx(0.0)
    assert state.r == pytest.approx(math.radians(30.0))


def test_extract_control_denormalises_steer(world):
    """extract_control maps steer∈[-1,1] to radians via the max steer angle.

    Args:
        world (fakes.World): The fake world fixture from ``conftest``.
    """
    blueprint = world.get_blueprint_library().find("vehicle.tesla.model3")
    ego = world.try_spawn_actor(blueprint, fakes.Transform(fakes.Location(0, 0, 0)))
    ego.control = fakes.VehicleControl(throttle=0.7, steer=-0.5, brake=0.1)

    max_steer = math.radians(70.0)
    control = extract_control(ego, max_steer)
    assert control.delta == pytest.approx(-0.5 * max_steer)
    assert control.throttle == pytest.approx(0.7)
    assert control.brake == pytest.approx(0.1)


# ---- physics-control derivation -------------------------------------------

def test_vehicle_params_from_physics_control_splits_wheelbase():
    """Wheelbase comes from wheel positions (cm→m); l_f+l_r recovers it."""
    # Front axle at x=130cm, rear at x=-150cm → 2.8 m wheelbase.
    wheels = [
        fakes.WheelPhysicsControl(fakes.Vector3D(130.0, -80.0, 0.0), max_steer_angle=70.0),
        fakes.WheelPhysicsControl(fakes.Vector3D(130.0, 80.0, 0.0), max_steer_angle=70.0),
        fakes.WheelPhysicsControl(fakes.Vector3D(-150.0, -80.0, 0.0)),
        fakes.WheelPhysicsControl(fakes.Vector3D(-150.0, 80.0, 0.0)),
    ]
    pc = fakes.VehiclePhysicsControl(
        mass=1600.0, center_of_mass=fakes.Vector3D(0.1, 0.0, 0.0), wheels=wheels
    )

    params = vehicle_params_from_physics_control(
        pc, c_f=80000.0, c_r=80000.0, c_throttle=4000.0, c_brake=8000.0
    )
    assert params.m == 1600.0
    assert params.wheelbase == pytest.approx(2.8)
    # CoG shifted +0.1 m forward → shorter l_f, longer l_r.
    assert params.l_f == pytest.approx(1.3)
    assert params.l_r == pytest.approx(1.5)
    # Default yaw inertia approximation.
    assert params.i_z == pytest.approx(1600.0 * 1.3 * 1.5)


def test_max_steer_angle_rad_reads_front_wheel():
    """max_steer_angle_rad converts the front wheel's degrees to radians."""
    pc = fakes.VehiclePhysicsControl(
        wheels=[fakes.WheelPhysicsControl(max_steer_angle=69.0)]
    )
    assert max_steer_angle_rad(pc) == pytest.approx(math.radians(69.0))


# ---- recorder -------------------------------------------------------------

def test_recorder_writes_one_file_per_episode(world, tmp_path):
    """record_episode samples each tick; save writes a self-describing file.

    Args:
        world (fakes.World): The fake world fixture from ``conftest``.
        tmp_path (pathlib.Path): Pytest temporary directory fixture.
    """
    blueprint = world.get_blueprint_library().find("vehicle.tesla.model3")
    ego = world.try_spawn_actor(blueprint, fakes.Transform(fakes.Location(0, 0, 0)))
    ego.velocity = fakes.Vector3D(10.0, 0.0, 0.0)
    ego.control = fakes.VehicleControl(throttle=0.5, steer=0.0, brake=0.0)

    recorder = TrajectoryRecorder(ego, _params(), math.radians(70.0), tmp_path, dt=0.05)
    frames = recorder.record_episode(world, ticks=4)

    assert len(frames) == 4
    assert world.ticks == 4
    # Timestamps follow the fixed dt, not wall-clock.
    assert [f.t for f in frames] == pytest.approx([0.0, 0.05, 0.10, 0.15])

    path = recorder.save(episode_id=0)
    assert path.name == "episode_0.json"

    import json

    payload = json.loads(path.read_text())
    assert payload["dt"] == 0.05
    assert payload["params"]["m"] == 1500.0
    assert len(payload["frames"]) == 4
    assert payload["frames"][0]["v_x"] == pytest.approx(10.0)
