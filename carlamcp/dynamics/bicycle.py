"""Analytic dynamic-bicycle model with a low-speed kinematic fallback.

This module is the *physics backbone* of the residual-dynamics pipeline. It is
pure Python (``math`` only — no ``numpy``, no ``torch``, no ``carla``) so it can
be unit-tested offline and serves as the verified spec a learned residual
:math:`g_\\theta` is later added on top of.

The model is expressed entirely in the **body frame**, on rates, which is
frame-invariant and sidesteps yaw wraparound:

* State ``s = [v_x, v_y, r]`` — longitudinal and lateral body velocity (m/s) and
  yaw rate (rad/s).
* Control ``u = [delta, throttle, brake]`` — front steer angle (rad), throttle
  and brake, each in ``[0, 1]``.

The continuous dynamics use a linear tire model::

    v̇_x = F_x / m + v_y · r
    v̇_y = (2/m)  · ( C_f · α_f · cos δ + C_r · α_r ) − v_x · r
    ṙ   = (2/I_z)· ( l_f · C_f · α_f · cos δ − l_r · C_r · α_r )

with slip angles::

    α_f = δ − atan2(v_y + l_f · r, v_x)
    α_r =   − atan2(v_y − l_r · r, v_x)

Below :attr:`VehicleParams.v_switch` the ``1/v_x`` term in the slip angles blows
up, so :func:`f_analytic` transparently drops to a geometric kinematic bicycle
(see :func:`kinematic_step`).

The mass and geometry (``m``, ``i_z``, ``l_f``, ``l_r``) come from CARLA's
``get_physics_control()`` at runtime; the tire and drivetrain coefficients
(``c_f``, ``c_r``, ``c_throttle``, ``c_brake``, ``c_drag``) are fit parameters —
any residual error they leave is exactly what :math:`g_\\theta` is meant to
absorb.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple


class State(NamedTuple):
    """Body-frame vehicle state.

    Attributes:
        v_x (float): Longitudinal body velocity (m/s).
        v_y (float): Lateral body velocity (m/s).
        r (float): Yaw rate (rad/s).
    """

    v_x: float
    v_y: float
    r: float


class Control(NamedTuple):
    """Vehicle control input.

    Attributes:
        delta (float): Front-wheel steer angle (rad).
        throttle (float): Throttle command in ``[0, 1]``.
        brake (float): Brake command in ``[0, 1]``.
    """

    delta: float
    throttle: float
    brake: float


@dataclass(frozen=True)
class VehicleParams:
    """Physical and fit parameters for the bicycle model.

    The first four fields are *physical* and sourced from CARLA's
    ``get_physics_control()`` (see
    :func:`carlamcp.dynamics.logging.vehicle_params_from_physics_control`). The
    remaining coefficients are *fit* once against logged trajectories; their
    residual error is what the learned model :math:`g_\\theta` corrects.

    Attributes:
        m (float): Vehicle mass (kg).
        i_z (float): Yaw moment of inertia (kg·m²).
        l_f (float): Distance from the centre of gravity to the front axle (m).
        l_r (float): Distance from the centre of gravity to the rear axle (m).
        c_f (float): Front-tire cornering stiffness (N/rad), fit.
        c_r (float): Rear-tire cornering stiffness (N/rad), fit.
        c_throttle (float): Throttle-to-longitudinal-force gain (N), fit.
        c_brake (float): Brake-to-longitudinal-force gain (N), fit.
        c_drag (float): Quadratic aerodynamic drag coefficient (N·s²/m²), fit.
            Defaults to ``0.0``.
        v_switch (float): Longitudinal speed (m/s) below which
            :func:`f_analytic` uses the kinematic fallback. Defaults to ``5.0``.
    """

    m: float
    i_z: float
    l_f: float
    l_r: float
    c_f: float
    c_r: float
    c_throttle: float
    c_brake: float
    c_drag: float = 0.0
    v_switch: float = 5.0

    @property
    def wheelbase(self) -> float:
        """Total wheelbase ``l_f + l_r`` (m)."""
        return self.l_f + self.l_r


def slip_angles(state: State, delta: float, params: VehicleParams) -> tuple[float, float]:
    """Return the front and rear linear-tire slip angles.

    Args:
        state (State): Current body-frame state.
        delta (float): Front-wheel steer angle (rad).
        params (VehicleParams): Vehicle geometry.

    Returns:
        tuple[float, float]: ``(alpha_f, alpha_r)`` slip angles (rad). Undefined
        as ``v_x → 0``; callers should use the kinematic fallback at low speed.
    """
    alpha_f = delta - math.atan2(state.v_y + params.l_f * state.r, state.v_x)
    alpha_r = -math.atan2(state.v_y - params.l_r * state.r, state.v_x)
    return alpha_f, alpha_r


def longitudinal_force(v_x: float, control: Control, params: VehicleParams) -> float:
    """Return the net longitudinal tire force ``F_x`` (N).

    A deliberately simple drivetrain model — throttle and brake map linearly to
    force, opposed by quadratic drag. Its modelling error is folded into the
    learned residual.

    Args:
        v_x (float): Longitudinal body velocity (m/s).
        control (Control): Current control input.
        params (VehicleParams): Drivetrain fit coefficients.

    Returns:
        float: Net longitudinal force at the centre of gravity (N).
    """
    drag = params.c_drag * v_x * abs(v_x)
    return params.c_throttle * control.throttle - params.c_brake * control.brake - drag


def _dynamic_derivative(
    state: State, control: Control, params: VehicleParams
) -> tuple[float, float, float]:
    """Continuous-time state derivative of the dynamic bicycle model.

    Args:
        state (State): Current body-frame state.
        control (Control): Current control input.
        params (VehicleParams): Vehicle parameters.

    Returns:
        tuple[float, float, float]: ``(v̇_x, v̇_y, ṙ)``.
    """
    alpha_f, alpha_r = slip_angles(state, control.delta, params)
    cos_delta = math.cos(control.delta)
    f_x = longitudinal_force(state.v_x, control, params)

    f_yf = params.c_f * alpha_f
    f_yr = params.c_r * alpha_r

    vx_dot = f_x / params.m + state.v_y * state.r
    vy_dot = (2.0 / params.m) * (f_yf * cos_delta + f_yr) - state.v_x * state.r
    r_dot = (2.0 / params.i_z) * (params.l_f * f_yf * cos_delta - params.l_r * f_yr)
    return vx_dot, vy_dot, r_dot


def _advance(state: State, deriv: tuple[float, float, float], h: float) -> State:
    """Return ``state + h · deriv`` componentwise."""
    return State(
        state.v_x + h * deriv[0],
        state.v_y + h * deriv[1],
        state.r + h * deriv[2],
    )


def step_euler(state: State, control: Control, params: VehicleParams, dt: float) -> State:
    """Advance the dynamic model one step with forward Euler.

    Args:
        state (State): Current body-frame state.
        control (Control): Control held over the step (zero-order hold).
        params (VehicleParams): Vehicle parameters.
        dt (float): Time step (s).

    Returns:
        State: Predicted state at ``t + dt``.
    """
    return _advance(state, _dynamic_derivative(state, control, params), dt)


def step_rk4(state: State, control: Control, params: VehicleParams, dt: float) -> State:
    """Advance the dynamic model one step with classic RK4.

    The control is held constant across the four stages (zero-order hold), which
    matches CARLA's per-tick ``VehicleControl``.

    Args:
        state (State): Current body-frame state.
        control (Control): Control held over the step.
        params (VehicleParams): Vehicle parameters.
        dt (float): Time step (s).

    Returns:
        State: Predicted state at ``t + dt``.
    """
    k1 = _dynamic_derivative(state, control, params)
    k2 = _dynamic_derivative(_advance(state, k1, dt / 2.0), control, params)
    k3 = _dynamic_derivative(_advance(state, k2, dt / 2.0), control, params)
    k4 = _dynamic_derivative(_advance(state, k3, dt), control, params)
    return State(
        state.v_x + dt / 6.0 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
        state.v_y + dt / 6.0 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
        state.r + dt / 6.0 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]),
    )


def kinematic_step(state: State, control: Control, params: VehicleParams, dt: float) -> State:
    """Advance one step with the geometric kinematic bicycle model.

    Used below :attr:`VehicleParams.v_switch`, where the ``1/v_x`` term in the
    dynamic slip angles is ill-conditioned. The longitudinal velocity is
    integrated from the drivetrain force; the lateral velocity and yaw rate are
    then set by the no-slip rear-axle geometry (``v_y = l_r · r``,
    ``r = v_x · tan δ / L``), which involves no division by ``v_x``.

    Args:
        state (State): Current body-frame state.
        control (Control): Control held over the step.
        params (VehicleParams): Vehicle parameters.
        dt (float): Time step (s).

    Returns:
        State: Predicted state at ``t + dt``.
    """
    f_x = longitudinal_force(state.v_x, control, params)
    v_x_next = state.v_x + dt * (f_x / params.m)
    r_next = v_x_next * math.tan(control.delta) / params.wheelbase
    v_y_next = params.l_r * r_next
    return State(v_x_next, v_y_next, r_next)


def f_analytic(
    state: State,
    control: Control,
    params: VehicleParams,
    dt: float,
    method: str = "rk4",
) -> State:
    """One-step analytic prediction with automatic low-speed fallback.

    This is the public backbone the residual model is added to: ``s_{t+1} ≈
    f_analytic(s_t, u_t, dt) + g_θ(...)``. When ``|v_x|`` is below
    :attr:`VehicleParams.v_switch` the kinematic model is used; otherwise the
    dynamic model is integrated with the requested ``method``.

    Args:
        state (State): Current body-frame state.
        control (Control): Control held over the step.
        params (VehicleParams): Vehicle parameters.
        dt (float): Time step (s).
        method (str): Integrator for the dynamic regime, ``"rk4"`` (default) or
            ``"euler"``.

    Returns:
        State: Predicted state at ``t + dt``.

    Raises:
        ValueError: If ``method`` is not ``"rk4"`` or ``"euler"``.
    """
    if abs(state.v_x) < params.v_switch:
        return kinematic_step(state, control, params, dt)
    if method == "rk4":
        return step_rk4(state, control, params, dt)
    if method == "euler":
        return step_euler(state, control, params, dt)
    raise ValueError(f"Unknown integration method: {method!r}. Use 'rk4' or 'euler'.")
