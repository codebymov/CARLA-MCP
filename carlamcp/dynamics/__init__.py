"""Residual vehicle-dynamics subpackage for CarlaMCP.

An orthogonal workstream from scenario generation: log body-frame trajectories
from CARLA and learn a residual ``g_θ`` over a known analytic backbone. The
heavy machine-learning dependencies live behind the ``[dynamics]`` optional
extra so the MCP core stays lean.

Modules:
    * :mod:`carlamcp.dynamics.bicycle` — the analytic dynamic-bicycle backbone
      ``f_analytic`` with slip angles and a low-speed kinematic fallback (pure
      Python, offline-testable).
    * :mod:`carlamcp.dynamics.logging` — a PythonAPI recorder that extracts
      body-frame ``(s_t, u_t)`` samples and writes one file per episode.

The learned residual model (``model.py``) and the one-step / k-step rollout
losses (``losses.py``) are added once the backbone and logging are verified.
"""

from __future__ import annotations

from .bicycle import (
    Control,
    State,
    VehicleParams,
    f_analytic,
    kinematic_step,
    longitudinal_force,
    slip_angles,
    step_euler,
    step_rk4,
)

__all__ = [
    "Control",
    "State",
    "VehicleParams",
    "f_analytic",
    "kinematic_step",
    "longitudinal_force",
    "slip_angles",
    "step_euler",
    "step_rk4",
]
