"""PythonAPI trajectory recorder for residual-dynamics data collection.

This module turns a running CARLA actor into body-frame ``(s_t, u_t)`` samples
and writes one trajectory file per episode (never shuffled frames — the offline
learner needs temporal windows for the k-step rollout loss).

It is a thin consumer of the session helpers already in the package: it reuses
:func:`carlamcp.carla_client.get_client` for the connection and
:func:`carlamcp.world.set_synchronous_mode` for the fixed-``dt`` enforcement that
dynamics learning is built on.

CARLA mixes units, and getting them wrong silently corrupts the dataset, so the
conversions are centralised here:

* ``transform.rotation.yaw`` is in **degrees** → radians.
* ``get_velocity()`` / ``get_acceleration()`` are **world-frame m/s** → rotated
  into the body frame by :func:`world_to_body_velocity`.
* ``get_angular_velocity()`` is in **deg/s** → ``r = radians(w.z)``.
* ``get_control().steer`` is in ``[-1, 1]`` → multiplied by the wheel's
  ``max_steer_angle`` (degrees → radians) to recover the steer angle ``delta``.

The numeric helpers (:func:`world_to_body_velocity`, :func:`extract_state`,
:func:`extract_control`, :func:`vehicle_params_from_physics_control`) are pure
and duck-typed, so the whole extraction path is exercised offline against the
fake-``carla`` harness without a simulator.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..carla_client import get_client
from ..config import SIM_DELTA_SECONDS
from ..world import find_ego, set_synchronous_mode
from .bicycle import Control, State, VehicleParams

logger = logging.getLogger(__name__)


def world_to_body_velocity(velocity: Any, yaw_rad: float) -> tuple[float, float]:
    """Rotate a world-frame planar velocity into the body frame.

    Args:
        velocity (Any): An object with ``x`` and ``y`` attributes (m/s), such as
            ``carla.Vector3D`` from ``vehicle.get_velocity()``.
        yaw_rad (float): Vehicle heading (rad).

    Returns:
        tuple[float, float]: ``(v_x, v_y)`` longitudinal and lateral body
        velocity (m/s).
    """
    cos_y = math.cos(yaw_rad)
    sin_y = math.sin(yaw_rad)
    v_x = velocity.x * cos_y + velocity.y * sin_y
    v_y = -velocity.x * sin_y + velocity.y * cos_y
    return v_x, v_y


def extract_state(vehicle: Any) -> State:
    """Read a body-frame :class:`~carlamcp.dynamics.bicycle.State` from an actor.

    Args:
        vehicle (Any): A CARLA vehicle actor (or a fake exposing the same
            ``get_transform``/``get_velocity``/``get_angular_velocity`` API).

    Returns:
        State: Body-frame ``[v_x, v_y, r]`` with all CARLA units converted.
    """
    yaw_rad = math.radians(vehicle.get_transform().rotation.yaw)
    v_x, v_y = world_to_body_velocity(vehicle.get_velocity(), yaw_rad)
    r = math.radians(vehicle.get_angular_velocity().z)
    return State(v_x, v_y, r)


def extract_control(vehicle: Any, max_steer_rad: float) -> Control:
    """Read a :class:`~carlamcp.dynamics.bicycle.Control` from an actor.

    Args:
        vehicle (Any): A CARLA vehicle actor exposing ``get_control()``.
        max_steer_rad (float): Maximum front-wheel steer angle (rad), used to
            map the normalised ``steer`` command back to a physical angle. See
            :func:`max_steer_angle_rad`.

    Returns:
        Control: ``[delta, throttle, brake]`` with ``delta`` in radians.
    """
    ctrl = vehicle.get_control()
    return Control(ctrl.steer * max_steer_rad, ctrl.throttle, ctrl.brake)


def max_steer_angle_rad(physics_control: Any) -> float:
    """Return the front-wheel maximum steer angle in radians.

    Args:
        physics_control (Any): The result of ``vehicle.get_physics_control()``;
            its ``wheels[0].max_steer_angle`` is in degrees.

    Returns:
        float: Maximum steer angle (rad).
    """
    return math.radians(physics_control.wheels[0].max_steer_angle)


def vehicle_params_from_physics_control(
    physics_control: Any,
    c_f: float,
    c_r: float,
    c_throttle: float,
    c_brake: float,
    c_drag: float = 0.0,
    i_z: float | None = None,
) -> VehicleParams:
    """Build :class:`VehicleParams` from CARLA physics plus fit coefficients.

    Mass and geometry come from ``get_physics_control()``; the tire and
    drivetrain coefficients are supplied by the caller (fit offline). The
    wheelbase is taken from the front/rear wheel positions (CARLA reports them in
    centimetres), and the front/rear axle distances are split about the centre of
    mass.

    Note:
        This assumes the vehicle origin lies at the axle midpoint and that
        ``center_of_mass.x`` is the CoG's longitudinal offset (m). When the yaw
        inertia ``i_z`` is not supplied it is approximated as ``m · l_f · l_r``.

    Args:
        physics_control (Any): Result of ``vehicle.get_physics_control()``, with
            ``mass``, ``center_of_mass``, and four ``wheels`` (front pair first).
        c_f (float): Front cornering stiffness (N/rad).
        c_r (float): Rear cornering stiffness (N/rad).
        c_throttle (float): Throttle-to-force gain (N).
        c_brake (float): Brake-to-force gain (N).
        c_drag (float): Quadratic drag coefficient. Defaults to ``0.0``.
        i_z (float | None): Yaw moment of inertia (kg·m²). Approximated from the
            geometry when ``None``.

    Returns:
        VehicleParams: Parameters ready for :func:`~carlamcp.dynamics.bicycle.f_analytic`.
    """
    wheels = physics_control.wheels
    front = _mean_position(wheels[:2])
    rear = _mean_position(wheels[2:])
    wheelbase = math.dist(front, rear) / 100.0  # CARLA wheel positions are in cm

    com_x = physics_control.center_of_mass.x
    l_f = wheelbase / 2.0 - com_x
    l_r = wheelbase / 2.0 + com_x

    m = physics_control.mass
    if i_z is None:
        i_z = m * l_f * l_r

    return VehicleParams(
        m=m,
        i_z=i_z,
        l_f=l_f,
        l_r=l_r,
        c_f=c_f,
        c_r=c_r,
        c_throttle=c_throttle,
        c_brake=c_brake,
        c_drag=c_drag,
    )


def _mean_position(wheels: list[Any]) -> tuple[float, float, float]:
    """Return the mean ``(x, y, z)`` of a group of wheels' positions."""
    n = len(wheels)
    return (
        sum(w.position.x for w in wheels) / n,
        sum(w.position.y for w in wheels) / n,
        sum(w.position.z for w in wheels) / n,
    )


@dataclass(frozen=True)
class Frame:
    """One logged sample of state, control, and time.

    Attributes:
        t (float): Episode time (s) at which the sample was taken.
        v_x (float): Longitudinal body velocity (m/s).
        v_y (float): Lateral body velocity (m/s).
        r (float): Yaw rate (rad/s).
        delta (float): Front-wheel steer angle (rad).
        throttle (float): Throttle command in ``[0, 1]``.
        brake (float): Brake command in ``[0, 1]``.
    """

    t: float
    v_x: float
    v_y: float
    r: float
    delta: float
    throttle: float
    brake: float


def capture_frame(vehicle: Any, max_steer_rad: float, t: float) -> Frame:
    """Read a single :class:`Frame` from a vehicle at episode time ``t``.

    Args:
        vehicle (Any): The actor to sample.
        max_steer_rad (float): Maximum steer angle (rad), see
            :func:`max_steer_angle_rad`.
        t (float): Episode time (s) to stamp on the frame.

    Returns:
        Frame: The combined state/control sample.
    """
    state = extract_state(vehicle)
    control = extract_control(vehicle, max_steer_rad)
    return Frame(
        t=t,
        v_x=state.v_x,
        v_y=state.v_y,
        r=state.r,
        delta=control.delta,
        throttle=control.throttle,
        brake=control.brake,
    )


class TrajectoryRecorder:
    """Collects per-episode trajectories and writes one file each.

    The recorder owns no simulator state of its own: it samples a vehicle each
    time :meth:`capture` is called (typically once per synchronous tick) and
    serialises the accumulated frames to a single JSON file per episode. Keeping
    a file per episode — rather than a pool of shuffled frames — preserves the
    temporal windows the k-step rollout loss is trained on.

    Attributes:
        vehicle (Any): The actor being recorded.
        params (VehicleParams): Parameters logged alongside the trajectory so a
            file is self-describing for the offline learner.
        max_steer_rad (float): Maximum steer angle used to denormalise steering.
        dt (float): Fixed simulation step (s) the data was recorded at.
        output_dir (Path): Directory the episode files are written to.
    """

    def __init__(
        self,
        vehicle: Any,
        params: VehicleParams,
        max_steer_rad: float,
        output_dir: str | Path,
        dt: float = SIM_DELTA_SECONDS,
    ) -> None:
        self.vehicle = vehicle
        self.params = params
        self.max_steer_rad = max_steer_rad
        self.dt = dt
        self.output_dir = Path(output_dir)
        self._frames: list[Frame] = []

    def __len__(self) -> int:
        return len(self._frames)

    def reset(self) -> None:
        """Discard buffered frames, ready for a new episode."""
        self._frames = []

    def capture(self) -> Frame:
        """Sample the vehicle and append a frame, returning it.

        The frame's timestamp is derived from the number of frames already
        captured and the fixed ``dt``, so it stays consistent with the
        synchronous step regardless of wall-clock jitter.

        Returns:
            Frame: The frame that was appended.
        """
        frame = capture_frame(self.vehicle, self.max_steer_rad, len(self._frames) * self.dt)
        self._frames.append(frame)
        return frame

    def record_episode(self, world: Any, ticks: int) -> list[Frame]:
        """Tick the world ``ticks`` times, capturing a frame after each tick.

        Assumes the world is already in synchronous mode (see
        :func:`record_session`). Captures *after* the tick so each frame reflects
        the state the controls produced over that step.

        Args:
            world (Any): The synchronous world to advance.
            ticks (int): Number of fixed-``dt`` steps to record.

        Returns:
            list[Frame]: The frames captured this episode.
        """
        for _ in range(ticks):
            world.tick()
            self.capture()
        return list(self._frames)

    def save(self, episode_id: str | int) -> Path:
        """Write the buffered episode to ``output_dir`` as one JSON file.

        Args:
            episode_id (str | int): Identifier used in the file name
                (``episode_{id}.json``).

        Returns:
            Path: The path the trajectory was written to.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / f"episode_{episode_id}.json"
        payload = {
            "dt": self.dt,
            "max_steer_rad": self.max_steer_rad,
            "params": _params_dict(self.params),
            "frames": [asdict(f) for f in self._frames],
        }
        path.write_text(json.dumps(payload, indent=2))
        logger.info("Wrote %d frames to %s", len(self._frames), path)
        return path


def _params_dict(params: VehicleParams) -> dict[str, float]:
    """Return the serialisable fields of a :class:`VehicleParams`."""
    return {
        "m": params.m,
        "i_z": params.i_z,
        "l_f": params.l_f,
        "l_r": params.l_r,
        "c_f": params.c_f,
        "c_r": params.c_r,
        "c_throttle": params.c_throttle,
        "c_brake": params.c_brake,
        "c_drag": params.c_drag,
        "v_switch": params.v_switch,
    }


def record_session(
    params: VehicleParams,
    output_dir: str | Path,
    episodes: int,
    ticks_per_episode: int,
    dt: float = SIM_DELTA_SECONDS,
) -> list[Path]:
    """Connect to CARLA and record several fixed-``dt`` episodes of the ego.

    Thin orchestration over the existing session helpers: it connects with
    :func:`~carlamcp.carla_client.get_client`, locks the world into synchronous
    mode at ``dt`` via :func:`~carlamcp.world.set_synchronous_mode`, finds the
    ego with :func:`~carlamcp.world.find_ego`, and records each episode to its
    own file. Synchronous mode is always restored, even on error.

    Args:
        params (VehicleParams): Parameters to log with each trajectory. (Build
            them with :func:`vehicle_params_from_physics_control`.)
        output_dir (str | Path): Directory to write episode files into.
        episodes (int): Number of episodes to record.
        ticks_per_episode (int): Fixed-``dt`` steps per episode.
        dt (float): Synchronous step (s). Defaults to
            :data:`carlamcp.config.SIM_DELTA_SECONDS`.

    Returns:
        list[Path]: Paths of the written trajectory files.

    Raises:
        RuntimeError: If no ego vehicle is present in the world.
    """
    client = get_client()
    world = client.get_world()
    ego = find_ego(world)
    if ego is None:
        raise RuntimeError("No ego (hero) vehicle found to record.")

    max_steer_rad = max_steer_angle_rad(ego.get_physics_control())
    paths: list[Path] = []
    set_synchronous_mode(world, True, delta_seconds=dt)
    try:
        for episode in range(episodes):
            recorder = TrajectoryRecorder(ego, params, max_steer_rad, output_dir, dt)
            recorder.record_episode(world, ticks_per_episode)
            paths.append(recorder.save(episode))
    finally:
        set_synchronous_mode(world, False)
    return paths
