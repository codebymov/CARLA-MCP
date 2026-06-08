"""A minimal in-memory fake of the ``carla`` Python API for offline tests.

The real ``carla`` package only works against a running Unreal simulator, which
cannot run in CI or on a developer laptop without a GPU. These fakes implement
just the handful of types and methods the CarlaMCP executors touch, and they
*record* what the executors asked them to do so tests can make assertions about
spawn positions, velocities, weather, and lane changes.

This module is test-only. It is injected as ``sys.modules["carla"]`` by
``conftest.py`` and never participates in the real execution path.
"""

from __future__ import annotations

from types import ModuleType
from typing import Callable, Optional

# Blueprint ids the fake library "knows about".
_CATALOG = [
    "vehicle.tesla.model3",
    "vehicle.tesla.cybertruck",
    "vehicle.mercedes.coupe",
    "walker.pedestrian.0001",
    "walker.pedestrian.0002",
    "controller.ai.walker",
    "sensor.other.collision",
]


def _matches(type_id: str, pattern: str) -> bool:
    """Return whether ``type_id`` matches a CARLA-style filter pattern.

    Args:
        type_id (str): A blueprint/actor id such as ``"vehicle.tesla.model3"``.
        pattern (str): A pattern such as ``"vehicle.*"`` or an exact id.

    Returns:
        bool: True if the id matches the pattern.
    """
    if pattern.endswith("*"):
        return type_id.startswith(pattern[:-1])
    return type_id == pattern


class Location:
    """A 3D point, mirroring ``carla.Location``."""

    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0):
        self.x = x
        self.y = y
        self.z = z


class Vector3D:
    """A 3D vector, mirroring ``carla.Vector3D``."""

    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0):
        self.x = x
        self.y = y
        self.z = z


class Rotation:
    """An orientation, mirroring ``carla.Rotation``."""

    def __init__(self, pitch: float = 0.0, yaw: float = 0.0, roll: float = 0.0):
        self.pitch = pitch
        self.yaw = yaw
        self.roll = roll


class Transform:
    """A pose (location + rotation), mirroring ``carla.Transform``."""

    def __init__(
        self,
        location: Optional[Location] = None,
        rotation: Optional[Rotation] = None,
    ):
        self.location = location or Location()
        self.rotation = rotation or Rotation()

    def get_forward_vector(self) -> Vector3D:
        """Return a unit forward vector (always +x in the fake)."""
        return Vector3D(1.0, 0.0, 0.0)


class WeatherParameters:
    """Captures the keyword arguments passed to ``carla.WeatherParameters``."""

    def __init__(self, **kwargs):
        self.params = kwargs


class VehicleControl:
    """A control command, mirroring ``carla.VehicleControl``."""

    def __init__(self, throttle: float = 0.0, steer: float = 0.0, brake: float = 0.0):
        self.throttle = throttle
        self.steer = steer
        self.brake = brake


class WheelPhysicsControl:
    """One wheel's physics, mirroring ``carla.WheelPhysicsControl``.

    ``position`` follows CARLA's convention of centimetres in world space.
    """

    def __init__(self, position: Optional[Vector3D] = None, max_steer_angle: float = 0.0):
        self.position = position or Vector3D()
        self.max_steer_angle = max_steer_angle


class VehiclePhysicsControl:
    """Vehicle physics, mirroring the subset the dynamics recorder reads."""

    def __init__(
        self,
        mass: float = 1500.0,
        center_of_mass: Optional[Vector3D] = None,
        wheels: Optional[list] = None,
    ):
        self.mass = mass
        self.center_of_mass = center_of_mass or Vector3D()
        self.wheels = wheels or []


class Blueprint:
    """A spawnable blueprint, mirroring ``carla.ActorBlueprint``."""

    def __init__(self, blueprint_id: str):
        self.id = blueprint_id
        self.attributes: dict[str, str] = {}

    def set_attribute(self, key: str, value: str) -> None:
        """Record a blueprint attribute (e.g. ``role_name``)."""
        self.attributes[key] = value


class BlueprintLibrary:
    """A fake blueprint library backed by a fixed catalog."""

    def find(self, blueprint_id: str) -> Optional[Blueprint]:
        """Return the blueprint with this id, or None if unknown."""
        if blueprint_id in _CATALOG:
            return Blueprint(blueprint_id)
        return None

    def filter(self, pattern: str) -> list[Blueprint]:
        """Return all catalog blueprints whose id matches ``pattern``."""
        return [Blueprint(bp) for bp in _CATALOG if _matches(bp, pattern)]


class Actor:
    """A spawned actor that records the commands sent to it."""

    def __init__(self, actor_id: int, type_id: str, transform: Transform, attributes: dict):
        self.id = actor_id
        self.type_id = type_id
        self._transform = transform
        self.attributes = dict(attributes)
        self.is_alive = True
        self.destroyed = False
        # Recorded commands, asserted on by tests.
        self.autopilot: Optional[bool] = None
        self.target_velocity: Optional[Vector3D] = None
        self.listener: Optional[Callable] = None
        self.stopped = False
        self.controller_started = False
        self.go_to: Optional[Location] = None
        self.max_speed: Optional[float] = None
        # Physics state read by the dynamics recorder; tests set these directly.
        self.velocity = Vector3D()
        self.angular_velocity = Vector3D()
        self.control = VehicleControl()
        self.physics_control: Optional["VehiclePhysicsControl"] = None

    def get_transform(self) -> Transform:
        return self._transform

    def get_velocity(self) -> Vector3D:
        return self.velocity

    def get_angular_velocity(self) -> Vector3D:
        return self.angular_velocity

    def get_control(self) -> "VehicleControl":
        return self.control

    def get_physics_control(self) -> Optional["VehiclePhysicsControl"]:
        return self.physics_control

    def set_autopilot(self, enabled: bool) -> None:
        self.autopilot = enabled

    def set_target_velocity(self, velocity: Vector3D) -> None:
        self.target_velocity = velocity

    def listen(self, callback: Callable) -> None:
        self.listener = callback

    def stop(self) -> None:
        self.stopped = True

    def start(self) -> None:
        self.controller_started = True

    def go_to_location(self, location: Location) -> None:
        self.go_to = location

    def set_max_speed(self, speed: float) -> None:
        self.max_speed = speed

    def destroy(self) -> None:
        self.is_alive = False
        self.destroyed = True


class _ActorList:
    """A queryable list of actors, mirroring ``carla.ActorList``."""

    def __init__(self, actors: list[Actor]):
        self._actors = actors

    def filter(self, pattern: str) -> list[Actor]:
        return [a for a in self._actors if _matches(a.type_id, pattern)]

    def __iter__(self):
        return iter(self._actors)

    def __len__(self) -> int:
        return len(self._actors)


class _Settings:
    """World settings, mirroring the subset CarlaMCP touches."""

    def __init__(self):
        self.synchronous_mode = False
        self.fixed_delta_seconds = None


class _Map:
    """A fake map exposing a name and spawn points."""

    def __init__(self, name: str, spawn_points: list[Transform]):
        self.name = name
        self._spawn_points = spawn_points

    def get_spawn_points(self) -> list[Transform]:
        return list(self._spawn_points)


class World:
    """A fake CARLA world that holds actors and advances on ``tick``.

    Attributes:
        scripted_collisions (int): Number of collision events to emit (once) on
            the first ``tick``. Set by tests to exercise the collision metric.
        ticks (int): Number of times ``tick`` has been called.
    """

    def __init__(self, map_name: str = "Town04", spawn_points: Optional[list] = None):
        self._map = _Map(
            map_name,
            spawn_points or [Transform(Location(0.0, 0.0, 0.0))],
        )
        self._actors: list[Actor] = []
        self._settings = _Settings()
        self._next_id = 1
        self._fail_spawn = False
        self.scripted_collisions = 0
        self.ticks = 0
        self._collisions_emitted = False

    # --- spawning ---
    def get_blueprint_library(self) -> BlueprintLibrary:
        return BlueprintLibrary()

    def get_map(self) -> _Map:
        return self._map

    def _make_actor(self, blueprint: Blueprint, transform: Transform) -> Actor:
        actor = Actor(self._next_id, blueprint.id, transform, blueprint.attributes)
        self._next_id += 1
        self._actors.append(actor)
        return actor

    def try_spawn_actor(self, blueprint, transform, attach_to=None):
        """Spawn an actor, or return None if spawning is configured to fail."""
        if self._fail_spawn:
            return None
        return self._make_actor(blueprint, transform)

    def spawn_actor(self, blueprint, transform, attach_to=None) -> Actor:
        """Spawn an actor unconditionally (used for sensors)."""
        return self._make_actor(blueprint, transform)

    # --- queries ---
    def get_actors(self) -> _ActorList:
        return _ActorList([a for a in self._actors if a.is_alive])

    def get_actor(self, actor_id: int) -> Optional[Actor]:
        for actor in self._actors:
            if actor.id == actor_id:
                return actor
        return None

    # --- settings & weather ---
    def get_settings(self) -> _Settings:
        return self._settings

    def apply_settings(self, settings: _Settings) -> None:
        self._settings = settings

    def set_weather(self, weather: WeatherParameters) -> None:
        self.weather = weather

    # --- stepping ---
    def tick(self) -> None:
        self.ticks += 1
        if self.scripted_collisions and not self._collisions_emitted:
            self._collisions_emitted = True
            for actor in self._actors:
                if actor.type_id == "sensor.other.collision" and actor.listener:
                    for _ in range(self.scripted_collisions):
                        actor.listener(object())


class TrafficManager:
    """Records traffic-manager commands issued by the cut-in executor."""

    def __init__(self):
        self.speed_differences: list[tuple[int, float]] = []
        self.lane_changes: list[tuple[int, bool]] = []

    def vehicle_percentage_speed_difference(self, actor: Actor, percentage: float) -> None:
        self.speed_differences.append((actor.id, percentage))

    def force_lane_change(self, actor: Actor, to_left: bool) -> None:
        self.lane_changes.append((actor.id, to_left))


class Client:
    """A fake client that hands out a single shared :class:`World`."""

    def __init__(self, world: Optional[World] = None):
        self._world = world or World()
        self._tm = TrafficManager()

    def set_timeout(self, timeout: float) -> None:
        self.timeout = timeout

    def get_server_version(self) -> str:
        return "0.9.15-fake"

    def get_client_version(self) -> str:
        return "0.9.15-fake"

    def get_world(self) -> World:
        return self._world

    def get_trafficmanager(self) -> TrafficManager:
        return self._tm


def build_module() -> ModuleType:
    """Assemble a module object that can stand in for ``carla``.

    Returns:
        ModuleType: A module exposing the fake CARLA types, suitable for
        insertion into ``sys.modules["carla"]``.
    """
    module = ModuleType("carla")
    for name in (
        "Location",
        "Vector3D",
        "Rotation",
        "Transform",
        "WeatherParameters",
        "VehicleControl",
        "WheelPhysicsControl",
        "VehiclePhysicsControl",
        "Client",
        "World",
        "TrafficManager",
    ):
        setattr(module, name, globals()[name])
    return module
