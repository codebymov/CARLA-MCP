"""CARLA client connection management.

This module owns the single side effect that the rest of the package depends
on: importing the ``carla`` Python binding and opening a connection to a
running simulator. The import is performed defensively so that the primitives
and their validators can be unit-tested without the simulator installed.

Attributes:
    CARLA_AVAILABLE (bool): True if the ``carla`` package imported successfully.
        When False, :func:`get_client` raises and the package runs in dry-run
        mode (validation only, no execution).
"""

from __future__ import annotations

import logging

from . import config

logger = logging.getLogger(__name__)

try:
    import carla

    CARLA_AVAILABLE = True
except ImportError:
    carla = None  # type: ignore[assignment]
    CARLA_AVAILABLE = False
    logger.warning("carla package not found — executor running in dry-run mode")


def get_client() -> "carla.Client":
    """Open and return a connected CARLA client.

    The client is verified by fetching the server version, which raises if the
    simulator is unreachable within :data:`carlamcp.config.CARLA_TIMEOUT`.

    Returns:
        carla.Client: A client connected to the configured host and port.

    Raises:
        RuntimeError: If the ``carla`` package is not installed, or if the
            simulator cannot be reached.
    """
    if not CARLA_AVAILABLE:
        raise RuntimeError(
            "carla package not installed. Run: pip install carla==0.9.15"
        )
    client = carla.Client(config.CARLA_HOST, config.CARLA_PORT)
    client.set_timeout(config.CARLA_TIMEOUT)
    # Ping by fetching the server version — raises if not reachable.
    _ = client.get_server_version()
    return client
