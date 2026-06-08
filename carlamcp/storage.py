"""Persistence for scenario manifests — the export / replay layer.

Validated manifests are saved as plain JSON so that a scenario produced
zero-shot from a prompt can be re-run later, shared, version-controlled, or fed
into downstream pipelines (for example, scenario inpainting / augmentation).
Saving and loading both round-trip through Pydantic validation, so a stored
spec is guaranteed to satisfy the same constraints as a freshly generated one.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from .config import SCENARIO_DIR
from .primitives import ScenarioManifest

logger = logging.getLogger(__name__)


def _resolve_path(name_or_path: str, *, base: Path = SCENARIO_DIR) -> Path:
    """Resolve a scenario name or path to a concrete ``.json`` file path.

    A bare name (no directory, no suffix) is placed under ``base`` and given a
    ``.json`` suffix; anything else is treated as an explicit path.

    Args:
        name_or_path (str): A short name (e.g. ``"rainy_cutin"``) or a path.
        base (Path): Directory used for bare names. Defaults to
            :data:`carlamcp.config.SCENARIO_DIR`.

    Returns:
        Path: The resolved file path.
    """
    path = Path(name_or_path)
    if path.suffix == "" and path.parent == Path("."):
        return base / f"{path.name}.json"
    return path


def save_manifest(manifest: ScenarioManifest, name_or_path: str) -> Path:
    """Serialise a manifest to a JSON file.

    Args:
        manifest (ScenarioManifest): The validated manifest to save.
        name_or_path (str): A short name (stored under
            :data:`carlamcp.config.SCENARIO_DIR`) or an explicit ``.json`` path.

    Returns:
        Path: The path the manifest was written to.
    """
    path = _resolve_path(name_or_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.model_dump(), indent=2), encoding="utf-8")
    logger.info("Saved scenario manifest to %s", path)
    return path


def load_manifest(name_or_path: str) -> ScenarioManifest:
    """Load and re-validate a manifest from a JSON file.

    Args:
        name_or_path (str): A short name (resolved under
            :data:`carlamcp.config.SCENARIO_DIR`) or an explicit path.

    Returns:
        ScenarioManifest: The validated manifest.

    Raises:
        FileNotFoundError: If the file does not exist.
        pydantic.ValidationError: If the stored data fails validation.
    """
    path = _resolve_path(name_or_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    return ScenarioManifest(**data)
