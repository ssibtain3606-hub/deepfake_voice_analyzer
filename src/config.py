"""Configuration loader and validation utilities for Deep Fake Voice Analyzer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# Resolve repository root relative to this file (src/config.py -> project root).
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "config.yaml"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load and return the YAML configuration dictionary.

    Parameters
    ----------
    config_path:
        Optional path to a YAML config file. Defaults to ``<repo>/config.yaml``.

    Returns
    -------
    dict[str, Any]
        Parsed configuration mapping.

    Raises
    ------
    FileNotFoundError
        If the configuration file does not exist.
    ValueError
        If the YAML file does not contain a dictionary at the root level.
    """
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_absolute() and not path.exists():
        # Allow running commands from subdirectories inside the repository.
        candidate = PROJECT_ROOT / path
        if candidate.exists():
            path = candidate

    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    if not isinstance(config, dict):
        raise ValueError(f"Expected YAML mapping at root of {path}, got {type(config).__name__}.")

    return config


def resolve_path(path_value: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve a path relative to the project root if it is not already absolute."""
    path = Path(path_value)
    if path.is_absolute():
        return path
    root = base_dir if base_dir is not None else PROJECT_ROOT
    return (root / path).resolve()


def get_expected_num_samples(config: dict[str, Any]) -> int:
    """Return the fixed clip length in samples implied by ``config['audio']``."""
    audio_cfg = config["audio"]
    return int(round(audio_cfg["sample_rate"] * audio_cfg["duration_seconds"]))
