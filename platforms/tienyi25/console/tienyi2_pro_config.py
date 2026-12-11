#!/usr/bin/env python3
"""Shared configuration loader for TienYi 2.0 Pro helper scripts."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Mapping

import yaml


CONFIG_ENV = "TIENYI2_PRO_CONFIG"
DEFAULT_CONFIG_PATH = Path(__file__).with_name("tienyi2_pro_config.yaml")


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, Mapping)
        ):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _resolve_profile_paths(data: dict[str, Any], config_dir: Path) -> None:
    """Resolve known relative paths once, when loading the configuration."""
    profiles = data.get("profiles")
    if not isinstance(profiles, Mapping):
        return

    for profile in profiles.values():
        if not isinstance(profile, dict):
            continue
        motion = profile.get("motion")
        if not isinstance(motion, dict):
            continue
        urdf_path = motion.get("urdf_path")
        if not isinstance(urdf_path, str) or not urdf_path:
            continue
        path = Path(urdf_path).expanduser()
        if not path.is_absolute():
            path = (config_dir / path).resolve()
        motion["urdf_path"] = str(path)


def load_all(config_path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    path = Path(
        config_path
        or os.environ.get(CONFIG_ENV)
        or DEFAULT_CONFIG_PATH
    ).expanduser()

    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}

    if not isinstance(data, dict):
        raise ValueError("Top-level config must be a mapping")

    _resolve_profile_paths(data, path.resolve().parent)
    return data


def load_profile(
    profile: str,
    config_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    data = load_all(config_path)
    profiles = data.get("profiles", {})

    if not isinstance(profiles, Mapping):
        raise ValueError("Config key 'profiles' must be a mapping")

    if profile not in profiles:
        raise KeyError(f"Config profile not found: {profile}")

    common = data.get("common", {})
    selected = profiles[profile]

    if common is None:
        common = {}
    if selected is None:
        selected = {}

    if not isinstance(common, Mapping):
        raise ValueError("Config key 'common' must be a mapping")
    if not isinstance(selected, Mapping):
        raise ValueError(f"Config profile '{profile}' must be a mapping")

    return _deep_merge(dict(common), selected)


def station_kwargs(config: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "robot_dict": config.get("robot", {}),
        "camera_dict": config.get("camera", {}),
        "hand_dict": config.get("hand", {}),
        "force_sensor_dict": config.get("force_sensor", {}),
        "control_rate_hz": config.get("basic", {}).get("control_rate_hz", 100),
    }
