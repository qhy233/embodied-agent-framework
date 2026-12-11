"""视觉 JSON 配置加载。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .exceptions import VisionConfigurationError
from .models import WristCameraConfig


def load_vision_config(path: Path | str) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    document = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise VisionConfigurationError("vision config must be a JSON object")
    if int(document.get("schema_version", 0)) != 1:
        raise VisionConfigurationError("vision config schema_version must be 1")
    return document


def camera_config_from_mapping(document: Mapping[str, Any], arm: str) -> WristCameraConfig:
    try:
        camera = document["arms"][arm]
    except (KeyError, TypeError) as exc:
        raise VisionConfigurationError(f"vision arm {arm!r} is not configured") from exc
    return WristCameraConfig(
        arm=arm,
        color_topic=str(camera["color_topic"]),
        depth_topic=str(camera["depth_topic"]),
        camera_info_topic=str(camera["camera_info_topic"]),
        depth_scale_16u=float(camera.get("depth_scale_16u", 0.001)),
        timeout_sec=float(camera.get("timeout_sec", 5.0)),
    )


def aliases_from_mapping(document: Mapping[str, Any]) -> dict[str, str]:
    aliases = document.get("product_aliases", {})
    if not isinstance(aliases, dict):
        raise VisionConfigurationError("product_aliases must be an object")
    return {str(key): str(value) for key, value in aliases.items()}
