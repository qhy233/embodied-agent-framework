"""集中加载天轶2Pro投壶任务所需的全部配置文件。"""

from __future__ import annotations

import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "config"
RUNTIME_DIR = ROOT / "runtime"


CAMERA_CALIBRATION_PATH = Path("/home/robot/Documents/camera_calibration/camera_calibration.json")


def _load(relative: str) -> dict:
    return json.loads((CONFIG_DIR / relative).read_text(encoding="utf-8"))


def _load_absolute(path) -> dict:
    """按绝对路径加载配置，用于跑机上由标定工具直接写出、不进仓库的文件。"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


TASK = _load("task.json")
_PRESETS = _load("presets.json")
PRESETS = _PRESETS["poses"]
HANDS = _PRESETS["hand"]
_CAMERAS = _load_absolute(CAMERA_CALIBRATION_PATH)["cameras"]
CAMERA = _CAMERAS["head"]
HAND_CAMERA = _CAMERAS["hand_left"]


def prepare_route() -> Path:
    """把路线与拓扑图复制到 runtime，避免导航回写污染 config 目录。"""
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    route_path = RUNTIME_DIR / "touhu.runtime.navigation.json"
    shutil.copy2(CONFIG_DIR / "touhu.navigation.json", route_path)
    shutil.copy2(
        CONFIG_DIR / "touhu.navigation.graph.json",
        route_path.with_name(f"{route_path.stem}.graph.json"),
    )
    return route_path


# def prepare_route() -> Path:
#     """把路线与拓扑图复制到 runtime，避免导航回写污染 config 目录。"""
#     RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
#     route_path = RUNTIME_DIR / "touhu_train.runtime.navigation.json"
#     shutil.copy2(CONFIG_DIR / "touhu_train.navigation.json", route_path)
#     shutil.copy2(
#         CONFIG_DIR / "touhu_train.navigation.graph.json",
#         route_path.with_name(f"{route_path.stem}.graph.json"),
#     )
#     return route_path
