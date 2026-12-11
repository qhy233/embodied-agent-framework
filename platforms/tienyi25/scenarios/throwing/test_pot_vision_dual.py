"""头部 + 左腕 RGB-D 壶口识别测试；只读相机与机器人状态，不使能或移动机械臂。"""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path

import numpy as np

from pot_vision import get_pot_opening_observation
from xrocs.core.config_loader import ConfigLoader
from xrocs.entity.station.TienYi2Pro.tienyi2_pro_ros2_station import (
    TienYi2ProRos2Station,
)
from xrocs.utils.path_manager import path_manager


def _print_result(label: str, result: dict) -> np.ndarray | None:
    """打印一路相机的识别结果；失败时返回 None。"""
    print(f"\n[{label}] camera_key={result.get('camera_key')}", flush=True)
    if result.get("status") != "ok":
        print(f"status: failed  error: {result.get('error', '未知错误')}", flush=True)
        for item in result.get("failed_frames", []):
            print(f"  frame {item['frame']}: {item['error']}", flush=True)
        return None

    pot = result["pot"]
    opening = result["pot_opening"]
    xyz = np.asarray(result["opening_waist_xyz"], dtype=np.float64)
    print("status: ok", flush=True)
    print("pot bbox:", [round(float(v), 3) for v in pot["bbox_xyxy"]], flush=True)
    print("pot confidence:", round(float(pot["confidence"]), 4), flush=True)
    print(
        "pot_opening bbox:",
        [round(float(v), 3) for v in opening["bbox_xyxy"]],
        flush=True,
    )
    print("pot_opening confidence:", round(float(opening["confidence"]), 4), flush=True)
    print(
        "opening UVD [px,px,m]:",
        [round(float(v), 6) for v in result["opening_uvd"]],
        flush=True,
    )
    print(
        "opening WAIST_YAW_LINK [x,y,z] m:",
        [round(float(v), 6) for v in xyz],
        flush=True,
    )
    print("depth source:", result["depth_source"], flush=True)
    print("horizontal range [m]:", round(math.hypot(xyz[0], xyz[1]), 6), flush=True)
    print(
        "azimuth [deg]:",
        round(math.degrees(math.atan2(xyz[1], xyz[0])), 4),
        flush=True,
    )
    failed = result.get("failed_frames", [])
    print("failed frames:", f"{len(failed)} 帧" if failed else "无", flush=True)
    return xyz


def main() -> None:
    config = ConfigLoader(path_manager.config_toml_path).get_config()
    station = TienYi2ProRos2Station(
        robot_dict=config.get("robot", {}),
        camera_dict=config.get("camera", {}),
        hand_dict=config.get("hand", {}),
        force_sensor_dict=config.get("force_sensor", {}),
        control_rate_hz=config.get("basic", {}).get("control_rate_hz", 100),
    )
    output_dir = (
        Path.home()
        / "eai"
        / "pot_vision_dual_tests"
        / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    try:
        input(
            "本测试读取头部和左腕相机，并读取左臂关节状态；不会使能或移动机械臂。"
            "确认两路相机都能看到壶、左臂已静止后按 Enter："
        )
        observation = get_pot_opening_observation(station, output_dir=output_dir)
        head_xyz = _print_result("头部相机", observation["head_observation"])
        hand_xyz = _print_result("左腕相机", observation["hand_observation"])
        if head_xyz is not None and hand_xyz is not None:
            difference = hand_xyz - head_xyz
            print("\n[两路结果对比]", flush=True)
            print(
                "hand - head [dx,dy,dz] m:",
                [round(float(v), 6) for v in difference],
                flush=True,
            )
            print(
                "3D distance [m]:",
                round(float(np.linalg.norm(difference)), 6),
                flush=True,
            )
        print(f"\n调试输出：{output_dir}", flush=True)
        print(f"腕部输出：{output_dir / 'hand'}", flush=True)
    except RuntimeError as error:
        print(f"识别失败：{error}", flush=True)
        print(f"失败诊断目录：{output_dir}", flush=True)
        raise
    finally:
        station.shutdown()


if __name__ == "__main__":
    main()
