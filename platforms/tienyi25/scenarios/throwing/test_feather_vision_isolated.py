"""只测试头部 RGB-D 箭羽视觉识别。

本脚本不使能机械臂、不下发任何运动或手部指令。识别成功与失败都会在
输出目录保存图像和 JSON 诊断结果。
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from feather_vision import get_feather_uvd
import settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="只读头部相机测试箭羽视觉选择")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="结果目录；默认为 ~/eai/feather_vision_tests/<时间戳>",
    )
    parser.add_argument(
        "--no-prompt",
        action="store_true",
        help="不等待 Enter，启动后立即识别",
    )
    return parser.parse_args()


def default_output_dir() -> Path:
    return (
        Path.home()
        / "eai"
        / "feather_vision_tests"
        / datetime.now().strftime("%Y%m%d_%H%M%S")
    )


def main() -> int:
    args = parse_args()
    output_dir = (args.output_dir or default_output_dir()).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # 机器人 SDK 只在实际运行视觉测试时导入，便于在开发机上查看 --help。
    from xrocs.core.config_loader import ConfigLoader
    from xrocs.entity.station.TienYi2Pro.tienyi2_pro_ros2_station import (
        TienYi2ProRos2Station,
    )
    from xrocs.utils.path_manager import path_manager

    config = ConfigLoader(path_manager.config_toml_path).get_config()
    station = TienYi2ProRos2Station(
        robot_dict=config.get("robot", {}),
        camera_dict=config.get("camera", {}),
        hand_dict=config.get("hand", {}),
        force_sensor_dict=config.get("force_sensor", {}),
        control_rate_hz=float(settings.TASK["station"]["control_rate_hz"]),
    )
    try:
        print("安全说明：本脚本只读取头部相机，不使能或移动机械臂。", flush=True)
        print(f"选择模式：{settings.TASK['feather_vision']['selection_mode']}", flush=True)
        print(f"结果目录：{output_dir}", flush=True)
        if not args.no_prompt:
            input("请摆放多支箭羽，确认相机画面后按 Enter 开始：")

        uvd = get_feather_uvd(station, output_dir=output_dir)
        print(
            "识别成功，箭羽 UVD [px, px, m]："
            f"{[round(float(value), 6) for value in uvd]}",
            flush=True,
        )
        print(f"请查看标注图：{output_dir / 'rgb_target.jpg'}", flush=True)
        print(f"请查看详细数据：{output_dir / 'target.json'}", flush=True)
        return 0
    except Exception as error:
        print(f"识别失败：{error}", flush=True)
        print(f"请查看失败诊断：{output_dir}", flush=True)
        return 1
    finally:
        station.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
