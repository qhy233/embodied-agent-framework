"""交互式测试 count=4、3、2、1 时的箭羽视觉选择结果。

脚本只读取头部 RGB-D 相机，不使能机械臂，也不发送任何运动或手部指令。
每个 count 测试前都需要按 Enter，并将图像和 JSON 保存到独立子目录。
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from feather_vision import get_feather_uvd, yolo_init
import settings


COUNTS = (4, 3, 2, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="依次交互测试 count=4、3、2、1 的箭羽视觉选择"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="结果根目录；默认为 ~/eai/feather_vision_count_tests/<时间戳>",
    )
    return parser.parse_args()


def default_output_dir() -> Path:
    return (
        Path.home()
        / "eai"
        / "feather_vision_count_tests"
        / datetime.now().strftime("%Y%m%d_%H%M%S")
    )


def main() -> int:
    args = parse_args()
    output_root = (args.output_dir or default_output_dir()).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    # 延迟导入机器人 SDK，便于在开发机上执行 --help 和语法检查。
    from xrocs.core.config_loader import ConfigLoader
    from xrocs.entity.station.TienYi2Pro.tienyi2_pro_ros2_station import (
        TienYi2ProRos2Station,
    )
    from xrocs.utils.path_manager import path_manager
    from deproject import deproject_uvd

    config = ConfigLoader(path_manager.config_toml_path).get_config()
    station = TienYi2ProRos2Station(
        robot_dict=config.get("robot", {}),
        camera_dict=config.get("camera", {}),
        hand_dict=config.get("hand", {}),
        force_sensor_dict=config.get("force_sensor", {}),
        control_rate_hz=float(settings.TASK["station"]["control_rate_hz"]),
    )

    failed_counts: list[int] = []
    try:
        print("安全说明：本脚本只读取头部相机，不使能或移动机械臂。", flush=True)
        print(
            f"选择模式：{settings.TASK['feather_vision']['selection_mode']}",
            flush=True,
        )
        print(f"结果根目录：{output_root}", flush=True)
        print("正在加载箭羽模型……", flush=True)
        yolo_init()

        for index, count in enumerate(COUNTS, start=1):
            count_dir = output_root / f"count_{count}"
            count_dir.mkdir(parents=True, exist_ok=True)
            input(
                f"\n[{index}/{len(COUNTS)}] 即将测试 count={count}。"
                "确认画面和箭羽位置后按 Enter 开始："
            )
            print(f"开始识别：count={count}", flush=True)
            try:
                uvd = get_feather_uvd(
                    station,
                    output_dir=count_dir,
                    count=count,
                )
                waist_pose = deproject_uvd(station, uvd)
                print(
                    "识别成功，箭羽 UVD [px, px, m]："
                    f"{[round(float(value), 6) for value in uvd]}",
                    flush=True,
                )
                print(
                    "箭羽 WAIST_YAW_LINK [x,y,z,qx,qy,qz,qw]："
                    f"{[round(float(value), 6) for value in waist_pose]}",
                    flush=True,
                )
                print(f"请查看标注图：{count_dir / 'rgb_target.jpg'}", flush=True)
                print(
                    f"请查看详细数据：{count_dir / 'selection_debug.json'}",
                    flush=True,
                )
            except Exception as error:
                failed_counts.append(count)
                print(f"count={count} 识别失败：{error}", flush=True)
                print(f"请查看失败诊断：{count_dir}", flush=True)

        print("\n全部 count 测试完成。", flush=True)
        if failed_counts:
            print(f"识别失败的 count：{failed_counts}", flush=True)
            return 1
        return 0
    finally:
        station.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
