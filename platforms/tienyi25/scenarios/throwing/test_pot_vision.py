"""真实头部 RGB-D 壶口识别测试；不使能或移动机械臂。"""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path

from deproject import deproject_uvd
from pot_vision import get_pot_opening_observation
from xrocs.core.config_loader import ConfigLoader
from xrocs.entity.station.TienYi2Pro.tienyi2_pro_ros2_station import TienYi2ProRos2Station
from xrocs.utils.path_manager import path_manager


def main() -> None:
    config = ConfigLoader(path_manager.config_toml_path).get_config()
    station = TienYi2ProRos2Station(
        robot_dict=config.get("robot", {}),
        camera_dict=config.get("camera", {}),
        hand_dict=config.get("hand", {}),
        force_sensor_dict=config.get("force_sensor", {}),
        control_rate_hz=config.get("basic", {}).get("control_rate_hz", 100),
    )
    output_dir = Path.home() / "eai" / "pot_vision_tests" / datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        input("本测试只读取头部相机，不使能或移动机械臂。确认机器人处于真实投箭视角后按 Enter：")
        observation = get_pot_opening_observation(station, output_dir=output_dir)
        waist = deproject_uvd(station, observation["opening_uvd"])
        print("pot bbox:", [round(v, 3) for v in observation["pot"]["bbox_xyxy"]])
        print("pot confidence:", round(observation["pot"]["confidence"], 4))
        print("pot_opening bbox:", [round(v, 3) for v in observation["pot_opening"]["bbox_xyxy"]])
        print("pot_opening confidence:", round(observation["pot_opening"]["confidence"], 4))
        print("opening UVD [px,px,m]:", [round(v, 6) for v in observation["opening_uvd"]])
        print("depth source:", observation["depth_source"])
        print("opening WAIST_YAW_LINK [x,y,z,qx,qy,qz,qw]:", [round(float(v), 6) for v in waist])
        # 水平距与方位是 aim 直接用的两个量，顺手打出来便于和参考点对照
        print("horizontal range R [m]:", round(math.hypot(float(waist[0]), float(waist[1])), 6))
        print("azimuth alpha [deg]:", round(math.degrees(math.atan2(float(waist[1]), float(waist[0]))), 4))
        failed = observation["failed_frames"]
        print("failed frames:", f"{len(failed)} 帧" if failed else "无")
        for item in failed:
            print(f"  frame {item['frame']}: {item['error']}")
        print("debug output:", output_dir)
    except RuntimeError as error:
        print(f"识别失败：{error}", flush=True)
        print(f"失败诊断已存至：{output_dir}", flush=True)
        print("  rgb_raw.jpg 原图  rgb_failed.jpg 全类别标注图  failure.json 逐帧原因", flush=True)
        raise
    finally:
        station.shutdown()


if __name__ == "__main__":
    main()
