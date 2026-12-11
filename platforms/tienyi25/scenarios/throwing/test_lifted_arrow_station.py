#!/usr/bin/env python3
"""用真实 Station 测试箭羽最高点和箭杆方向识别。"""

import numpy as np
from xrocs.core.config_loader import ConfigLoader
from xrocs.entity.station.TienYi2Pro.tienyi2_pro_ros2_station import (
    TienYi2ProRos2Station,
)
from xrocs.utils.path_manager import path_manager

from lifted_arrow_station import OUTPUT_FRAME, get_lifted_arrow_axis


if __name__ == "__main__":
    # Station 初始化是项目中的固定模板；本测试不发送任何运动命令。
    config = ConfigLoader(path_manager.config_toml_path).get_config()
    robot_station = TienYi2ProRos2Station(
        robot_dict=config.get("robot", {}),
        camera_dict=config.get("camera", {}),
        hand_dict=config.get("hand", {}),
        force_sensor_dict=config.get("force_sensor", {}),
        control_rate_hz=config.get("basic", {}).get("control_rate_hz", 100),
    )

    try:
        # 输出：[x, y, z, dx, dy, dz]
        # 前三项：waist_yaw_link 下的箭羽最高点，单位米。
        # 后三项：从红色箭羽指向黑色箭杆的三维单位向量。
        arrow = get_lifted_arrow_axis(robot_station)
        print(
            f"ARROW_AXIS {OUTPUT_FRAME} [x,y,z,dx,dy,dz] = "
            f"{np.round(arrow, 6).tolist()}",
            flush=True,
        )
    finally:
        robot_station.shutdown()
