"""把 start_point 锚定到 SLAM 地图：一次性标定，把实测位姿写进路线 JSON。

拓扑图里的节点是逻辑坐标（start_point 定义为原点），底盘给的是地图坐标。两者之
间差一个固定的刚体变换，由路线 JSON 的 map_context.initial_map_pose 描述。当这
一项缺失时，scene_adapter 会退化成"直接拿锚点的逻辑位姿当地图位姿"，等价于假定
SLAM 地图原点恰好落在 start_point 上——这个假定几乎总是不成立，后果是所有
moveTo(..., correct=True) 都会报 arrival error exceeds the move_by correction range。

用法：把机器人**物理上**摆到 start_point（就是当初录路线时的起点，朝向也要一致），
运行本脚本确认写入。写入的是 config 目录，属于标定成果，需要长期保留；换地图、
重建地图或挪动起点后必须重跑。
"""

import json
import math

import settings
from navigation import NavigationGraph
from navigation.knewbot_chassis_controller_http import KnewbotChassisController


if __name__ == "__main__":
    navigation_config = settings.TASK["navigation"]
    controller = KnewbotChassisController()

    if not controller.is_localized():
        raise SystemExit("底盘定位未就绪，先 recover_localization 再标定")
    pose = controller.get_pose()
    map_name = controller.get_current_map()["map_name"]
    print(
        f"当前地图 {map_name}\n"
        f"实测位姿 x={pose['x_m']:.4f} y={pose['y_m']:.4f}"
        f" yaw={math.degrees(pose['yaw_rad']):.3f} deg",
        flush=True,
    )

    input(
        f"确认机器人此刻正停在 {navigation_config['initial_node']} 上（位置与朝向都对），"
        "按 Enter 写入标定；Ctrl+C 放弃："
    )

    route_path = settings.CONFIG_DIR / settings.prepare_route().name.replace(".runtime", "")
    route = json.loads(route_path.read_text(encoding="utf-8"))
    route["map_context"] = {
        "current_map_response": {"map_name": map_name},
        "initial_map_pose": {
            "x_m": float(pose["x_m"]),
            "y_m": float(pose["y_m"]),
            "yaw_rad": float(pose["yaw_rad"]),
        },
    }
    route_path.write_text(
        json.dumps(route, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"已写入 {route_path}", flush=True)

    # 用新标定重建一次图，残差应当接近 0，否则说明写入没生效
    navigation = NavigationGraph(
        settings.prepare_route(),
        controller=controller,
        initial_node=navigation_config["initial_node"],
        navigation_mode="move_by",
        linear_speed=navigation_config["linear_speed_m_s"],
        angular_speed=navigation_config["angular_speed_rad_s"],
        compress_path=False,
    )
    try:
        diagnostics = navigation.getStateError()
        print(
            f"标定后自检：位置差 {diagnostics['position_error_m'] * 1000:.0f} mm、"
            f"航向差 {diagnostics['yaw_error_deg']:.3f} deg",
            flush=True,
        )
        for name in navigation.node_order:
            expected = navigation.getNodeMapPose(name)
            print(
                f"  {name:<12} 地图位姿 x={expected['x_m']:7.3f} y={expected['y_m']:7.3f}"
                f" yaw={math.degrees(expected['yaw_rad']):7.2f} deg",
                flush=True,
            )
    finally:
        navigation.close()
