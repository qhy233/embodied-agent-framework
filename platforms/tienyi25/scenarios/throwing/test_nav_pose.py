"""导航位姿体检：不移动机器人，只比对 SLAM 实测位姿与拓扑图节点的期望位姿。

moveTo(..., correct=True) 报 "arrival error exceeds the move_by correction range"
时先跑这个脚本，用来区分两种成因：

  1. 图与地图没对上——机器人开机时不在 start_point，但 NavigationGraph 构造时
     无条件认定自己在 start_point，于是整条路线带着一个恒定平移偏置执行；
  2. 底盘真的没走到——定位丢失、动作被拒或轮子打滑。

判据：把机器人手动摆到 start_point 后运行，若"实测 vs start_point"仍有大偏差，
就是成因 1；若偏差很小，说明起点没问题，故障出在移动过程中。
"""

import math

import settings
from navigation import NavigationGraph
from navigation.knewbot_chassis_controller_http import KnewbotChassisController


if __name__ == "__main__":
    navigation_config = settings.TASK["navigation"]
    controller = KnewbotChassisController()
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
        print(f"当前地图 {controller.get_current_map()}", flush=True)
        print(f"定位状态 {controller.get_localization_status()}", flush=True)
        print(f"定位正常 {controller.is_localized()}", flush=True)

        # 构造后状态即为 initial_node 上的 AT_NODE，getStateError 直接给出实测与期望的对比
        diagnostics = navigation.getStateError()
        actual = diagnostics["actual_map_pose"]
        print(
            f"\n实测地图位姿 x={actual['x_m']:.3f} y={actual['y_m']:.3f}"
            f" yaw={math.degrees(actual['yaw_rad']):.2f} deg"
            f" 置信度={actual.get('confidence')}",
            flush=True,
        )
        print(
            f"图认为在 {diagnostics['node']}："
            f"位置差 {diagnostics['position_error_m']:.3f} m、"
            f"航向差 {diagnostics['yaw_error_deg']:.2f} deg",
            flush=True,
        )

        print("\n各节点期望地图位姿与实测的距离：", flush=True)
        for name in navigation.node_order:
            expected = navigation.getNodeMapPose(name)
            distance = math.hypot(
                actual["x_m"] - expected["x_m"], actual["y_m"] - expected["y_m"]
            )
            yaw_diff = math.degrees(actual["yaw_rad"] - expected["yaw_rad"])
            print(
                f"  {name:<12} 期望 x={expected['x_m']:7.3f} y={expected['y_m']:7.3f}"
                f" yaw={math.degrees(expected['yaw_rad']):7.2f} deg"
                f"   距离 {distance:6.3f} m   航向差 {(yaw_diff + 180) % 360 - 180:7.2f} deg",
                flush=True,
            )

        nearest = min(
            navigation.node_order,
            key=lambda name: math.hypot(
                actual["x_m"] - navigation.getNodeMapPose(name)["x_m"],
                actual["y_m"] - navigation.getNodeMapPose(name)["y_m"],
            ),
        )
        print(f"\n离实测位姿最近的节点是 {nearest}", flush=True)
        if diagnostics["position_error_m"] > 0.15:
            print(
                "位置差已超过 move_by 修正上限 0.15 m，"
                f"moveTo(correct=True) 必然抛错。把机器人摆回 {diagnostics['node']} "
                "再跑，或用 recoverState() / adoptMeasuredNodeState() 重新认领节点。",
                flush=True,
            )
    finally:
        navigation.close()
