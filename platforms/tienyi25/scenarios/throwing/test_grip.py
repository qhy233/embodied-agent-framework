from datetime import datetime
from pathlib import Path
import time

import numpy as np

import settings
import tool_frame
from arm_motion import direct_act_joints, direct_act_tcp, moveit_joints
from deproject import deproject_uvd
from feather_grasp import (
    describe_left_grasp_transform,
    grasp_and_lift_feather,
    plan_left_tool_steps,
)
from feather_vision import get_feather_uvd
from xrocs.core.config_loader import ConfigLoader
from xrocs.entity.station.TienYi2Pro.tienyi2_pro_ros2_station import TienYi2ProRos2Station
from xrocs.utils.path_manager import path_manager
from xrocs.tests.Touhu_tienyi2pro.xarm_body import publish_body_height_command
from xarm_body import publish_body_joint_command, publish_body_height_command

def joint_spd_from_delta(
    current_pos,
    target_pos,
    *,
    min_spd: float = 0.3,
    max_spd: float = 0.6,
) -> list[float]:
    """按 |Δpos| 同步缩放各关节 spd（仿照 _height_sync_spd），限幅到 [min_spd, max_spd]。"""
    n = len(target_pos)
    if current_pos is None:
        return [min_spd] * n
    if len(current_pos) != n:
        raise ValueError(
            f"current_pos 与 target_pos 长度不一致: {len(current_pos)} vs {n}"
        )

    delta = [abs(float(t) - float(c)) for c, t in zip(current_pos, target_pos)]
    moving = [d for d in delta if d > 0.0]
    if not moving:
        return [min_spd] * n

    sync_time = max(moving) / max_spd
    spd = []
    for d in delta:
        if d == 0.0:
            spd.append(min_spd)
        else:
            spd.append(min(max_spd, max(min_spd, d / sync_time)))
    return spd

def execute_synced_waist_leg_action(
    robot_station,
    action,
    *,
    min_spd: float = 0.3,
    max_spd: float = 0.6,
) -> None:
    """按位移同步腰和/或腿的速度执行动作，并恢复默认速度。

    max_spd / min_spd 透传给 joint_spd_from_delta，用于同步限幅。
    """
    waist_target = (action.get("waist") or {}).get("position")
    leg_target = (action.get("leg") or {}).get("position")
    if waist_target is None and leg_target is None:
        raise ValueError("action 必须包含 waist.position 或 leg.position")

    robot = robot_station.get_robot_handle().get("robot")
    waist_dof = len(waist_target) if waist_target is not None else 0
    leg_dof = len(leg_target) if leg_target is not None else 0
    current_pos = []
    target_pos = []
    current_missing = False

    if waist_target is not None:
        current_waist = robot.state.get_waist_pos_list()
        current_missing = current_waist is None
        if current_waist is not None:
            current_pos.extend(current_waist)
        target_pos.extend(waist_target)

    if leg_target is not None:
        current_leg = robot.state.get_leg_pos_list()
        current_missing = current_missing or current_leg is None
        if current_leg is not None:
            current_pos.extend(current_leg)
        target_pos.extend(leg_target)

    all_spd = joint_spd_from_delta(
        None if current_missing else current_pos,
        target_pos,
        min_spd=min_spd,
        max_spd=max_spd,
    )

    try:
        if waist_target is not None:
            robot.waist_ctrler.set_motor_config(spd=all_spd[:waist_dof])
        if leg_target is not None:
            robot.leg_ctrler.set_motor_config(spd=all_spd[waist_dof:])
        robot_station.execute_action(action)
        time.sleep(0.2)
    finally:
        if waist_target is not None:
            robot.waist_ctrler.set_motor_config(spd=[0.5, 0.3])
        if leg_target is not None:
            robot.leg_ctrler.set_motor_config(spd=[0.3] * leg_dof)


if __name__ == "__main__":
    # 初始化：站点与主流程一致，机械臂使能推迟到操作员确认之后
    config = ConfigLoader(path_manager.config_toml_path).get_config()
    robot_station = TienYi2ProRos2Station(
        robot_dict=config.get("robot", {}),
        camera_dict=config.get("camera", {}),
        hand_dict=config.get("hand", {}),
        force_sensor_dict=config.get("force_sensor", {}),
        control_rate_hz=config.get("basic", {}).get("control_rate_hz", 100),
    )
    time.sleep(1)
    robot = robot_station.get_robot_handle().get("robot")

    robot.mc.set_param(node_name="endpose_single_arm_qp_L_controller", parameter_name="redundant_degrees_weight", value=0.0, timeout_sec=3.0)
    robot.mc.set_param(node_name="endpose_single_arm_qp_R_controller", parameter_name="redundant_degrees_weight", value=0.0, timeout_sec=3.0)
    robot.mc.set_param(node_name="endpose_single_arm_qp_R_controller", parameter_name="acc_limits", value=[10.5, 10.5, 10.5, 10.5, 10.5, 10.5, 10.5], timeout_sec=3.0)
    robot.mc.set_param(node_name="endpose_single_arm_qp_L_controller", parameter_name="acc_limits", value=[10.5, 10.5, 10.5, 10.5, 10.5, 10.5, 10.5], timeout_sec=3.0)
    robot.mc.set_param(node_name="endpose_single_arm_qp_L_controller", parameter_name="dis_err_bound", value=0.5, timeout_sec=3.0)
    robot.mc.set_param(node_name="endpose_single_arm_qp_R_controller", parameter_name="dis_err_bound", value=0.5, timeout_sec=3.0)


    grasp_config = settings.TASK["grasp"]
    feather_config = settings.TASK["left_feather_grasp"]
    ready = settings.PRESETS["ready"]

    if 0:
        input("xarm 腰腿回零")
        execute_synced_waist_leg_action(
            robot_station,
            {
                "hand": {"position": {"left": [0.0]*6, "right": [0.0]*6}},
                "waist": {"position": [0.0, 0.0]},
                "leg": {"position": [0.0, 0.0]},
                "head": {"position": [0.0, 0.2, 0.0]},
            },
            min_spd=0.2,
            max_spd=0.5,
        )
        input("xarm action 归零")
        succeeded = direct_act_joints(
            robot_station,
            "right",
            [0.0, -0.08, 0.0, -0.16, -0.01, 0.0, 0.0],
        )
        succeeded = direct_act_joints(
            robot_station,
            "left",
            [0.0, 0.08, 0.0, -0.16, 0.01, 0.0, 0.0],
        )

        """
        任务1 从箭箱中识别并取出单支箭
        """
        # 1.1 初始化进入取箭区域：抓取手保持准备手型，双臂到安全位避免遮挡相机
        robot_station.execute_action(
            {"hand": {"position": {"left": settings.HANDS["left_feather_open"]}}}
        )
        input("即将执行：双臂到取箭准备位，确认安全后按 Enter 继续；Ctrl+C 终止：")
        # succeeded = moveit_joints(
        #     robot_station, left=ready["left_arm"], right=ready["right_arm"]
        # )
        succeeded = direct_act_joints(
            robot_station,
            "left",
            ready["left_arm"],
        )
        succeeded = direct_act_joints(
            robot_station,
            "right",
            ready["right_arm"],
        )
        input("即将执行：调整腰部并降低身体高度，完整面向箭箱")

        # publish_body_height_command(robot_station, height=grasp_config["body_height_grasp"], yaw=1.57, pitch=0.0)

        robot_station.execute_action(
            {
                "body": {
                    "height": [grasp_config["body_height_grasp"]],
                    "pitch": [0.0],
                },
                "waist": {"position": [settings.PRESETS["waist_face_box"][0]]},
            }
        )
        
    # # 开始
    # # 张开手，准备抓箭
    # robot_station.execute_action({"hand": {"position": {
    #     "left": settings.HANDS["left_feather_open"],
    #     "right": settings.HANDS["guide"],
    # }}})

    # # 左臂抬起  
    # input(f"换手位置：left arm 抬起")
    # succeeded = direct_act_joints(
    #     robot_station,
    #     "left",
    #     [-1.7198561429977417, 0.4363695979118347, -1.1107219457626343, -1.4606612920761108, 
    #     1.698404312133789, 0.3626905679702759, -0.15272696316242218]
    # )
    # input(f"左手抓箭")
    # robot_station.execute_action({"hand": {"position": {
    #     "left": settings.HANDS["left_feather_grip"],
    # }}})

    # input(f"换手位置：right arm 抬起")
    # succeeded = direct_act_joints(
    #     robot_station,
    #     "right",
    #     ready["right_arm"],
    # )
    # input(f"右手抓箭")
    # robot_station.execute_action({"hand": {"position": {
    #     "right": settings.HANDS["grip"],
    # }}})
    input("song kai ")
    robot_station.execute_action(
        {"hand": {"position": {"left": [0]*6}}}
    )
    input(f"手部动作1")
    robot_station.execute_action(
        {"hand": {"position": {"left": settings.HANDS["left_feather_grip"]}}}
    )
    time.sleep(0.5)
    robot_station.execute_action(
        {"hand": {"position": {"left": [700, 1000, 1000, 1000, 1000, 1000]}}}
    )
    # input("即将执行：腰部回零，确认安全后按 Enter 继续；Ctrl+C 终止：")
    # robot_station.execute_action(
    #             {
    #                 "body": {"height": [grasp_config["body_height_extract"]], "pitch": [0.0]},
    #                 "waist": {"position": [0.0]}
    #             }
    #         )
    # input("即将执行：腰部回零，确认安全后按 Enter 继续；Ctrl+C 终止：")
    # robot_station.execute_action(
    #             {
    #                 "body": {
    #                     "height": [grasp_config["body_height_grasp"]],
    #                     "pitch": [0.0],
    #                 },
    #                 "waist": {"position": [settings.PRESETS["waist_face_box"][0]]},
    #             }
    #         )



    """
    # #4 右手张开后分两段靠拢左手接箭：先到左手工具系 z-15、y-15 的侧下方，再横向
    # 对齐到 z-15、x/y 相同的正下方，最后闭合右手
    # """
    # # 相对左手工具点的两段偏移（米，waist_yaw_link 下）
    # approach_offset_m = np.array([0.0, -0.15, -0.15])
    # handover_offset_m = np.array([0.0, 0.0, -0.15])

    # left_tool = current_left_tool(robot_station)
    # # 工具 x 轴即箭杆方向：右手 x 对齐箭杆保证握在箭线上，绕 x 的滚转取最接近
    # # 右手已验证抓箭姿态的那一个，箭正好竖直时即退化为该姿态本身
    # arrow_axis = tool_frame.quat_to_matrix(left_tool[3:])[:, 0]
    # reference_z = tool_frame.quat_to_matrix(grasp_config["tool_rotation_xyzw"])[:, 2]
    # approach_axis = reference_z - float(np.dot(reference_z, arrow_axis)) * arrow_axis
    # approach_axis /= np.linalg.norm(approach_axis)
    # right_rotation = tool_frame.matrix_to_quat(
    #     np.column_stack([arrow_axis, np.cross(approach_axis, arrow_axis), approach_axis])
    # )
    # right_tool = tool_frame.load_tool("right")

    # # 4.1、分别算出两个状态的右手工具位姿
    # approach_tool_pose = np.concatenate(
    #     [left_tool[:3] + approach_offset_m, right_rotation]
    # )
    # handover_tool_pose = np.concatenate(
    #     [left_tool[:3] + handover_offset_m, right_rotation]
    # )

    # # 4.2、分别换算成右手 TCP 位姿
    # approach_tcp_pose = tool_frame.tcp_from_tool(approach_tool_pose, right_tool)
    # handover_tcp_pose = tool_frame.tcp_from_tool(handover_tool_pose, right_tool)

    # # 偏离箭线的垂直距离超过手指开合量就抓不到箭
    # approach_off_axis = (
    #     approach_offset_m - float(np.dot(approach_offset_m, arrow_axis)) * arrow_axis
    # )
    # handover_off_axis = (
    #     handover_offset_m - float(np.dot(handover_offset_m, arrow_axis)) * arrow_axis
    # )
    # print(f"左手工具位姿：{[round(float(v), 6) for v in left_tool]}", flush=True)
    # print(f"箭杆方向：{arrow_axis.round(6).tolist()}", flush=True)
    # print(f"侧下方 工具位姿={[round(float(v), 6) for v in approach_tool_pose]}", flush=True)
    # print(
    #     f"侧下方 TCP 位姿={[round(float(v), 6) for v in approach_tcp_pose]} "
    #     f"偏离箭线={np.linalg.norm(approach_off_axis):.4f} m",
    #     flush=True,
    # )
    # print(f"正下方 工具位姿={[round(float(v), 6) for v in handover_tool_pose]}", flush=True)
    # print(
    #     f"正下方 TCP 位姿={[round(float(v), 6) for v in handover_tcp_pose]} "
    #     f"偏离箭线={np.linalg.norm(handover_off_axis):.4f} m",
    #     flush=True,
    # )

    # # 4.3、右手先张开到引导手型，避免靠拢时撞到左手或箭
    # robot_station.execute_action(
    #     {"hand": {"position": {"right": settings.HANDS["guide"]}}}
    # )
    # time.sleep(0.5)

    # # 腰腿在 waist_yaw_link 上游，改身高不影响上面算好的目标
    # publish_body_height_command(robot_station, height=grasp_config["body_height_extract"], yaw=settings.PRESETS["waist_face_box"][0], pitch=0.0)

    # # 4.4、依次移动：先侧向让开下到位，再横向对齐进入换手位
    # input("右手工具点移动到左手侧下方")
    # warn_if_failed(
    #     direct_act_tcp(robot_station, "right", approach_tcp_pose.tolist()),
    #     "右手到侧下方",
    # )
    # input("右手工具点横向对齐到左手正下方")
    # warn_if_failed(
    #     direct_act_tcp(robot_station, "right", handover_tcp_pose.tolist()),
    #     "右手到换手位",
    # )

    # # 4.5、闭合右手接住箭杆
    # input("右手闭合接住箭杆")
    # robot_station.execute_action(
    #     {"hand": {"position": {"right": settings.HANDS["grip"]}}}
    # )
    # time.sleep(0.5)
    # print("左手箭羽抓取分步调试完成", flush=True)
