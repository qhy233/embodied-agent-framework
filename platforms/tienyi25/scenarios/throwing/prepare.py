"""轮式投壶机器人（天轶2Pro）任务主流程。

任务 1：从箭箱中识别并取出单支箭，抽箭后可选做胸前换手。
任务 2：携带箭移动到投掷位置。
任务 3：完成投掷并恢复初始状态，循环下一轮。

换手节点尚未录制（config/presets.json 的 handover_nodes 为空），当前仍是右手
直接从箭箱抓取并投掷；录制后主流程会自动在抽箭与携箭移动之间插入换手阶段。
"""

from datetime import datetime
from pathlib import Path
import time

import settings
from arm_motion import (
    current_left_tool,
    direct_act_joints,
    direct_act_tcp,
    moveit_cartesians,
    moveit_joints,
    wait_left_arm_stopped,
    wait_right_arm_stopped
)
from navigation import NavigationGraph
from xrocs.common.data_type import Rotation
from xrocs.core.config_loader import ConfigLoader
from xrocs.entity.station.TienYi2Pro.tienyi2_pro_ros2_station import TienYi2ProRos2Station
from xrocs.utils.path_manager import path_manager
import numpy as np
import tool_frame

_JOINT_TOLERANCE_RAD = 0.05
# 底盘校正里 base←waist_yaw_link 的旋转怎么取：
#   True  走 TF，用实测关节状态，含腿俯仰带来的躯干倾斜，但依赖 URDF 的 base 与
#         底盘 moveBy 的体坐标系对齐——首次上机需验证方向
#   False 按指令腰角生成纯 z 旋转，假设躯干直立、腰角等于指令值
_BASE_CORRECTION_USE_TF = True
_RIGHT_GRASP_ALONG_SHAFT_M = 0.17
# 抓取前的接近点：从抓点沿工具 z 轴退开这么远，再直线进到抓点
_RIGHT_APPROACH_ALONG_Z_M = 0.10

def mkdir_eai_run_dir() -> Path:
    """在 ~/eai 下按当前时间新建本次运行的识别图目录。"""
    run_dir = Path.home() / "eai" / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"识别图保存目录：{run_dir}", flush=True)
    return run_dir


def warn_if_failed(succeeded: bool, step_desc: str) -> None:
    """动作未成功时打印警告，由操作员在下一次确认时决定是否继续。"""
    if not succeeded:
        input(f"警告：{step_desc}未成功完成，请检查机器人状态后按 Enter 继续：")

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
    eai_run_dir = mkdir_eai_run_dir()
    # 初始化：机器人、相机、机械臂、灵巧手与 MoveIt 控制服务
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
    robot.mc.enable_arm(timeout_sec=3.0)
    robot.mc.set_param(node_name="endpose_single_arm_qp_L_controller", parameter_name="redundant_degrees_weight", value=0.0, timeout_sec=3.0)
    robot.mc.set_param(node_name="endpose_single_arm_qp_R_controller", parameter_name="redundant_degrees_weight", value=0.0, timeout_sec=3.0)
    robot.mc.set_param(node_name="endpose_single_arm_qp_L_controller", parameter_name="vel_limits", value=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], timeout_sec=3.0)
    robot.mc.set_param(node_name="endpose_single_arm_qp_R_controller", parameter_name="vel_limits", value=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], timeout_sec=3.0)
    robot.mc.set_param(node_name="endpose_single_arm_qp_L_controller", parameter_name="acc_limits", value=[10.5, 10.5, 10.5, 10.5, 10.5, 10.5, 10.5], timeout_sec=3.0)
    robot.mc.set_param(node_name="endpose_single_arm_qp_R_controller", parameter_name="acc_limits", value=[10.5, 10.5, 10.5, 10.5, 10.5, 10.5, 10.5], timeout_sec=3.0)
    robot.mc.set_param(node_name="endpose_single_arm_qp_L_controller", parameter_name="dis_err_bound", value=0.5, timeout_sec=3.0)
    robot.mc.set_param(node_name="endpose_single_arm_qp_R_controller", parameter_name="dis_err_bound", value=0.5, timeout_sec=3.0)
    robot.mc.set_param(node_name="endpose_single_arm_qp_L_controller", parameter_name="dis_err_bound", value=0.5, timeout_sec=3.0)
    grasp_config = settings.TASK["grasp"]
    ready = settings.PRESETS["ready"]
    pregrasp = settings.PRESETS["grasp"]
    navigation_config = settings.TASK["navigation"]
    navigation = NavigationGraph(
        settings.prepare_route(),
        initial_node=navigation_config["initial_node"],
        navigation_mode="move_by",
        linear_speed=navigation_config["linear_speed_m_s"],
        angular_speed=navigation_config["angular_speed_rad_s"],
        compress_path=False,
    )

    try:
        """
        准备
        """

        # 0.1、回零

        input("即将执行：双臂到取箭准备位，确认安全后按 Enter 继续；Ctrl+C 终止：")
        succeeded = direct_act_joints(
            robot_station,
            "left",
            settings.PRESETS["begin"]["left_arm"],
        )
        succeeded = direct_act_joints(
            robot_station,
            "right",
            settings.PRESETS["begin"]["right_arm"],
        )
        warn_if_failed(succeeded, "双臂到取箭准备位")


        input("即将执行：腰腿/头部回零，确认安全后按 Enter 继续；Ctrl+C 终止：")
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

        for i in range (5):
            robot_station.execute_action(
                {"hand": {"position": {"left": settings.HANDS["left_feather_open"]}}}
            )
            time.sleep(0.2)

        # 调整腰部并降低身体高度，完整面向箭箱
        input("即将执行：调整腰部并降低身体高度，完整面向箭箱")
        robot_station.execute_action(
            {
                "body": {
                    "height": [grasp_config["body_height_grasp"]],
                    "pitch": [0.0],
                },
                "waist": {"position": [settings.PRESETS["waist_face_box"][0]]},
            }
        )
        time.sleep(5)
           
    finally:
        navigation.close()
        robot_station.shutdown()
