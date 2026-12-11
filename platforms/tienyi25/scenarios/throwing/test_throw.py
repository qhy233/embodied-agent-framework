from datetime import datetime
from pathlib import Path
import time

import settings
from arm_motion import direct_act_joints, direct_act_tcp, moveit_cartesians, moveit_joints
from arrow_grasp import compute_grip_waypoints, extract_arrow
from arrow_handover import handover, handover_nodes
from arrow_throw import throw_arrow
from arrow_vision import get_arrow_uvd, yolo_init
from deproject import deproject_uvd
from navigation import NavigationGraph
from xrocs.core.config_loader import ConfigLoader
from xrocs.entity.station.TienYi2Pro.tienyi2_pro_ros2_station import TienYi2ProRos2Station
from xrocs.utils.path_manager import path_manager
from xarm_body import publish_body_joint_command, publish_body_height_command

from feather_grasp import (
    describe_left_grasp_transform,
    plan_left_tool_steps,
)
from feather_vision import get_feather_uvd
import numpy as np
import tool_frame

_JOINT_TOLERANCE_RAD = 0.05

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

def confirm_action(description: str) -> None:
    """抓取序列内部每个动作前的人工确认。"""
    input(f"即将执行：{description}，确认安全后按 Enter 继续；Ctrl+C 终止：")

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


def warn_if_joints_missed(robot, step_desc: str, *, left=None, right=None) -> None:
    """关节运动报成功后复查实测关节，逐关节打印指令与实测的差。"""
    time.sleep(0.5)
    for side, commanded, read_actual in (
        ("左臂", left, robot.state.get_left_arm_pos_list),
        ("右臂", right, robot.state.get_right_arm_pos_list),
    ):
        if commanded is None:
            continue
        actual = read_actual()
        if actual is None or len(actual) != len(commanded):
            input(f"警告：{step_desc}后无法读取{side}实测关节，按 Enter 继续：")
            continue
        errors = [abs(float(a) - float(c)) for a, c in zip(actual, commanded)]
        worst = max(errors)
        if worst <= _JOINT_TOLERANCE_RAD:
            continue
        print(
            f"警告：{step_desc}报告成功但{side}未到位，"
            f"最大差 {worst:.4f} rad（{np.degrees(worst):.1f} deg）",
            flush=True,
        )
        print(f"  指令={[round(float(value), 4) for value in commanded]}", flush=True)
        print(f"  实测={[round(float(value), 4) for value in actual]}", flush=True)
        print(f"  逐关节差={[round(value, 4) for value in errors]}", flush=True)
        input("请检查机器人状态后按 Enter 继续：")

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
    robot.mc.set_param(node_name="endpose_single_arm_qp_R_controller", parameter_name="acc_limits", value=[10.5, 10.5, 10.5, 10.5, 10.5, 10.5, 10.5], timeout_sec=3.0)
    robot.mc.set_param(node_name="endpose_single_arm_qp_L_controller", parameter_name="acc_limits", value=[10.5, 10.5, 10.5, 10.5, 10.5, 10.5, 10.5], timeout_sec=3.0)
    robot.mc.set_param(node_name="endpose_single_arm_qp_L_controller", parameter_name="dis_err_bound", value=0.5, timeout_sec=3.0)
    robot.mc.set_param(node_name="endpose_single_arm_qp_R_controller", parameter_name="dis_err_bound", value=0.5, timeout_sec=3.0)


    grasp_config = settings.TASK["grasp"]
    ready = settings.PRESETS["ready"]
    navigation_config = settings.TASK["navigation"]
    navigation = NavigationGraph(
        settings.prepare_route(),
        initial_node=navigation_config["initial_node"],
        navigation_mode="move_by",
        linear_speed=navigation_config["linear_speed_m_s"],
        angular_speed=navigation_config["angular_speed_rad_s"],
        compress_path=False,
    )

    ready = settings.PRESETS["ready"]
    throw_ready = settings.PRESETS["throw_ready"]
    throw_vision = settings.PRESETS["throw_vision"]
    
    try:
        """
        准备
        """

        if 0:
        # 0.1、回零
            input("即将执行：双臂/腰腿/头部回零，确认安全后按 Enter 继续；Ctrl+C 终止：")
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
            time.sleep(3)

            input("xarm action arm 归零")
            succeeded = direct_act_joints(
                robot_station,
                "left",
                [0.0, 0.08, 0.0, -0.16, 0.01, 0.0, 0.0],
            )
            succeeded = direct_act_joints(
                robot_station,
                "right",
                [0.0, -0.08, 0.0, -0.16, -0.01, 0.0, 0.0],
            )
            warn_if_failed(succeeded, "双臂回零")

        

            # 防止碰撞，先回到 ready 位
            input("即将执行：回到 ready 位，确认安全后按 Enter 继续；Ctrl+C 终止：")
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

            input("即将执行：导航到箭箱前的取箭位置，确认安全后按 Enter 继续；Ctrl+C 终止：")
            navigation.moveTo("prepare", correct=False)

            input("面向投掷位")
            execute_synced_waist_leg_action(
                robot_station,
                {
                    "waist": {"position": settings.PRESETS["waist_face_pot"]},
                }
            )

        # 防止碰撞，先回到 ready 位
        succeeded = direct_act_joints(
            robot_station,
            "right",
            ready["right_arm"],
        )
        # 准备抓箭
        robot_station.execute_action(
                {"hand": {"position": {"right": settings.HANDS["guide"]}}}
            ) # 确保抓紧
        # 2.1 进入携箭安全姿态（投掷预备位），灵巧手持续保持抓取
        # input("5s 后抓箭")
        # time.sleep(5)
        for i in range(10):
            robot_station.execute_action(
                    {"hand": {"position": {"right": settings.HANDS["grip"]}}}
                ) # 确保抓紧
            time.sleep(0.1)
        # input("即将执行：导航到投掷位置")S
        # navigation.moveTo("tou", correct=False)

        # input("即将执行：进入投掷预备位，确认安全后按 Enter 继续；Ctrl+C 终止：")
        succeeded = direct_act_joints(
            robot_station,
            "left",
            throw_vision["left_arm"],
        )
        succeeded = direct_act_joints(
            robot_station,
            "right",
            throw_ready["right_arm"],
        )
        warn_if_failed(succeeded, "进入投掷预备位")

        time.sleep(1)

        """
        任务3 完成投掷并恢复初始状态
        """
        # 3.1 执行预设甩臂轨迹，灵巧手在预设释放时刻松开箭
        # 投掷走 xrocs 位置流式接口，先交出手臂控制权
        robot.mc.deactivate_all_controllers(via_http=True, timeout_sec=3.0)
        robot.mc.disable_arm()
        time.sleep(0.5)
        throw_arrow(robot_station, release_time=0.215)
        time.sleep(2.0)
        # 投完切回位置环高刚度并重新使能，交还给 MoveIt
        robot.mc.set_arm_mode(3, timeout_sec=3.0)
        robot.mc.enable_arm(timeout_sec=3.0)
        time.sleep(0.5)

        succeeded = direct_act_joints(
            robot_station,
            "right",
            ready["right_arm"],
        )

    except Exception as e:
        print(f"发生错误: {e}", flush=True)
        raise e