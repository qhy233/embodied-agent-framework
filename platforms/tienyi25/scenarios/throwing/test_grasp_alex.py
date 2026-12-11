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
import threading

import settings
from arm_motion import (
    direct_act_joints,
    moveit_cartesians,
    moveit_joints,
    wait_left_arm_stopped,
    wait_right_arm_stopped
)
from arrow_pick import detect_and_lift_feather, handover_to_right
from arrow_vision import yolo_init as arrow_yolo_init
from navigation import NavigationGraph
from pot_vision import get_pot_opening_uvd, yolo_init as pot_yolo_init
from xrocs.common.data_type import Rotation
from xrocs.core.config_loader import ConfigLoader
from xrocs.entity.station.TienYi2Pro.tienyi2_pro_ros2_station import TienYi2ProRos2Station
from xrocs.utils.path_manager import path_manager
from grasp_alex import do_grasp, detect_feather_arrow
from feather_vision import yolo_init as feather_yolo_init
import numpy as np
from grasp_alex import do_grasp

_JOINT_TOLERANCE_RAD = 0.05


def mkdir_eai_run_dir() -> Path:
    """在 ~/eai 下按当前时间新建本次运行的识别图目录。"""
    run_dir = Path.home() / "eai" / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"识别图保存目录：{run_dir}", flush=True)
    return run_dir


def warn_if_failed(succeeded: bool, step_desc: str) -> None:
    """动作未成功时打印警告，不阻塞流程，由操作员事后从日志判断。"""
    if not succeeded:
        print(f"警告：{step_desc}未成功完成，请检查机器人状态", flush=True)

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

def _hold_right_closed(robot_station, right_close_cmd, stop_right_close) -> None:
    while not stop_right_close.is_set():
        robot_station.execute_hand_action({"hand": {"position": {"right": right_close_cmd}}})
        stop_right_close.wait(0.05)
        print("right hand closed")
    print("thread stopped")

if __name__ == "__main__":
    eai_run_dir = mkdir_eai_run_dir()
    # 三个视觉模块的 YOLO 权重先全部加载好，免得第一次识别时才现加载卡住流程
    # print("加载 YOLO 权重：箭姿态 + 箭羽（arrow_vision）", flush=True)
    # arrow_yolo_init()
    print("加载 YOLO 权重：箭羽（feather_vision）", flush=True)
    feather_yolo_init()
    print("加载 YOLO 权重：壶口（pot_vision）", flush=True)
    pot_yolo_init()
    print("YOLO 权重加载完成", flush=True)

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
    robot.mc.set_param(node_name="endpose_single_arm_qp_L_controller", parameter_name="ori_err_bound", value=3.0, timeout_sec=3.0)
    robot.mc.set_param(node_name="endpose_single_arm_qp_R_controller", parameter_name="ori_err_bound", value=3.0, timeout_sec=3.0)
    robot.head_ctrler.set_motor_config(spd=[0.5, 0.5, 0.5])
    grasp_config = settings.TASK["grasp"]
    ready = settings.PRESETS["ready"]
    pregrasp = settings.PRESETS["grasp"]
    throw_vision = settings.PRESETS["throw_vision"]
    navigation_config = settings.TASK["navigation"]
    navigation = NavigationGraph(
        settings.prepare_route(),
        initial_node=navigation_config["initial_node"],
        navigation_mode="move_by",
        linear_speed=navigation_config["linear_speed_m_s"],
        angular_speed=navigation_config["angular_speed_rad_s"],
        compress_path=False,
    )

    stop_right_close = threading.Event()
    right_close_thread = threading.Thread(
        target=_hold_right_closed,
        args=(robot_station,settings.HANDS["grip"], stop_right_close),
        name="right-hand-close",
        daemon=True,
    )


    """
    准备
    """
    input("按下回车键，准备开始投壶流程")
    round_index = 0
    while True:
        round_index += 1
        stop_right_close = threading.Event()
        right_close_thread = threading.Thread(
            target=_hold_right_closed,
            args=(robot_station,settings.HANDS["grip"], stop_right_close),
            name="right-hand-close",
            daemon=True,
        )
        robot_station.execute_action(
            {
                "body": {
                    "height": [grasp_config["body_height_grasp"]],
                    "pitch": [0.0],
                },
                "waist": {"position": [settings.PRESETS["waist_face_box"][0]]},
            }
        )
        print(f"===== 第 {round_index} 轮开始 =====", flush=True)
        if round_index ==1:
            succeeded = direct_act_joints(
                robot_station,
                "left",
                settings.PRESETS["before_arrow"]["left_arm"],
            )
            # succeeded = direct_act_joints(
            #     robot_station,
            #     "right",
            #     settings.PRESETS["before_arrow"]["right_arm"],
            # )
        input("开始识别")
        arrow = detect_feather_arrow(robot_station, eai_run_dir, 2)
        input("按下回车键，准备开始投壶流程")
        do_grasp(robot_station, arrow)

        navigation.moveBy(0.0, -settings.TASK["move"]["handover_distance"]-0.2, 0.0)
        # time.sleep(3)
        succeeded = direct_act_joints(
            robot_station,
            "right",
            ready["right_arm"],
        )
        robot.mc.set_param(node_name="jointspace_arm_L_controller", parameter_name="vel_limits", value=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], timeout_sec=3.0)
        robot.mc.set_param(node_name="jointspace_arm_R_controller", parameter_name="vel_limits", value=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], timeout_sec=3.0)
        handover_to_right(robot_station, warn=warn_if_failed)
        robot.mc.set_param(node_name="jointspace_arm_L_controller", parameter_name="vel_limits", value=[3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0], timeout_sec=3.0)
        robot.mc.set_param(node_name="jointspace_arm_R_controller", parameter_name="vel_limits", value=[3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0], timeout_sec=3.0)


        succeeded = direct_act_joints(
            robot_station,
            "left",
            settings.PRESETS["begin"]["left_arm"],
        )
        robot_station.execute_action(
            {
                "body": {
                    "height": [grasp_config["body_height_grasp"]],
                    "pitch": [0.0],
                },
                "waist": {"position": [settings.PRESETS["waist_face_box"][0]]},
            }
        )
        navigation.moveBy(0.0, settings.TASK["move"]["handover_distance"]+0.2, 0.0)