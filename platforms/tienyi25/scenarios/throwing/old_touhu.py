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
from arrow_launch import prepare_and_throw
from arrow_pick import detect_and_lift_feather, handover_to_right
from arrow_vision import yolo_init as arrow_yolo_init
from navigation import NavigationGraph
from pot_vision import get_pot_opening_uvd, yolo_init as pot_yolo_init
from xrocs.common.data_type import Rotation
from xrocs.core.config_loader import ConfigLoader
from xrocs.entity.station.TienYi2Pro.tienyi2_pro_ros2_station import TienYi2ProRos2Station
from xrocs.utils.path_manager import path_manager
from pot_correct_waist import correct_pot_pose_waist
from grasp_alex import do_grasp
from feather_vision import yolo_init as feather_yolo_init
import numpy as np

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
            print(f"警告：{step_desc}后无法读取{side}实测关节", flush=True)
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

    try:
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

            do_grasp(robot_station, eai_run_dir, 5 - round_index)

            navigation.moveBy(0.0, -settings.TASK["move"]["handover_distance"], 0.0)
            time.sleep(3)
            robot.mc.set_param(node_name="jointspace_arm_L_controller", parameter_name="vel_limits", value=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], timeout_sec=3.0)
            robot.mc.set_param(node_name="jointspace_arm_R_controller", parameter_name="vel_limits", value=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], timeout_sec=3.0)
            succeeded = direct_act_joints(
                robot_station,
                "right",
                ready["right_arm"],
            )
            handover_to_right(robot_station, warn=warn_if_failed)
            robot.mc.set_param(node_name="jointspace_arm_L_controller", parameter_name="vel_limits", value=[3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0], timeout_sec=3.0)
            robot.mc.set_param(node_name="jointspace_arm_R_controller", parameter_name="vel_limits", value=[3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0], timeout_sec=3.0)

            """
            抓第二支箭
            """
            robot_station.execute_action(
                {"hand": {"position": {"left": settings.HANDS["left_feather_open"]}}}
            )
            for _ in range(5):
                robot_station.execute_action({"hand": {"position": {"right": settings.HANDS["grip"]}}})
                time.sleep(0.2)
            robot_station.execute_action(
                {
                    "body": {
                        "height": [grasp_config["body_height_grasp"]],
                        "pitch": [0.0],
                    },
                    "waist": {"position": [settings.PRESETS["waist_face_box"][0]]},
                }
            )
            
            right_close_thread.start()
            direct_act_joints(robot_station,"right", settings.PRESETS["have_an_arrow"]["right_arm"])
            direct_act_joints(robot_station,"left",settings.PRESETS["ready"]["left_arm"],)
            stop_right_close.set()
            right_close_thread.join(timeout=2.0)

            robot_station.execute_action(
                {"hand": {"position": {"left": settings.HANDS["left_feather_open"]}}}
            )
            time.sleep(1)
            navigation.moveBy(0.0,settings.TASK["move"]["handover_distance"],0.0)
            time.sleep(5)

            # 第二支箭只抓起抬高，留在左手：右手已经握着第一支，不再换手

            do_grasp(robot_station, eai_run_dir, 4 - round_index)

            navigation.moveBy(0.0, -settings.TASK["move"]["handover_distance"], 0.0)
            execute_synced_waist_leg_action(
                robot_station,
                {"waist": {"position": [0.0, 0.0]}, 
                 "leg": {"position": [0.0, 0.0]},
                 "hand": {"position": {"left": settings.HANDS["left_feather_grip"], 
                                       "right": settings.HANDS["grip"]}}},
            )
            time.sleep(3)
            execute_synced_waist_leg_action(
                robot_station,
                {"waist": {"position": settings.PRESETS["waist_face_pot"]}, 
                 "leg": {"position": [0.0, 0.0]},
                 "hand": {"position": {"left": settings.HANDS["left_feather_grip"], 
                                       "right": settings.HANDS["grip"]}}},
            )
            time.sleep(3)
            """
            任务2 携带箭移动到投掷位置
            """
            # 2.2 腰部恢复导航状态后导航到投掷区域，再调整腰部面向投壶目标

            robot_station.execute_action(
                {"hand": {"position": {"left": settings.HANDS["left_feather_grip_close"]}}}
            )
            navigation.moveBy(0.0,settings.TASK["move"]["handover_distance"]-settings.TASK["move"]["total_distance"], 0.0)
            # navigation.moveTo("tou", correct=True)
            succeeded = direct_act_joints(
                robot_station,
                "left",
                throw_vision["left_arm"],
            )
            warn_if_failed(succeeded, "左手识别箭壶")
            succeeded = direct_act_joints(
                robot_station,
                "right",
                ready["right_arm"],
            )
            warn_if_failed(succeeded, "右手回到准备位")
            # 2.3 底盘校正：记下校正走的横移量，返程时扣掉，避免每轮残留漂移
            _pot, correction_lateral_m = correct_pot_pose_waist(
                robot_station,
                navigation,
                eai_run_dir,
                execute_synced_waist_leg_action,
            )
            time.sleep(2)

            """
            任务3 完成投掷并恢复初始状态
            """
            # 3.1 握紧、进预备位、交出控制权甩臂、再收回控制权
            prepare_and_throw(robot_station, warn=warn_if_failed)

            # 3.2 投掷后收回：双臂回安全位，腰部与身体高度恢复导航状态
            # succeeded = direct_act_joints(
            #     robot_station,
            #     "left",
            #     ready["left_arm"],
            # )
            succeeded = direct_act_joints(
                robot_station,
                "right",
                ready["right_arm"],
            )

            warn_if_failed(succeeded, "投掷后回收双臂")

            # 第一支箭已投出，把左手一直举着的第二支交到右手，供下一次投掷
            robot.mc.set_param(node_name="jointspace_arm_L_controller", parameter_name="vel_limits", value=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], timeout_sec=3.0)
            robot.mc.set_param(node_name="jointspace_arm_R_controller", parameter_name="vel_limits", value=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], timeout_sec=3.0)
            handover_to_right(robot_station, warn=warn_if_failed)
            robot.mc.set_param(node_name="jointspace_arm_L_controller", parameter_name="vel_limits", value=[3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0], timeout_sec=3.0)
            robot.mc.set_param(node_name="jointspace_arm_R_controller", parameter_name="vel_limits", value=[3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0], timeout_sec=3.0)
            prepare_and_throw(robot_station, warn=warn_if_failed)
            robot_station.execute_action(
                {
                    "body": {"height": [grasp_config["body_height_extract"]], "pitch": [0.0]},
                    "waist": {"position": [0.0]},
                    "hand": {"position": {"left": settings.HANDS["left_feather_open"]}}
                }
            )
            time.sleep(2)
            # 标称返程 +total_distance，减去校正走过的横移，回到真正的取箭位
            # robot_station.execute_action(
            #     {"hand": {"position": {"left": settings.HANDS["left_feather_open"]}}}
            # )
            succeeded = direct_act_joints(
                robot_station,
                "left",
                settings.PRESETS["before_arrow"]["left_arm"],
            )
            succeeded = direct_act_joints(
                robot_station,
                "right",
                settings.PRESETS["before_arrow"]["right_arm"],
            )
            warn_if_failed(succeeded, "双臂到取箭准备位")
            # 导航到箭箱前的取箭位置
            # 调整腰部并降低身体高度，完整面向箭箱
            robot_station.execute_action(
                {
                    "body": {
                        "height": [grasp_config["body_height_grasp"]],
                        "pitch": [0.0],
                    },
                    "waist": {"position": [settings.PRESETS["waist_face_box"][0]]},
                }
            )
            time.sleep(6)
            navigation.moveBy(
                0.0,
                settings.TASK["move"]["total_distance"] - correction_lateral_m,
                0.0,
            )
    finally:
        navigation.close()
        robot_station.shutdown()