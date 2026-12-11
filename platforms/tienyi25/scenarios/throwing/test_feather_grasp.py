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
    current_left_tcp,
    current_left_tool,
    direct_act_joints,
    direct_act_tcp,
    moveit_cartesians,
    moveit_joints,
    wait_left_arm_stopped,
    wait_right_arm_stopped
)
from arrow_vision import yolo_init as arrow_yolo_init
from deproject import deproject_uvd
from navigation import NavigationGraph
from pot_vision import get_pot_opening_uvd, yolo_init as pot_yolo_init
from xrocs.common.data_type import Rotation
from xrocs.core.config_loader import ConfigLoader
from xrocs.entity.station.TienYi2Pro.tienyi2_pro_ros2_station import TienYi2ProRos2Station
from xrocs.utils.path_manager import path_manager

from feather_grasp import (
    describe_left_grasp_transform,
    grasp_feather,
    plan_left_tool_steps,
)
from feather_vision import get_feather_uvd, yolo_init as feather_yolo_init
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
# 调试探针：把 left_tcp_link 停在箭羽沿腰系 +z 这么高的正上方
_PROBE_ABOVE_FEATHER_M = 0.06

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
    # 三个视觉模块的 YOLO 权重先全部加载好，免得第一次识别时才现加载卡住流程
    print("加载 YOLO 权重：箭姿态 + 箭羽（arrow_vision）", flush=True)
    arrow_yolo_init()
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
    robot.mc.set_param(node_name="endpose_single_arm_qp_L_controller", parameter_name="dis_err_bound", value=0.5, timeout_sec=3.0)
    robot.head_ctrler.set_motor_config(spd=[0.5, 0.5, 0.5])
    grasp_config = settings.TASK["grasp"]
    ready = settings.PRESETS["ready"]
    pregrasp = settings.PRESETS["grasp"]
    throw_vision = settings.PRESETS["throw_vision"]
    throw_ready = settings.PRESETS["throw_ready"]
    navigation_config = settings.TASK["navigation"]
    navigation = NavigationGraph(
        settings.prepare_route(),
        initial_node=navigation_config["initial_node"],
        navigation_mode="move_by",
        linear_speed=navigation_config["linear_speed_m_s"],
        angular_speed=navigation_config["angular_speed_rad_s"],
        compress_path=False,
    )
    """
    准备
    """
    input("即将执行：双臂到取箭准备位并开始任务循环，确认安全后按 Enter 继续；Ctrl+C 终止：")
    round_index = 0
    while True:
        round_index += 1
        print(f"===== 第 {round_index} 轮开始 =====", flush=True)
        """
        任务1 从箭箱中识别并取出单支箭
        """
        # 1.1 初始化进入取箭区域：抓取手保持准备手型，双臂到安全位避免遮挡相机
        robot_station.execute_action(
            {"hand": {"position": {"left": settings.HANDS["left_feather_open"]}}}
        )
        input("即将执行：双臂到取箭准备位，确认安全后按 Enter 继续；Ctrl+C 终止：")
        succeeded = direct_act_joints(
            robot_station,
            "left",
            pregrasp["left_arm"],
        )
        succeeded = direct_act_joints(
            robot_station,
            "right",
            ready["right_arm"],
        )
        warn_if_failed(succeeded, "双臂到取箭准备位")
        # 导航到箭箱前的取箭位置
        # input("即将执行：导航到箭箱前的取箭位置，确认安全后按 Enter 继续；Ctrl+C 终止：")
        # navigation.moveTo("prepare", correct=True)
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

        time.sleep(6)
        # 2.1、识别目标箭，打印工具系换算明细与分轴规划，供上机核对坐标
        _CONFIG = settings.TASK["left_feather_grasp"]
        time.sleep(float(_CONFIG["hand_settle_s"]))
        uvd = get_feather_uvd(robot_station, output_dir=eai_run_dir / "feather")
        feather_pose = deproject_uvd(robot_station, uvd)
        print(f"箭羽 UVD [px, px, m]：{[round(float(value), 6) for value in uvd]}", flush=True)
        print(
            "箭羽 WAIST_YAW_LINK [x,y,z,qx,qy,qz,qw]："
            f"{[round(float(value), 6) for value in feather_pose]}",
            flush=True,
        )

        succeeded = direct_act_joints(
            robot_station,
            "left",
            ready["left_arm"],
        )
        time.sleep(3)

        # 2.2、分轴对准的目标：箭羽沿 WAIST_YAW_LINK 的 z 下移 0.05 m
        grasp_target_m = feather_pose[:3] + np.array([0.0, 0.0, -0.03])
        print(
            f"分轴对准目标 WAIST_YAW_LINK [x,y,z]："
            f"{[round(float(value), 6) for value in grasp_target_m]}",
            flush=True,
        )

        # 2.3、打印工具系换算明细与分轴规划，供上机核对坐标
        current, steps = plan_left_tool_steps(robot_station, grasp_target_m)
        print(f"当前左手工具位姿：{[round(float(value), 6) for value in current]}", flush=True)
        print("工具系换算明细（位置均为 WAIST_YAW_LINK 下的米）：", flush=True)
        for name, values in describe_left_grasp_transform(robot_station, grasp_target_m).items():
            print(f"  {name}: {[round(float(value), 6) for value in values]}", flush=True)
        for step in steps:
            print(
                f"  {step['name']}轴 delta={step['delta_m']:.6f} m "
                f"skip={str(step['skip']).lower()} "
                f"工具目标={[round(float(value), 6) for value in step['target']]}",
                flush=True,
            )

        # # 2.4、调试探针：把 left_tcp_link 直接停到箭羽沿腰系 +z 的正上方
        # #      _PROBE_ABOVE_FEATHER_M 处，停住核对对准情况，再往下抓。
        # #      这里控的是 TCP 本身，不过 tool_frame——工具点比 TCP 低约 112 mm，
        # #      所以手指会伸到箭羽下方，下发前先确认箭箱里有空间。
        # #      姿态保持当前腕部朝向不变，只改位置。
        # probe_tcp_target_m = feather_pose[:3] + np.array(
        #     [0.0, 0.0, _PROBE_ABOVE_FEATHER_M]
        # )
        # probe_tcp_pose = np.concatenate(
        #     [probe_tcp_target_m, current_left_tcp(robot_station)[3:]]
        # )
        # print(
        #     f"探针目标（箭羽正上方 {_PROBE_ABOVE_FEATHER_M * 1000:.0f} mm）"
        #     f" TCP 位姿={[round(float(v), 6) for v in probe_tcp_pose]}",
        #     flush=True,
        # )
        # confirm_action(
        #     f"左手 TCP 移动到箭羽正上方 {_PROBE_ABOVE_FEATHER_M * 1000:.0f} mm"
        # )
        # warn_if_failed(
        #     direct_act_tcp(robot_station, "left", probe_tcp_pose.tolist()),
        #     "左手 TCP 到箭羽正上方",
        # )
        # wait_left_arm_stopped(robot_station)
        # probe_actual_tcp = current_left_tcp(robot_station)
        # print(
        #     f"探针实测 TCP 位姿={[round(float(v), 6) for v in probe_actual_tcp]}",
        #     flush=True,
        # )
        # print(
        #     "探针到位误差 [x,y,z]："
        #     f"{[round(float(probe_actual_tcp[i] - probe_tcp_target_m[i]) * 1000, 2) for i in range(3)]} mm",
        #     flush=True,
        # )
        # print(
        #     f"此时工具点在={[round(float(v), 6) for v in current_left_tool(robot_station)[:3]]}",
        #     flush=True,
        # )
        # input("请核对左手 TCP 是否在箭羽正上方，按 Enter 继续抓取；Ctrl+C 终止：")

        """
        #3 分轴对准、闭合左手并进入固定抬起位，每个动作前人工确认
        """
        warn_if_failed(
            grasp_feather(robot_station, grasp_target_m),
            "左手箭羽抓取",
        )
