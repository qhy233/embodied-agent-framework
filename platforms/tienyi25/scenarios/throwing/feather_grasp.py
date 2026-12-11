"""左手抓箭羽：在工具系里按 x、y、z 三轴依次对准，下发前换算成 TCP 位姿。

工具姿态取配置的 tool_rotation_xyzw；该项为 null 时沿用当前实测工具姿态，整段
轨迹保持不变。目标工具位置就是视觉给出的箭羽位置——这是标准工具系的好处，视觉
不需要知道腕在哪，也不需要知道工具偏移。

位移小于 axis_skip_threshold_m 的轴整段跳过，且后续路点会把该轴拉回当前值，避免
被别的轴步骤夹带移动。
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

import settings
import tool_frame
from arm_motion import (
    current_left_tcp,
    current_left_tool,
    direct_act_joints,
    direct_act_tcp,
    moveit_cartesians,
    moveit_joints,
    wait_left_arm_stopped,
)

_CONFIG = settings.TASK["left_feather_grasp"]
_TOOL = tool_frame.load_tool("left")
_AXIS_NAMES = ("前后", "左右", "上下")
# QP 控制器后一条目标会顶掉前一条，单轴一次最多下发这么多个路点
_MAX_WAYPOINTS_PER_AXIS = 5


def grasp_tool_rotation(current_tool_pose) -> np.ndarray:
    """抓取时的工具姿态：配置了就用配置的，否则沿用当前工具姿态。"""
    configured = _CONFIG["tool_rotation_xyzw"]
    if configured is None:
        return tool_frame.normalized(tool_frame.pose_7d(current_tool_pose)[3:])
    return tool_frame.normalized(configured)


def plan_left_tool_steps(
    station: Any,
    feather_position_waist,
) -> tuple[np.ndarray, list[dict]]:
    """规划分轴对准步骤，返回 (当前工具位姿, 步骤列表)。

    每个步骤含 axis、name、delta_m、skip 与该步执行完应到达的 7 维**工具**位姿。
    目标按轴序累积，被跳过的轴在后续目标里保持当前值。
    """
    current_tool = current_left_tool(station)
    rotation = grasp_tool_rotation(current_tool)
    target_position = np.asarray(feather_position_waist, dtype=np.float64).reshape(-1)[:3]

    threshold = float(_CONFIG["axis_skip_threshold_m"])
    position = current_tool[:3].astype(np.float64).tolist()
    steps = []
    for axis in range(3):
        delta = float(target_position[axis]) - position[axis]
        skip = abs(delta) < threshold
        if not skip:
            position[axis] = float(target_position[axis])
        steps.append(
            {
                "axis": axis,
                "name": _AXIS_NAMES[axis],
                "delta_m": delta,
                "skip": skip,
                "target": np.concatenate([position, rotation]),
            }
        )
    return current_tool, steps


def describe_left_grasp_transform(station: Any, feather_position_waist) -> dict[str, list[float]]:
    """摊开左手工具系换算的中间量，仅用于核对坐标，不发送任何运动命令。"""
    tcp = current_left_tcp(station)
    detail = tool_frame.describe(tcp, _TOOL)
    target_position = np.asarray(feather_position_waist, dtype=np.float64).reshape(-1)[:3]
    target_tool = np.concatenate(
        [target_position, grasp_tool_rotation(tool_frame.tool_from_tcp(tcp, _TOOL))]
    )
    detail["feather_position_m"] = target_position.round(6).tolist()
    detail["target_tcp_position_m"] = (
        tool_frame.tcp_from_tool(target_tool, _TOOL)[:3].round(6).tolist()
    )
    return detail


def left_axis_waypoints(station: Any, target_tool, axis: int) -> list[list[float]]:
    """单轴路点，逐点换算成 TCP 位姿。

    x/y 是水平对准，一步到位即可；只有 z 是压向箭箱的进给，按步长分段以控制接近，
    路点数上限为 _MAX_WAYPOINTS_PER_AXIS，超出时等分该上限。
    """
    target = tool_frame.pose_7d(target_tool)
    if axis != 2:
        return [tool_frame.tcp_from_tool(target, _TOOL).tolist()]

    step_m = float(_CONFIG["vertical_step_m"])
    start = current_left_tool(station)
    distance = float(target[axis]) - float(start[axis])
    step_count = max(1, min(_MAX_WAYPOINTS_PER_AXIS, int(np.ceil(abs(distance) / step_m))))
    waypoints = []
    for index in range(1, step_count + 1):
        position = start[:3].copy()
        position[axis] = start[axis] + distance * index / step_count
        tool_pose = np.concatenate([position, target[3:]])
        waypoints.append(tool_frame.tcp_from_tool(tool_pose, _TOOL).tolist())
    return waypoints


def verify_axis_reached(station: Any, target_tool, axis: int) -> bool:
    """等左臂停稳后复查实测工具位置，防止动作还在进行中就判未到位。"""
    wait_left_arm_stopped(station)
    actual = current_left_tool(station)
    expected = float(tool_frame.pose_7d(target_tool)[axis])
    error = abs(float(actual[axis]) - expected)
    if error > float(_CONFIG["motion_verify_tolerance_m"]):
        print(
            f"左臂动作报告成功但工具 {'xyz'[axis]} 未到位："
            f"目标={expected:.6f}，实际={actual[axis]:.6f}，误差={error:.6f} m",
            flush=True,
        )
        return False
    return True


def grasp_feather(station: Any, feather_position_waist) -> bool:
    """按 x、y、z 顺序把工具点对准箭羽并抓住，随后进入固定抬起位。

    每一步都照坐标连续下发，不设人工确认门。
    """
    # 某一轴失败不中断，三轴都做完再汇总，单轴的残余误差不该让整次抓取放弃
    all_reached = True
    _current_tool, steps = plan_left_tool_steps(station, feather_position_waist)
    for step in steps:
        if step["skip"]:
            print(
                f"{step['name']}轴仅差 {step['delta_m']:.4f} m，小于阈值 "
                f"{float(_CONFIG['axis_skip_threshold_m']):.4f} m，跳过该步",
                flush=True,
            )
            continue
        # QP 控制器后一条目标会顶掉前一条，路点必须逐个下发并等这一条走完
        for waypoint in left_axis_waypoints(station, step["target"], step["axis"]):
            if not direct_act_tcp(station, "left", waypoint):
                print(f"{step['name']}轴路点下发失败，跳过本轴剩余路点", flush=True)
                all_reached = False
                break
            wait_left_arm_stopped(station)
        if not verify_axis_reached(station, step["target"], step["axis"]):
            all_reached = False
    # target = current_left_tool(station); target[0] -= 0.05; target[1] -= 0.02; target[2]-=0.05
    # tcp = tool_frame.tcp_from_tool(target, _TOOL).tolist()
    # direct_act_tcp(station, "left", tcp); wait_left_arm_stopped(station)
    time.sleep(0.5)
    for _ in range(5):
        station.execute_action(
            {"hand": {"position": {"left": settings.HANDS["left_feather_grip"]}}}
        )
        time.sleep(0.1)
    time.sleep(0.5)
    # station.execute_action(
    #         {"hand": {"position": {"left": [700, 1000, 1000, 1000, 1000, 1000]}}}
    #     )
    time.sleep(0.5)
    time.sleep(float(_CONFIG["hand_settle_s"]))

    # 此后若抬起失败，左手仍保持闭合，避免把箭落回箭箱
    # gate("左臂到抓取后固定抬起位")
    # lift = settings.PRESETS["left_feather_lift"]
    # # return moveit_joints(station, left=lift["left_arm"], right=lift["right_arm"])
    # succeeded_left = direct_act_joints(station, "left", lift["left_arm"])
    # succeeded_right = direct_act_joints(station, "right", lift["right_arm"])
    return all_reached