"""右手抓箭：在工具系里规划三段接近轨迹，下发前换算成 TCP 位姿。

工具姿态取配置的 tool_rotation_xyzw（工具系在腰系下的期望姿态），整段轨迹保持
不变；工具位置由视觉给出的箭位置加上下偏移与侧向让位得到。
"""

from __future__ import annotations

from typing import Any

import numpy as np

import settings
import tool_frame
from arm_motion import moveit_cartesians, direct_act_tcp
from xarm_body import publish_body_height_command

_GRASP = settings.TASK["grasp"]
_TOOL = tool_frame.load_tool("right")


def compute_grip_waypoints(arrow_pose) -> tuple[list[list[float]], list[float]]:
    """由箭在腰系下的位姿计算右腕三段轨迹与最终抓取位姿。

    返回 (TCP 路点列表 [上方偏移点, 正上方点, 抓取点], 抓取点 TCP 位姿 7D)。
    规划全程在工具系下进行，最后统一换算成 MoveIt 需要的 TCP 位姿。
    """
    pose = tool_frame.pose_7d(arrow_pose)
    arrow_position = pose[:3]
    # 接近方向取输入位姿旋转的 z 轴（头部 link 的 z，近似机体竖直方向）
    approach_axis = tool_frame.quat_to_matrix(pose[3:])[:, 2]
    approach_axis = approach_axis / np.linalg.norm(approach_axis)
    side_hint = np.array([0.0, -1.0, 0.0])
    side_axis = side_hint - float(np.dot(side_hint, approach_axis)) * approach_axis
    side_axis = side_axis / np.linalg.norm(side_axis)

    above_position = arrow_position - approach_axis * float(_GRASP["above_height_m"])
    above_side_position = above_position + side_axis * float(_GRASP["side_offset_m"])

    tool_rotation = tool_frame.normalized(_GRASP["tool_rotation_xyzw"])

    def tcp_waypoint(tool_position) -> list[float]:
        tool_pose = np.concatenate([tool_position, tool_rotation])
        return tool_frame.tcp_from_tool(tool_pose, _TOOL).tolist()

    grasp_7d = tcp_waypoint(arrow_position)
    return [tcp_waypoint(above_side_position), tcp_waypoint(above_position), grasp_7d], grasp_7d


def extract_arrow(station: Any, grasp_7d) -> float:
    """升高机身后沿工具系 x 轴分段抽箭，不可达则步长减半，小于 1cm 放弃。

    返回实际抬起高度（米）。
    """
    publish_body_height_command(station, height=_GRASP["body_height_extract"], yaw=0.0, pitch=0.0)
    grasp_pose = tool_frame.pose_7d(grasp_7d)
    grasp_position = grasp_pose[:3]
    grasp_rotation = grasp_pose[3:]
    # 抽箭方向取抓取姿态的 x 轴（竖直向上）
    extract_axis = tool_frame.quat_to_matrix(grasp_rotation)[:, 0]

    extract_height = float(_GRASP["extract_height_m"])
    step = float(_GRASP["extract_step_m"])
    reached = 0.0
    while reached < extract_height:
        current_step = min(step, extract_height - reached)
        target = reached + current_step
        step_pose = np.concatenate([grasp_position + extract_axis * target, grasp_rotation])
        if direct_act_tcp(station, "right", step_pose.tolist()):
        # if moveit_cartesians(station, right=step_pose.tolist(), right_motion_id=1):
            reached = target
            print(f"抽箭抬起至 {reached:.3f} m", flush=True)
        else:
            step = current_step / 2.0
            if step < 0.01:
                print(f"抽箭在 {reached:.3f} m 处无法继续抬起，跳出", flush=True)
                break
            print(f"抽箭步长减半为 {step:.3f} m，重试", flush=True)
    return reached
