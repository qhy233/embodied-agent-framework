"""TCP 局部前向与腰部坐标系之间的纯几何转换。

实机 V3 诊断确认左手物理正前方为 ``left_tcp_link`` 局部 ``-Z``。这里不读取
机器人、不发送 MoveIt 请求，只负责可单测的坐标换算和绝对 waypoint 生成。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
import numpy.typing as npt


TCP_LOCAL_FORWARD = np.array([0.0, 0.0, -1.0], dtype=np.float64)


@dataclass(frozen=True)
class GraspGeometry:
    """物体点、横向对准点和夹爪前向接近距离。"""

    forward_waist: npt.NDArray[np.float64]
    desired_tcp_xyz: npt.NDArray[np.float64]
    lateral_delta: npt.NDArray[np.float64]
    lateral_target_xyz: npt.NDArray[np.float64]
    forward_distance_m: float


def pose_to_array(pose: Any) -> npt.NDArray[np.float64]:
    """把 xrocs Pose 或 7 维序列转成 ``xyz + xyzw``。"""

    if hasattr(pose, "get_xyz_m_xyzw_ndarray"):
        values = pose.get_xyz_m_xyzw_ndarray()
    else:
        values = pose
    result = np.asarray(values, dtype=np.float64).reshape(-1)
    if result.size != 7:
        raise ValueError(f"TCP位姿必须是7维xyz+xyzw，实际={pose!r}")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"TCP位姿包含非有限值：{result}")
    return result


def quaternion_to_rotation_matrix(
    quaternion_xyzw: Sequence[float],
) -> npt.NDArray[np.float64]:
    """把 XYZW 四元数转换为旋转矩阵。"""

    qx, qy, qz, qw = [float(value) for value in quaternion_xyzw]
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-12:
        raise ValueError("TCP四元数范数为0")
    qx, qy, qz, qw = (value / norm for value in (qx, qy, qz, qw))
    return np.array(
        [
            [
                1.0 - 2.0 * (qy * qy + qz * qz),
                2.0 * (qx * qy - qz * qw),
                2.0 * (qx * qz + qy * qw),
            ],
            [
                2.0 * (qx * qy + qz * qw),
                1.0 - 2.0 * (qx * qx + qz * qz),
                2.0 * (qy * qz - qx * qw),
            ],
            [
                2.0 * (qx * qz - qy * qw),
                2.0 * (qy * qz + qx * qw),
                1.0 - 2.0 * (qx * qx + qy * qy),
            ],
        ],
        dtype=np.float64,
    )


def forward_axis_in_waist(
    current_pose: Any,
) -> npt.NDArray[np.float64]:
    """返回 TCP 局部 ``-Z`` 在 ``waist_yaw_link`` 下的单位方向。"""

    pose = pose_to_array(current_pose)
    forward = quaternion_to_rotation_matrix(pose[3:]) @ TCP_LOCAL_FORWARD
    norm = float(np.linalg.norm(forward))
    if norm < 1e-12:
        raise ValueError("无法计算TCP前向单位向量")
    return forward / norm


def plan_grasp_geometry(
    current_pose: Any,
    object_xyz_waist: Sequence[float],
    forward_standoff_m: float,
) -> GraspGeometry:
    """把腰部系物体点分解为横向对准和 TCP 前向接近。

    最终 TCP 目标位于物体沿夹爪前向反方向 ``forward_standoff_m`` 的位置。
    位移先投影到垂直于夹爪前向的平面，再沿夹爪前向执行，避免把腰部 X 误当成
    手爪物理正前方。
    """

    current = pose_to_array(current_pose)
    object_xyz = np.asarray(object_xyz_waist, dtype=np.float64).reshape(-1)
    if object_xyz.size != 3 or not np.all(np.isfinite(object_xyz)):
        raise ValueError("object_xyz_waist必须是3个有限数值")
    if not math.isfinite(forward_standoff_m) or forward_standoff_m < 0.0:
        raise ValueError("forward_standoff_m必须是非负有限值")

    forward = forward_axis_in_waist(current)
    desired = object_xyz - forward * float(forward_standoff_m)
    displacement = desired - current[:3]
    forward_distance = float(displacement @ forward)
    lateral_delta = displacement - forward_distance * forward
    lateral_target = current[:3] + lateral_delta
    return GraspGeometry(
        forward_waist=forward,
        desired_tcp_xyz=desired,
        lateral_delta=lateral_delta,
        lateral_target_xyz=lateral_target,
        forward_distance_m=forward_distance,
    )


def build_linear_waypoints(
    start_pose: Any,
    displacement_waist: Sequence[float],
    waypoint_step_m: float,
) -> list[list[float]]:
    """沿腰部系位移向量每 ``waypoint_step_m`` 生成绝对 TCP waypoint。"""

    start = pose_to_array(start_pose)
    displacement = np.asarray(displacement_waist, dtype=np.float64).reshape(-1)
    if displacement.size != 3 or not np.all(np.isfinite(displacement)):
        raise ValueError("displacement_waist必须是3个有限数值")
    if not math.isfinite(waypoint_step_m) or waypoint_step_m <= 0.0:
        raise ValueError("waypoint_step_m必须大于0")
    distance = float(np.linalg.norm(displacement))
    if distance < 1e-12:
        return []
    count = max(1, math.ceil(distance / waypoint_step_m))
    quaternion = [float(value) for value in start[3:]]
    return [
        [
            *[
                float(value)
                for value in start[:3] + displacement * (index / count)
            ],
            *quaternion,
        ]
        for index in range(1, count + 1)
    ]


def build_grasp_waypoints(
    current_pose: Any,
    geometry: GraspGeometry,
    waypoint_step_m: float,
) -> list[list[float]]:
    """生成“横向对准 → TCP 局部 -Z 接近”的组合绝对路径。"""

    current = pose_to_array(current_pose)
    lateral = build_linear_waypoints(
        current,
        geometry.lateral_delta,
        waypoint_step_m,
    )
    aligned_pose = current.copy()
    aligned_pose[:3] = geometry.lateral_target_xyz
    forward_displacement = (
        geometry.forward_waist * geometry.forward_distance_m
    )
    forward = build_linear_waypoints(
        aligned_pose,
        forward_displacement,
        waypoint_step_m,
    )
    return [*lateral, *forward]
