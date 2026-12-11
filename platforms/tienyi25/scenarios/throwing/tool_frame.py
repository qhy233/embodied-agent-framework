"""工具坐标系：TCP 与工具点之间的标准刚体变换。

约定与工业机器人一致。工具变换 T_tcp_tool 刚性固连在 TCP 系上，由平移与旋转两
部分构成，从配置读入：

    正向  T_base_tool = T_base_tcp · T_tcp_tool
    反向  T_base_tcp  = T_base_tool · T_tcp_tool⁻¹

上游（视觉、抓取规划）一律用**工具位姿**描述目标，只有在下发给 MoveIt 之前才换算
成 TCP 位姿——MoveIt 的 IK 目标 frame 是 left_tcp_link / right_tcp_link。

位姿统一用 7 维 [x, y, z, qx, qy, qz, qw]，旋转为 XYZW 四元数，坐标系为
WAIST_YAW_LINK。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import settings


@dataclass(frozen=True)
class Tool:
    """固连在 TCP 系上的工具变换 T_tcp_tool。"""

    side: str
    translation_m: np.ndarray
    rotation_xyzw: np.ndarray


def normalized(quaternion) -> np.ndarray:
    """校验并归一化 XYZW 四元数。"""
    values = np.asarray(quaternion, dtype=np.float64).reshape(-1)
    if values.size != 4 or not np.all(np.isfinite(values)):
        raise ValueError(f"四元数必须是四个有限值：{quaternion!r}")
    norm = float(np.linalg.norm(values))
    if norm < 1e-9:
        raise ValueError("四元数不能为零")
    return values / norm


def quat_to_matrix(quaternion) -> np.ndarray:
    """XYZW 四元数转 3×3 旋转矩阵。"""
    x, y, z, w = normalized(quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_multiply(left, right) -> np.ndarray:
    """XYZW 四元数乘法，等价于先施加 right 再施加 left 的旋转复合。"""
    x1, y1, z1, w1 = np.asarray(left, dtype=np.float64)
    x2, y2, z2, w2 = np.asarray(right, dtype=np.float64)
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )


def quat_inverse(quaternion) -> np.ndarray:
    """单位四元数的逆即其共轭。"""
    x, y, z, w = normalized(quaternion)
    return np.array([-x, -y, -z, w], dtype=np.float64)


def matrix_to_quat(rotation: np.ndarray) -> np.ndarray:
    """3×3 旋转矩阵转 XYZW 四元数。"""
    matrix = np.asarray(rotation, dtype=np.float64)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        quaternion = np.array(
            [
                (matrix[2, 1] - matrix[1, 2]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
                0.25 * scale,
            ]
        )
    else:
        i = int(np.argmax(np.diag(matrix)))
        j, k = (i + 1) % 3, (i + 2) % 3
        scale = np.sqrt(1.0 + matrix[i, i] - matrix[j, j] - matrix[k, k]) * 2.0
        quaternion = np.zeros(4)
        quaternion[3] = (matrix[k, j] - matrix[j, k]) / scale
        quaternion[i] = 0.25 * scale
        quaternion[j] = (matrix[j, i] + matrix[i, j]) / scale
        quaternion[k] = (matrix[k, i] + matrix[i, k]) / scale
    return normalized(quaternion)


def quat_angle_deg(left, right) -> float:
    """两个 XYZW 四元数之间的夹角（度）。"""
    cosine = min(max(abs(float(np.dot(normalized(left), normalized(right)))), 0.0), 1.0)
    return float(np.degrees(2.0 * np.arccos(cosine)))


def pose_7d(pose) -> np.ndarray:
    """xROCS Pose 或数组统一成 7 维 [x, y, z, qx, qy, qz, qw]。"""
    if hasattr(pose, "get_xyz_m_xyzw_ndarray"):
        values = pose.get_xyz_m_xyzw_ndarray()
    elif hasattr(pose, "get_ndarray"):
        values = pose.get_ndarray()
    else:
        values = pose
    result = np.asarray(values, dtype=np.float64).reshape(-1)
    if result.size != 7:
        raise RuntimeError(f"位姿必须是 7 维，实际为 {result.size} 维")
    return result


def load_tool(side: str) -> Tool:
    """读取该侧的工具变换 T_tcp_tool。"""
    if side not in ("left", "right"):
        raise ValueError("side 必须是 'left' 或 'right'")
    config = settings.TASK["tool"][side]
    translation = np.asarray(config["translation_m"], dtype=np.float64).reshape(-1)
    if translation.size != 3 or not np.all(np.isfinite(translation)):
        raise ValueError(f"tool.{side}.translation_m 必须是三个有限值")
    return Tool(side, translation, normalized(config["rotation_xyzw"]))


def tool_from_tcp(tcp_pose, tool: Tool) -> np.ndarray:
    """T_base_tool = T_base_tcp · T_tcp_tool，输入输出均为 7 维。"""
    pose = pose_7d(tcp_pose)
    tcp_rotation = normalized(pose[3:])
    return np.concatenate(
        [
            pose[:3] + np.matmul(quat_to_matrix(tcp_rotation), tool.translation_m),
            quat_multiply(tcp_rotation, tool.rotation_xyzw),
        ]
    )


def tcp_from_tool(tool_pose, tool: Tool) -> np.ndarray:
    """T_base_tcp = T_base_tool · T_tcp_tool⁻¹，输入输出均为 7 维。

    平移必须用换算出来的 TCP 姿态去旋转，因为工具偏移定义在 TCP 系下。
    """
    pose = pose_7d(tool_pose)
    tcp_rotation = quat_multiply(normalized(pose[3:]), quat_inverse(tool.rotation_xyzw))
    tcp_rotation = normalized(tcp_rotation)
    return np.concatenate(
        [pose[:3] - np.matmul(quat_to_matrix(tcp_rotation), tool.translation_m), tcp_rotation]
    )


def describe(tcp_pose, tool: Tool) -> dict[str, list[float]]:
    """把一次工具系换算的中间量摊开，便于上机核对坐标。"""
    pose = pose_7d(tcp_pose)
    tool_pose = tool_from_tcp(pose, tool)
    return {
        "tcp_position_m": pose[:3].round(6).tolist(),
        "tcp_rotation_xyzw": pose[3:].round(6).tolist(),
        "tool_translation_tcp_frame_m": tool.translation_m.round(6).tolist(),
        "tool_translation_base_frame_m": (tool_pose[:3] - pose[:3]).round(6).tolist(),
        "tool_position_m": tool_pose[:3].round(6).tolist(),
        "tool_rotation_xyzw": tool_pose[3:].round(6).tolist(),
    }
