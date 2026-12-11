"""把头部相机像素与深度反投影到 WAIST_YAW_LINK 坐标系。"""

from __future__ import annotations

from typing import Any

import numpy as np

import settings
import tool_frame
from arm_motion import current_left_tcp

_K = np.asarray(settings.CAMERA["camera_matrix"], dtype=np.float64)
_DIST = tuple(float(value) for value in settings.CAMERA["dist_coeffs"])
_T_MOUNT_CAMERA = np.asarray(settings.CAMERA["T_mount_camera"], dtype=np.float64)
_FX, _FY = _K[0, 0], _K[1, 1]
_CX, _CY = _K[0, 2], _K[1, 2]


def _undistorted_ray(u: float, v: float) -> tuple[float, float]:
    """按 Brown-Conrady 模型迭代去畸变，返回归一化射线 (x, y)。"""
    x_distorted = (u - _CX) / _FX
    y_distorted = (v - _CY) / _FY
    x_ray, y_ray = x_distorted, y_distorted
    k1, k2, p1, p2, k3 = _DIST
    for _ in range(5):
        radius2 = x_ray * x_ray + y_ray * y_ray
        radial = 1.0 + k1 * radius2 + k2 * radius2**2 + k3 * radius2**3
        delta_x = 2.0 * p1 * x_ray * y_ray + p2 * (radius2 + 2.0 * x_ray * x_ray)
        delta_y = p1 * (radius2 + 2.0 * y_ray * y_ray) + 2.0 * p2 * x_ray * y_ray
        x_ray = (x_distorted - delta_x) / radial
        y_ray = (y_distorted - delta_y) / radial
    return x_ray, y_ray


def _matrix_to_xyzw(rotation: np.ndarray) -> np.ndarray:
    """3×3 旋转矩阵转规范化 XYZW 四元数。"""
    r00, r11, r22 = rotation[0, 0], rotation[1, 1], rotation[2, 2]
    quat = np.array(
        [
            np.copysign(0.5 * np.sqrt(max(0.0, 1.0 + r00 - r11 - r22)), rotation[2, 1] - rotation[1, 2]),
            np.copysign(0.5 * np.sqrt(max(0.0, 1.0 - r00 + r11 - r22)), rotation[0, 2] - rotation[2, 0]),
            np.copysign(0.5 * np.sqrt(max(0.0, 1.0 - r00 - r11 + r22)), rotation[1, 0] - rotation[0, 1]),
            0.5 * np.sqrt(max(0.0, 1.0 + r00 + r11 + r22)),
        ],
        dtype=np.float64,
    )
    return quat / np.linalg.norm(quat)


def _waist_mount_and_camera(station: Any) -> tuple[np.ndarray, np.ndarray]:
    """返回实时 ``T_waist_mount`` 与 ``T_waist_camera``。

    只读头部关节直接算头部正运动学，不走全量 ``get_robot_state()``，
    免得手部力等无关传感器缺数据时把反投影一起拖崩。
    """
    robot = station.get_robot_handle().get("robot")
    head_joints = robot.state.get_head_pos_list()
    assert head_joints is not None, "读不到头部关节状态，检查 head 的 ROS 2 topic 或 ZMQ 连接。"
    head_joints = np.asarray(head_joints, dtype=np.float64)
    T_waist_mount = robot.pin_kine.get_head_pose(head_joints).get_affine_matrix_m_ndarray()
    T_waist_mount = np.asarray(T_waist_mount, dtype=np.float64)
    return T_waist_mount, T_waist_mount @ _T_MOUNT_CAMERA


def camera_pose_waist(station: Any) -> np.ndarray:
    """返回实时 ``T_waist_camera``。调用时头部应保持静止。"""
    return _waist_mount_and_camera(station)[1]


def pixel_ray_waist(station: Any, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    """把像素转换成腰系射线，返回（相机光心，单位方向）；不使用深度。"""
    x_ray, y_ray = _undistorted_ray(float(u), float(v))
    T_waist_mount, T_waist_camera = _waist_mount_and_camera(station)
    direction = T_waist_camera[:3, :3] @ np.array([x_ray, y_ray, 1.0])
    direction /= np.linalg.norm(direction)
    return T_waist_camera[:3, 3].copy(), direction


def intersect_waist_height(station: Any, u: float, v: float, z_m: float) -> np.ndarray:
    """返回像素射线与腰系固定高度平面 ``z=z_m`` 的交点。"""
    origin, direction = pixel_ray_waist(station, u, v)
    if abs(float(direction[2])) < 1e-6:
        raise RuntimeError("壶口中心射线与固定高度平面近似平行")
    distance = (float(z_m) - float(origin[2])) / float(direction[2])
    if distance <= 0.0:
        raise RuntimeError("固定高度平面位于相机后方")
    return origin + distance * direction


def waist_point_camera_depth(station: Any, point_waist: Any) -> float:
    """返回腰系三维点在相机坐标系中的轴向深度，供兼容 UVD 接口使用。"""
    point = np.asarray(point_waist, dtype=np.float64).reshape(-1)
    if point.size < 3:
        raise ValueError("point_waist 至少需要三个坐标")
    point_camera = np.linalg.inv(camera_pose_waist(station)) @ np.array(
        [point[0], point[1], point[2], 1.0], dtype=np.float64
    )
    if float(point_camera[2]) <= 0.0:
        raise RuntimeError("固定高度交点位于相机后方")
    return float(point_camera[2])


def deproject_uvd(station: Any, uvd: Any) -> np.ndarray:
    """输入 [u, v, depth_m]，返回腰系下 [x, y, z, qx, qy, qz, qw]。

    位置由像素射线乘深度经头部运动学变换得到，姿态取头部安装 link 当前旋转。
    调用时机械臂应已停止，关节状态与用于检测的相机帧对应。
    """
    u, v, depth_m = (float(value) for value in uvd)
    x_ray, y_ray = _undistorted_ray(u, v)
    T_waist_mount, T_waist_camera = _waist_mount_and_camera(station)
    point_camera = np.array([x_ray * depth_m, y_ray * depth_m, depth_m, 1.0])
    point_waist = (T_waist_camera @ point_camera)[:3]
    quat = _matrix_to_xyzw(T_waist_mount[:3, :3])
    return np.concatenate([point_waist, quat])


def deproject_hand_uvd(station: Any, uvd: Any) -> np.ndarray:
    """把左腕相机的 ``[u,v,depth_m]`` 反投影到腰坐标系。

    变换链为 ``T_waist_tcp @ T_tcp_camera @ point_camera``；TCP 位姿使用
    当前左臂关节角实时正运动学计算。
    """
    u, v, depth_m = (float(value) for value in uvd)
    calibration = settings.HAND_CAMERA
    matrix = np.asarray(calibration["camera_matrix"], dtype=np.float64)
    distortion = tuple(float(value) for value in calibration["dist_coeffs"])
    x_distorted = (u - matrix[0, 2]) / matrix[0, 0]
    y_distorted = (v - matrix[1, 2]) / matrix[1, 1]
    x_ray, y_ray = x_distorted, y_distorted
    k1, k2, p1, p2, k3 = distortion
    for _ in range(5):
        radius2 = x_ray * x_ray + y_ray * y_ray
        radial = 1.0 + k1 * radius2 + k2 * radius2**2 + k3 * radius2**3
        delta_x = 2.0 * p1 * x_ray * y_ray + p2 * (radius2 + 2.0 * x_ray * x_ray)
        delta_y = p1 * (radius2 + 2.0 * y_ray * y_ray) + 2.0 * p2 * x_ray * y_ray
        x_ray = (x_distorted - delta_x) / radial
        y_ray = (y_distorted - delta_y) / radial

    tcp_pose = current_left_tcp(station)
    T_waist_tcp = np.eye(4, dtype=np.float64)
    T_waist_tcp[:3, :3] = tool_frame.quat_to_matrix(tcp_pose[3:])
    T_waist_tcp[:3, 3] = tcp_pose[:3]
    T_tcp_camera = np.asarray(calibration["T_mount_camera"], dtype=np.float64)
    point_camera = np.array([x_ray * depth_m, y_ray * depth_m, depth_m, 1.0])
    T_waist_camera = T_waist_tcp @ T_tcp_camera
    point_waist = (T_waist_camera @ point_camera)[:3]
    quat = _matrix_to_xyzw(T_waist_camera[:3, :3])
    return np.concatenate([point_waist, quat])


def hand_camera_pose_waist(station: Any) -> np.ndarray:
    """返回实时左腕相机位姿 ``T_waist_camera``。"""
    tcp_pose = current_left_tcp(station)
    T_waist_tcp = np.eye(4, dtype=np.float64)
    T_waist_tcp[:3, :3] = tool_frame.quat_to_matrix(tcp_pose[3:])
    T_waist_tcp[:3, 3] = tcp_pose[:3]
    T_tcp_camera = np.asarray(settings.HAND_CAMERA["T_mount_camera"], dtype=np.float64)
    return T_waist_tcp @ T_tcp_camera


def hand_pixel_ray_waist(
    station: Any, u: float, v: float
) -> tuple[np.ndarray, np.ndarray]:
    """把左腕相机原始像素转换成腰系射线。"""
    calibration = settings.HAND_CAMERA
    matrix = np.asarray(calibration["camera_matrix"], dtype=np.float64)
    distortion = tuple(float(value) for value in calibration["dist_coeffs"])
    x_distorted = (float(u) - matrix[0, 2]) / matrix[0, 0]
    y_distorted = (float(v) - matrix[1, 2]) / matrix[1, 1]
    x_ray, y_ray = x_distorted, y_distorted
    k1, k2, p1, p2, k3 = distortion
    for _ in range(5):
        radius2 = x_ray * x_ray + y_ray * y_ray
        radial = 1.0 + k1 * radius2 + k2 * radius2**2 + k3 * radius2**3
        delta_x = 2.0 * p1 * x_ray * y_ray + p2 * (radius2 + 2.0 * x_ray * x_ray)
        delta_y = p1 * (radius2 + 2.0 * y_ray * y_ray) + 2.0 * p2 * x_ray * y_ray
        x_ray = (x_distorted - delta_x) / radial
        y_ray = (y_distorted - delta_y) / radial
    T_waist_camera = hand_camera_pose_waist(station)
    direction = T_waist_camera[:3, :3] @ np.array([x_ray, y_ray, 1.0])
    direction /= np.linalg.norm(direction)
    return T_waist_camera[:3, 3].copy(), direction


def intersect_hand_waist_height(
    station: Any, u: float, v: float, z_m: float
) -> np.ndarray:
    """返回左腕相机像素射线与腰系固定高度平面的交点。"""
    origin, direction = hand_pixel_ray_waist(station, u, v)
    if abs(float(direction[2])) < 1e-6:
        raise RuntimeError("腕部壶口中心射线与固定高度平面近似平行")
    distance = (float(z_m) - float(origin[2])) / float(direction[2])
    if distance <= 0.0:
        raise RuntimeError("固定高度平面位于腕部相机后方")
    return origin + distance * direction


def hand_waist_point_camera_depth(station: Any, point_waist: Any) -> float:
    """返回腰系点在左腕相机坐标系中的轴向深度。"""
    point = np.asarray(point_waist, dtype=np.float64).reshape(-1)
    if point.size < 3:
        raise ValueError("point_waist 至少需要三个坐标")
    point_camera = np.linalg.inv(hand_camera_pose_waist(station)) @ np.array(
        [point[0], point[1], point[2], 1.0], dtype=np.float64
    )
    if float(point_camera[2]) <= 0.0:
        raise RuntimeError("固定高度交点位于腕部相机后方")
    return float(point_camera[2])
