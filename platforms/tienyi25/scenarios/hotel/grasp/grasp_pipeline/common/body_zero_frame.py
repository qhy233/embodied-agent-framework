"""Transforms between the live WAIST_YAW_LINK and the all-zero body frame.

The zero frame is the WAIST_YAW_LINK frame obtained when joints 31, 32, 51
and 52 are all zero.  The kinematic constants and axes match the TienYi2Pro
URDF.  This module is intentionally independent from the existing camera
deprojection and Cartesian-motion code.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt


Pose = Sequence[float] | npt.NDArray[np.float64]
JointValues = Mapping[int | str, float] | Sequence[float]


def _translation_z(distance_m: float) -> npt.NDArray[np.float64]:
    transform = np.eye(4, dtype=np.float64)
    transform[2, 3] = distance_m
    return transform


def _rotation_y(angle_rad: float) -> npt.NDArray[np.float64]:
    cosine, sine = math.cos(angle_rad), math.sin(angle_rad)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = (
        (cosine, 0.0, sine),
        (0.0, 1.0, 0.0),
        (-sine, 0.0, cosine),
    )
    return transform


def _rotation_z(angle_rad: float) -> npt.NDArray[np.float64]:
    cosine, sine = math.cos(angle_rad), math.sin(angle_rad)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = (
        (cosine, -sine, 0.0),
        (sine, cosine, 0.0),
        (0.0, 0.0, 1.0),
    )
    return transform


def _joint_pair(values: JointValues, names: tuple[int, int]) -> tuple[float, float]:
    if isinstance(values, Mapping):
        try:
            result = tuple(
                float(values[name] if name in values else values[str(name)])
                for name in names
            )
        except KeyError as exc:
            raise ValueError(f"missing joint {exc.args[0]}") from exc
    else:
        if len(values) != 2:
            raise ValueError(f"joints {names} require exactly 2 values")
        result = tuple(float(value) for value in values)
    if not all(math.isfinite(value) for value in result):
        raise ValueError("joint values must be finite")
    return result  # type: ignore[return-value]


def _base_to_waist_yaw(
    waist_joints: JointValues,
    leg_joints: JointValues,
) -> npt.NDArray[np.float64]:
    waist_pitch, waist_yaw = _joint_pair(waist_joints, (31, 32))
    first_leg_pitch, second_leg_pitch = _joint_pair(leg_joints, (51, 52))
    return (
        _translation_z(0.2805)
        @ _rotation_y(first_leg_pitch)
        @ _translation_z(0.24)
        @ _rotation_y(second_leg_pitch)
        @ _translation_z(0.35)
        @ _rotation_y(waist_pitch)
        @ _translation_z(0.1062)
        @ _rotation_z(waist_yaw)
    )


def current_waist_to_body_zero_transform(
    waist_joints: JointValues,
    leg_joints: JointValues,
) -> npt.NDArray[np.float64]:
    """Return ``T_body_zero_current_waist`` for joints 31/32/51/52."""
    base_to_zero = _base_to_waist_yaw((0.0, 0.0), (0.0, 0.0))
    base_to_current = _base_to_waist_yaw(waist_joints, leg_joints)
    return np.linalg.inv(base_to_zero) @ base_to_current


def _quaternion_to_rotation(quaternion: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1e-12:
        raise ValueError("quaternion norm must be positive")
    x, y, z, w = quaternion / norm
    return np.asarray(
        (
            (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )


def _rotation_to_quaternion(rotation: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quaternion = np.asarray(
            (
                (rotation[2, 1] - rotation[1, 2]) / scale,
                (rotation[0, 2] - rotation[2, 0]) / scale,
                (rotation[1, 0] - rotation[0, 1]) / scale,
                0.25 * scale,
            )
        )
    else:
        index = int(np.argmax(np.diag(rotation)))
        if index == 0:
            scale = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
            quaternion = np.asarray(((0.25 * scale), (rotation[0, 1] + rotation[1, 0]) / scale, (rotation[0, 2] + rotation[2, 0]) / scale, (rotation[2, 1] - rotation[1, 2]) / scale))
        elif index == 1:
            scale = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
            quaternion = np.asarray(((rotation[0, 1] + rotation[1, 0]) / scale, 0.25 * scale, (rotation[1, 2] + rotation[2, 1]) / scale, (rotation[0, 2] - rotation[2, 0]) / scale))
        else:
            scale = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
            quaternion = np.asarray(((rotation[0, 2] + rotation[2, 0]) / scale, (rotation[1, 2] + rotation[2, 1]) / scale, 0.25 * scale, (rotation[1, 0] - rotation[0, 1]) / scale))
    quaternion /= np.linalg.norm(quaternion)
    if quaternion[3] < 0.0:
        quaternion *= -1.0
    return quaternion


def _transform_pose(pose: Pose, transform: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    values = np.asarray(pose, dtype=np.float64)
    if values.shape not in {(3,), (7,)} or not np.all(np.isfinite(values)):
        raise ValueError("pose must contain finite xyz or xyz+xyzw values")
    point = transform @ np.append(values[:3], 1.0)
    if values.shape == (3,):
        return point[:3]
    rotation = transform[:3, :3] @ _quaternion_to_rotation(values[3:])
    return np.concatenate((point[:3], _rotation_to_quaternion(rotation)))


def waist_yaw_to_body_zero(
    pose_waist_yaw: Pose,
    waist_joints: JointValues,
    leg_joints: JointValues,
) -> npt.NDArray[np.float64]:
    """Convert xyz or xyz+xyzw from live WAIST_YAW_LINK to all-zero body frame."""
    transform = current_waist_to_body_zero_transform(waist_joints, leg_joints)
    return _transform_pose(pose_waist_yaw, transform)


def body_zero_to_waist_yaw(
    pose_body_zero: Pose,
    waist_joints: JointValues,
    leg_joints: JointValues,
) -> npt.NDArray[np.float64]:
    """Convert xyz or xyz+xyzw from all-zero body frame to live WAIST_YAW_LINK."""
    transform = current_waist_to_body_zero_transform(waist_joints, leg_joints)
    return _transform_pose(pose_body_zero, np.linalg.inv(transform))
