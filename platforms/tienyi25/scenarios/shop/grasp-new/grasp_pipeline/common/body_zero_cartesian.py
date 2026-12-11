"""Cartesian moves along the all-zero waist/leg frame axes."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from xrocs.common.data_type import Coordinate, PoseArray, Rotation

from .body_zero_frame import body_zero_to_waist_yaw, waist_yaw_to_body_zero


COMPLETION_TOLERANCE_M = 0.01
BODY_JOINT_TOLERANCE_RAD = 0.01


def _joint_values(values: Any, names: tuple[int, int]) -> tuple[float, float]:
    if isinstance(values, Mapping):
        try:
            return tuple(
                float(values[name] if name in values else values[str(name)])
                for name in names
            )  # type: ignore[return-value]
        except KeyError as exc:
            raise RuntimeError(f"机器人状态缺少关节：{exc.args[0]}") from exc
    if not isinstance(values, Sequence) or len(values) != 2:
        raise RuntimeError(f"关节 {names} 状态必须包含2个值")
    return float(values[0]), float(values[1])


def _body_joints(state: Mapping[str, Any]) -> tuple[Any, Any, np.ndarray]:
    try:
        waist = state["waist_joints"]
        legs = state["leg_joints"]
    except KeyError as exc:
        raise RuntimeError(f"机器人状态缺少字段：{exc.args[0]}") from exc
    waist_values = _joint_values(waist, (31, 32))
    leg_values = _joint_values(legs, (51, 52))
    vector = np.asarray((*waist_values, *leg_values), dtype=np.float64)
    if not np.all(np.isfinite(vector)):
        raise RuntimeError("腰腿关节状态包含非有限数值")
    return waist, legs, vector


def _verify_body_is_still(
    initial: np.ndarray,
    current: np.ndarray,
    tolerance_rad: float,
) -> None:
    differences = np.abs(current - initial)
    if np.any(differences > tolerance_rad):
        names = (31, 32, 51, 52)
        details = ", ".join(
            f"{name}={difference:.4f}rad"
            for name, difference in zip(names, differences)
            if difference > tolerance_rad
        )
        raise RuntimeError(
            "零位方向 Cartesian 执行期间腰腿发生移动：" + details
        )


def _execute_cartesian_pose(
    controller: Any,
    hand: str,
    target_pose_waist: Sequence[float],
    motion_id: int,
) -> None:
    target = [float(value) for value in target_pose_waist]
    waypoints = PoseArray(
        pose_array_data=[target],
        coordinate_system_type=Coordinate.CoordinateSystem.WAIST_YAW_LINK,
        rotation_form_type=Rotation.FormType.XYZW,
    )
    result = controller.moveit.reach_cartesian_and_wait(
        group=f"{hand}_arm",
        mode="plan_and_execute",
        use_cartesian_path=True,
        left_motion_id=motion_id if hand == "left" else None,
        right_motion_id=motion_id if hand == "right" else None,
        left_waypoints=waypoints if hand == "left" else None,
        right_waypoints=waypoints if hand == "right" else None,
        vel_scale=controller.speed,
        acc_scale=controller.acceleration,
        timeout=controller.timeout,
    )
    overall_ok, arm_results = result
    arm_ok = arm_results[0] if hand == "left" else arm_results[1]
    print(f"Body-zero Cartesian MoveIt result: {result}", flush=True)
    if not (bool(overall_ok) and arm_ok == 1):
        raise RuntimeError("Body-zero Cartesian planning/execution failed")


def move_cartesian_relative_body_zero(
    controller: Any,
    hand: str,
    axis: str,
    delta_m: float,
    *,
    motion_id: int = 1,
    max_segment_m: float = 0.08,
    body_joint_tolerance_rad: float = BODY_JOINT_TOLERANCE_RAD,
) -> int:
    """Move the TCP along an all-zero-body X/Y/Z direction.

    The fixed direction is defined by joints 31, 32, 51 and 52 all being
    zero.  The target is converted to the live WAIST_YAW_LINK frame for each
    Cartesian segment.  Waist and leg joints must remain stationary.

    Returns the next available MoveIt motion ID.
    """
    normalized_axis = str(axis).lower()
    if normalized_axis not in {"x", "y", "z"}:
        raise ValueError("axis must be x, y or z")
    if hand not in {"left", "right"}:
        raise ValueError("hand must be left or right")
    if not math.isfinite(float(delta_m)):
        raise ValueError("delta_m must be finite")
    if max_segment_m <= 0.0:
        raise ValueError("max_segment_m must be positive")
    if body_joint_tolerance_rad <= 0.0:
        raise ValueError("body_joint_tolerance_rad must be positive")
    if not isinstance(motion_id, int) or motion_id < 1:
        raise ValueError("motion_id must be a positive integer")

    initial_state = controller.get_robot_state()
    initial_waist, initial_legs, initial_body = _body_joints(initial_state)
    initial_pose_waist = controller.get_end_effector_poses()[hand]
    initial_pose_zero = waist_yaw_to_body_zero(
        initial_pose_waist,
        initial_waist,
        initial_legs,
    )
    axis_index = "xyz".index(normalized_axis)
    target_pose_zero = initial_pose_zero.copy()
    target_pose_zero[axis_index] += float(delta_m)

    min_segment_m = min(0.01, max_segment_m)
    active_segment_m = max_segment_m
    max_attempts = max(1, math.ceil(abs(float(delta_m)) / min_segment_m) + 10)
    convergence_tolerance_m = 1e-4

    print(
        f"Body-zero relative {normalized_axis.upper()}: "
        f"current={initial_pose_zero[axis_index]:.6f}, "
        f"delta={float(delta_m):+.6f}m, "
        f"target={target_pose_zero[axis_index]:.6f}",
        flush=True,
    )

    for segment_index in range(1, max_attempts + 1):
        state = controller.get_robot_state()
        waist, legs, current_body = _body_joints(state)
        _verify_body_is_still(
            initial_body,
            current_body,
            body_joint_tolerance_rad,
        )
        current_pose_waist = controller.get_end_effector_poses()[hand]
        current_pose_zero = waist_yaw_to_body_zero(
            current_pose_waist,
            waist,
            legs,
        )
        remaining = target_pose_zero[axis_index] - current_pose_zero[axis_index]
        if abs(remaining) <= convergence_tolerance_m:
            return motion_id

        step = math.copysign(min(abs(remaining), active_segment_m), remaining)
        segment_pose_zero = target_pose_zero.copy()
        segment_pose_zero[axis_index] = current_pose_zero[axis_index] + step
        segment_pose_waist = body_zero_to_waist_yaw(
            segment_pose_zero,
            waist,
            legs,
        )
        print(
            f"Body-zero {normalized_axis.upper()} segment {segment_index}: "
            f"step={abs(step):.6f}m, remaining={abs(remaining):.6f}m, "
            f"live_target_xyz={segment_pose_waist[:3].tolist()}",
            flush=True,
        )
        try:
            _execute_cartesian_pose(
                controller,
                hand,
                segment_pose_waist,
                motion_id,
            )
        except RuntimeError as exc:
            motion_id += 1
            if active_segment_m <= min_segment_m + 1e-12:
                raise RuntimeError(
                    f"Body-zero {normalized_axis.upper()} failed at minimum "
                    f"segment {min_segment_m:.3f}m"
                ) from exc
            active_segment_m = max(min_segment_m, active_segment_m / 2.0)
            print(
                "Body-zero segment failed; retrying with "
                f"{active_segment_m:.3f}m segments",
                flush=True,
            )
            continue

        motion_id += 1
        if abs(remaining) <= active_segment_m + 1e-12:
            final_state = controller.get_robot_state()
            final_waist, final_legs, final_body = _body_joints(final_state)
            _verify_body_is_still(
                initial_body,
                final_body,
                body_joint_tolerance_rad,
            )
            final_pose_zero = waist_yaw_to_body_zero(
                controller.get_end_effector_poses()[hand],
                final_waist,
                final_legs,
            )
            final_error = float(
                np.linalg.norm(final_pose_zero[:3] - target_pose_zero[:3])
            )
            print(
                f"Body-zero move complete: position_error={final_error:.6f}m",
                flush=True,
            )
            if final_error <= COMPLETION_TOLERANCE_M:
                return motion_id

    raise RuntimeError(
        f"Body-zero {normalized_axis.upper()} move did not converge"
    )
