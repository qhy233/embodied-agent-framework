"""Shared Z/Y/X Cartesian motion used by shop and hotel pipelines."""

from __future__ import annotations

import math
import time
from typing import Any, Sequence

from xrocs.common.data_type import Coordinate, PoseArray, Rotation


AXIS_ORDER = ("z", "y", "x")
COMPLETION_TOLERANCE_M = 0.01
MOTION_VERIFY_TOLERANCE_M = 0.003
MOTION_VERIFY_TIMEOUT_SECONDS = 8.0
PRE_MOTION_SETTLE_SECONDS = 2.0


def axis_targets(
    current_pose: Sequence[float],
    target_xyz: Sequence[float],
) -> list[tuple[str, list[float]]]:
    """Generate theoretical Z, Y, X targets from the initial TCP pose."""
    current = [float(value) for value in current_pose]
    target = [float(value) for value in target_xyz]
    if len(current) != 7 or len(target) != 3:
        raise ValueError("current_pose must have 7 values and target_xyz must have 3")
    quaternion = current[3:]
    return [
        ("z", [current[0], current[1], target[2], *quaternion]),
        ("y", [current[0], target[1], target[2], *quaternion]),
        ("x", [target[0], target[1], target[2], *quaternion]),
    ]


def validate_axis_steps(
    current_xyz: Sequence[float],
    target_xyz: Sequence[float],
    limit_m: float,
) -> None:
    deltas = {
        axis: abs(float(target) - float(current))
        for axis, current, target in zip("xyz", current_xyz, target_xyz)
    }
    too_large = {axis: value for axis, value in deltas.items() if value > limit_m}
    if too_large:
        details = ", ".join(f"{axis}={value:.3f}m" for axis, value in too_large.items())
        raise RuntimeError(f"axis displacement exceeds {limit_m:.3f}m: {details}")


def move_cartesian_axis(
    controller: Any,
    hand: str,
    axis: str,
    axis_value: float,
    quaternion: Sequence[float],
    motion_id: int,
    *,
    use_cartesian_path: bool = True,
) -> list[float]:
    """Read the live TCP, change one axis, then execute one Cartesian path."""
    print(
        f"waiting {PRE_MOTION_SETTLE_SECONDS:.1f}s before {axis.upper()} motion",
        flush=True,
    )
    time.sleep(PRE_MOTION_SETTLE_SECONDS)
    current = controller.get_end_effector_poses()[hand]
    commanded_by_hand = getattr(controller, "_cartesian_commanded_xyz", {})
    preserved = commanded_by_hand.get(hand)
    if preserved is None:
        target = [float(value) for value in current[:3]]
    else:
        target = [float(value) for value in preserved]
        print(
            f"{axis.upper()} preserving previous commanded XYZ={target}; "
            f"live XYZ={[float(value) for value in current[:3]]}",
            flush=True,
        )
    target["xyz".index(axis)] = float(axis_value)
    target.extend(float(value) for value in quaternion)
    waypoints = PoseArray(
        pose_array_data=[target],
        coordinate_system_type=Coordinate.CoordinateSystem.WAIST_YAW_LINK,
        rotation_form_type=Rotation.FormType.XYZW,
    )
    result = controller.moveit.reach_cartesian_and_wait(
        group=f"{hand}_arm",
        mode="plan_and_execute",
        use_cartesian_path=use_cartesian_path,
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
    planning_kind = "Cartesian" if use_cartesian_path else "pose"
    print(f"{axis.upper()} axis {planning_kind} MoveIt result: {result}", flush=True)
    if not (bool(overall_ok) and arm_ok == 1):
        # Do not replace the last known command with one asynchronous state
        # sample. /joint_states can briefly publish an older pose, which would
        # make the retry command the arm backwards.
        if preserved is None:
            commanded_by_hand.pop(hand, None)
        controller._cartesian_commanded_xyz = commanded_by_hand
        raise RuntimeError(
            f"{axis.upper()} axis {planning_kind} planning/execution failed"
        )

    verify_deadline = time.monotonic() + min(
        MOTION_VERIFY_TIMEOUT_SECONDS, float(controller.timeout)
    )
    latest = controller.get_end_effector_poses()[hand]
    while time.monotonic() < verify_deadline:
        actual_value = float(latest["xyz".index(axis)])
        error = abs(float(axis_value) - actual_value)
        if error <= MOTION_VERIFY_TOLERANCE_M:
            print(
                f"{axis.upper()} axis verified: actual={actual_value:.6f}, "
                f"target={float(axis_value):.6f}, error={error:.6f}m",
                flush=True,
            )
            commanded_by_hand[hand] = target[:3]
            controller._cartesian_commanded_xyz = commanded_by_hand
            return target
        time.sleep(0.10)
        latest = controller.get_end_effector_poses()[hand]

    actual_value = float(latest["xyz".index(axis)])
    error = abs(float(axis_value) - actual_value)
    if preserved is None:
        commanded_by_hand[hand] = [float(value) for value in latest[:3]]
    else:
        recovered = [float(value) for value in preserved]
        recovered["xyz".index(axis)] = actual_value
        commanded_by_hand[hand] = recovered
    controller._cartesian_commanded_xyz = commanded_by_hand
    raise RuntimeError(
        f"{axis.upper()} axis MoveIt reported success but TCP did not reach "
        f"the target within {MOTION_VERIFY_TIMEOUT_SECONDS:.1f}s; "
        f"actual={actual_value:.6f}m, target={float(axis_value):.6f}m, "
        f"error={error:.6f}m"
    )


def next_axis_segment_value(
    current_value: float,
    target_value: float,
    max_segment_m: float,
) -> float:
    if max_segment_m <= 0.0:
        raise ValueError("max_segment_m must be positive")
    delta = float(target_value) - float(current_value)
    if abs(delta) <= max_segment_m:
        return float(target_value)
    return float(current_value) + math.copysign(max_segment_m, delta)


def move_cartesian_axis_segmented(
    controller: Any,
    hand: str,
    axis: str,
    axis_value: float,
    quaternion: Sequence[float],
    motion_id: int,
    max_segment_m: float,
    *,
    allow_pose_fallback: bool = False,
) -> int:
    """Execute one axis in bounded segments, retrying with shorter segments.

    When ``allow_pose_fallback`` is enabled, exhausting segmented Cartesian
    retries triggers two final-target fallbacks in order: one direct Cartesian
    request, then ordinary MoveIt pose planning.
    """
    axis_index = "xyz".index(axis)
    initial = controller.get_end_effector_poses()[hand]
    initial_distance = abs(float(axis_value) - float(initial[axis_index]))
    min_segment_m = min(0.01, max_segment_m)
    active_segment_m = max_segment_m
    max_attempts = max(1, math.ceil(initial_distance / min_segment_m) + 10)
    tolerance_m = 1e-4

    for segment_index in range(1, max_attempts + 1):
        current = controller.get_end_effector_poses()[hand]
        commanded = getattr(controller, "_cartesian_commanded_xyz", {}).get(hand)
        if commanded is None:
            current_value = float(current[axis_index])
            current_source = "live"
        else:
            current_value = float(commanded[axis_index])
            current_source = "previous command"
        remaining = float(axis_value) - current_value
        if abs(remaining) <= tolerance_m:
            return motion_id

        segment_target = next_axis_segment_value(
            current_value, axis_value, active_segment_m
        )
        print(
            f"{axis.upper()} segment {segment_index}: current={current_value:.6f} "
            f"({current_source}), "
            f"segment_target={segment_target:.6f}, final_target={axis_value:.6f}, "
            f"step={abs(segment_target-current_value):.6f}m",
            flush=True,
        )
        try:
            move_cartesian_axis(
                controller, hand, axis, segment_target, quaternion, motion_id
            )
        except RuntimeError as exc:
            motion_id += 1
            if active_segment_m <= min_segment_m + 1e-12:
                latest = controller.get_end_effector_poses()[hand]
                latest_value = float(latest[axis_index])
                remaining_error = abs(float(axis_value) - latest_value)
                if remaining_error <= COMPLETION_TOLERANCE_M:
                    print(
                        f"{axis.upper()} accepted after final planning failure: "
                        f"actual={latest_value:.6f}, target={axis_value:.6f}, "
                        f"error={remaining_error:.6f}m",
                        flush=True,
                    )
                    return motion_id
                if allow_pose_fallback:
                    print(
                        f"{axis.upper()} segmented Cartesian exhausted; trying "
                        "one direct Cartesian move to the final target",
                        flush=True,
                    )
                    try:
                        move_cartesian_axis(
                            controller,
                            hand,
                            axis,
                            axis_value,
                            quaternion,
                            motion_id,
                        )
                    except RuntimeError as direct_exc:
                        motion_id += 1
                        exc = direct_exc
                    else:
                        motion_id += 1
                        return motion_id

                    print(
                        f"{axis.upper()} direct Cartesian failed or did not "
                        "reach the target; trying ordinary MoveIt pose planning",
                        flush=True,
                    )
                    try:
                        move_cartesian_axis(
                            controller,
                            hand,
                            axis,
                            axis_value,
                            quaternion,
                            motion_id,
                            use_cartesian_path=False,
                        )
                    except RuntimeError as pose_exc:
                        motion_id += 1
                        exc = pose_exc
                    else:
                        motion_id += 1
                        return motion_id
                latest = controller.get_end_effector_poses()[hand]
                latest_value = float(latest[axis_index])
                remaining_error = abs(float(axis_value) - latest_value)
                attempted = (
                    "segmented Cartesian, direct Cartesian and pose planning"
                    if allow_pose_fallback
                    else f"segmented Cartesian at {min_segment_m:.3f}m"
                )
                raise RuntimeError(
                    f"{axis.upper()} axis failed after {attempted}; "
                    f"actual={latest_value:.6f}m, target={axis_value:.6f}m, "
                    f"remaining={remaining_error:.6f}m"
                ) from exc
            active_segment_m = max(min_segment_m, active_segment_m / 2.0)
            print(
                f"{axis.upper()} segment failed; retrying with "
                f"{active_segment_m:.3f}m segments",
                flush=True,
            )
            continue
        motion_id += 1
        if math.isclose(segment_target, float(axis_value), abs_tol=1e-12):
            final_pose = controller.get_end_effector_poses()[hand]
            final_error = abs(float(axis_value) - float(final_pose[axis_index]))
            print(
                f"{axis.upper()} complete: actual={final_pose[axis_index]:.6f}, "
                f"target={axis_value:.6f}, error={final_error:.6f}m",
                flush=True,
            )
            return motion_id

    raise RuntimeError(f"{axis.upper()} axis did not converge to {axis_value:.6f}m")


def move_cartesian_relative(
    controller: Any,
    hand: str,
    axis: str,
    delta_m: float,
    *,
    motion_id: int = 1,
    max_segment_m: float = 0.08,
) -> int:
    """Move one Cartesian axis relative to the live TCP pose.

    ``delta_m`` is signed: ``0.02`` moves in the positive direction by 2 cm,
    while ``-0.02`` moves in the negative direction by 2 cm.  The TCP
    orientation is read at call time and preserved for the whole move.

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
    if not isinstance(motion_id, int) or motion_id < 1:
        raise ValueError("motion_id must be a positive integer")

    current = controller.get_end_effector_poses()[hand]
    if len(current) != 7:
        raise RuntimeError("current TCP pose must have 7 values")
    axis_index = "xyz".index(normalized_axis)
    target_value = float(current[axis_index]) + float(delta_m)
    quaternion = [float(value) for value in current[3:]]
    print(
        f"Relative {normalized_axis.upper()} move: "
        f"current={current[axis_index]:.6f}, delta={float(delta_m):+.6f}m, "
        f"target={target_value:.6f}",
        flush=True,
    )
    return move_cartesian_axis_segmented(
        controller,
        hand,
        normalized_axis,
        target_value,
        quaternion,
        motion_id,
        max_segment_m,
    )
