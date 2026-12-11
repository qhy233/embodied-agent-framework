#!/usr/bin/env python3
"""Move one TienYi2Pro arm TCP through MoveIt.

Dry-run is the default. Add --execute only after checking the target.
"""

from __future__ import annotations

import argparse
import math
import time

from xrocs.common.data_type import Coordinate, PoseArray, Rotation

from rule_based_moveit_station import RuleBasedStation


POSITION_TOLERANCE_M = 0.01
ORIENTATION_TOLERANCE_DEG = 10.0
FINAL_STATE_TIMEOUT_S = 3.0


def quaternion_error_degrees(actual, target) -> float:
    actual_norm = math.sqrt(sum(float(value) ** 2 for value in actual))
    target_norm = math.sqrt(sum(float(value) ** 2 for value in target))
    if actual_norm <= 1e-12 or target_norm <= 1e-12:
        return math.inf
    dot = sum(
        float(left) * float(right) for left, right in zip(actual, target)
    ) / (actual_norm * target_norm)
    dot = min(1.0, max(-1.0, abs(dot)))
    return math.degrees(2.0 * math.acos(dot))


def wait_for_verified_target(controller, hand: str, target) -> bool:
    """Resolve an early failure report by checking the settled live TCP."""
    deadline = time.monotonic() + FINAL_STATE_TIMEOUT_S
    while True:
        actual = [float(value) for value in controller.get_end_effector_poses()[hand]]
        xyz_errors = [
            abs(actual[index] - float(target[index])) for index in range(3)
        ]
        orientation_error = quaternion_error_degrees(actual[3:7], target[3:7])
        print(
            "MoveIt final-state verification: "
            f"actual={actual}, max_xyz_error={max(xyz_errors):.6f}m, "
            f"orientation_error={orientation_error:.3f}deg",
            flush=True,
        )
        if (
            max(xyz_errors) <= POSITION_TOLERANCE_M
            and orientation_error <= ORIENTATION_TOLERANCE_DEG
        ):
            print(
                "Early failure report overridden: live TCP reached the target.",
                flush=True,
            )
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hand", choices=("left", "right"), required=True)
    parser.add_argument(
        "--target",
        type=float,
        nargs=7,
        metavar=("X", "Y", "Z", "QX", "QY", "QZ", "QW"),
        required=True,
        help="TCP target in WAIST_YAW_LINK: x y z qx qy qz qw",
    )
    parser.add_argument(
        "--cartesian-path",
        action="store_true",
        help="Request a Cartesian path instead of ordinary pose planning",
    )
    parser.add_argument("--speed", type=float, default=0.05)
    parser.add_argument("--acceleration", type=float, default=0.05)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Ask MoveIt to plan without enabling or moving the real arm",
    )
    parser.add_argument("--execute", action="store_true")
    return parser


def execute(args: argparse.Namespace) -> bool:
    waypoints = PoseArray(
        pose_array_data=[[float(value) for value in args.target]],
        coordinate_system_type=Coordinate.CoordinateSystem.WAIST_YAW_LINK,
        rotation_form_type=Rotation.FormType.XYZW,
    )

    with RuleBasedStation(
        "pose",
        speed=args.speed,
        acceleration=args.acceleration,
        timeout=args.timeout,
    ) as controller:
        current = controller.moveit.get_transformation_between_frames(
            "waist_yaw_link", f"{args.hand}_tcp_link"
        )
        print(f"MoveIt current TCP in waist_yaw_link: {current}")

        if not args.plan_only:
            # XARM-required sequence before the MoveIt execution command.
            controller._prepare_arm()

        result = controller.moveit.reach_cartesian_and_wait(
            group=f"{args.hand}_arm",
            mode="plan" if args.plan_only else "plan_and_execute",
            use_cartesian_path=args.cartesian_path,
            left_motion_id=1 if args.hand == "left" else None,
            right_motion_id=1 if args.hand == "right" else None,
            left_waypoints=waypoints if args.hand == "left" else None,
            right_waypoints=waypoints if args.hand == "right" else None,
            vel_scale=args.speed,
            acc_scale=args.acceleration,
            timeout=args.timeout,
        )

        overall_ok, arm_results = result
        arm_ok = arm_results[0] if args.hand == "left" else arm_results[1]
        print(f"MoveIt result: {result}")
        # xrocs动作报告协议返回整数1/0，而不是Python单例True/False。
        if bool(overall_ok) and arm_ok == 1:
            return True
        print(
            "Initial MoveIt result reported failure; waiting for the final "
            "action report and verifying the live TCP without resending motion.",
            flush=True,
        )
        return wait_for_verified_target(controller, args.hand, args.target)


def main() -> int:
    args = build_parser().parse_args()
    if args.plan_only and args.execute:
        raise ValueError("--plan-only 和 --execute 不能同时使用")
    if not 0.0 < args.speed <= 1.0:
        raise ValueError("--speed 必须在 (0, 1] 范围内")
    if not 0.0 < args.acceleration <= 1.0:
        raise ValueError("--acceleration 必须在 (0, 1] 范围内")
    if args.timeout <= 0.0:
        raise ValueError("--timeout 必须大于 0")

    print(f"hand: {args.hand}")
    print("frame: WAIST_YAW_LINK")
    print(f"target [x,y,z,qx,qy,qz,qw]: {args.target}")
    print(f"use_cartesian_path: {args.cartesian_path}")
    print(f"speed/acceleration: {args.speed}/{args.acceleration}")

    if not args.execute and not args.plan_only:
        print("dry-run only; add --execute to move the robot")
        return 0

    return 0 if execute(args) else 1


if __name__ == "__main__":
    raise SystemExit(main())
