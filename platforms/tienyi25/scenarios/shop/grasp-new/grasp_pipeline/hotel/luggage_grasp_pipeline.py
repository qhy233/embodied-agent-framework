#!/usr/bin/env python3
"""Wrist RGB-D guided luggage-handle grasping with automatic hand selection.

The default mode only detects and prints/saves the target. Add ``--execute``
to open the gripper, move Z -> Y -> X with MoveIt, and close the gripper.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime
import json
import math
from pathlib import Path
import shutil
import sys
import time


HOTEL_PIPELINE_ROOT = Path(__file__).resolve().parent
PIPELINE_ROOT = HOTEL_PIPELINE_ROOT.parent
GRASP_ROOT = PIPELINE_ROOT.parent
AGENT_ROOT = GRASP_ROOT.parent
MOVEIT_ROOT = GRASP_ROOT / "controllers" / "moveit_based"
for path in (AGENT_ROOT, MOVEIT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from grasp.grasp_pipeline.common import (  # noqa: E402
    axis_targets,
    move_cartesian_axis_segmented,
)
from grasp.perception import Deprojector  # noqa: E402
from grasp.vision.common import (  # noqa: E402
    CalibrationCheckedCamera,
    RosWristCamera,
    VisionError,
    WristCameraConfig,
)
from grasp.vision.hotel import LuggageVision  # noqa: E402
from rule_based_moveit_station import (  # noqa: E402
    POSES_PATH,
    RuleBasedStation,
    load_pose,
)


DEFAULT_CALIBRATION = GRASP_ROOT / "perception" / "config" / "camera_calibration_24.json"
DEFAULT_OUTPUT_ROOT = PIPELINE_ROOT / "runs" / "luggage_grasp"
WRIST_CAMERAS = {
    hand: WristCameraConfig(
        arm=hand,
        color_topic=f"/realcam_{hand}_hand/realcam_{hand}_hand/color/image_rect_raw",
        depth_topic=(
            f"/realcam_{hand}_hand/realcam_{hand}_hand/"
            "aligned_depth_to_color/image_raw"
        ),
        camera_info_topic=f"/realcam_{hand}_hand/realcam_{hand}_hand/color/camera_info",
        depth_scale_16u=0.001,
        timeout_sec=10.0,
    )
    for hand in ("left", "right")
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--poses-file", type=Path, default=POSES_PATH)
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument(
        "--hand",
        choices=("auto", "left", "right"),
        default="auto",
        help="automatically choose a hand, or force left/right; default auto",
    )
    parser.add_argument(
        "--rail-selection",
        choices=("nearest", "left", "right"),
        default="nearest",
        help="choose one detected rail; default nearest to the wrist camera",
    )
    parser.add_argument(
        "--prepare-pose",
        default="prepare",
        help="named pose executed before wrist-camera detection; default prepare",
    )
    parser.add_argument(
        "--skip-prepare",
        action="store_true",
        help="skip the prepare pose only when the robot is already positioned",
    )
    parser.add_argument(
        "--gripper-length-m",
        type=float,
        default=0.175,
        help=(
            "distance from the MoveIt hand endpoint to the grasp point along "
            "the hand-frame -Z axis; default 0.175 m"
        ),
    )
    parser.add_argument("--max-cartesian-segment-m", type=float, default=0.08)
    parser.add_argument(
        "--axis-order",
        choices=("zyx", "yzx"),
        default="zyx",
        help="Cartesian axis order; default zyx, optionally yzx",
    )
    parser.add_argument("--speed", type=float, default=0.03)
    parser.add_argument("--acceleration", type=float, default=0.03)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--settle-seconds", type=float, default=3.0)
    parser.add_argument("--gripper-close-value", type=float, default=1.0)
    parser.add_argument("--pick-pose", default="pick_small_suitcase")
    parser.add_argument("--move-pose", default="move_small_suitcase")
    parser.add_argument(
        "--skip-post-grasp-poses",
        action="store_true",
        help="stop after closing the gripper; do not execute pick/move poses",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.frames <= 0:
        parser.error("--frames must be positive")
    if args.max_cartesian_segment_m <= 0:
        parser.error("--max-cartesian-segment-m must be positive")
    if args.gripper_length_m < 0:
        parser.error("--gripper-length-m must be non-negative")
    if not 0 < args.speed <= 1 or not 0 < args.acceleration <= 1:
        parser.error("speed and acceleration must be in (0, 1]")
    if not 0 <= args.gripper_close_value <= 1:
        parser.error("gripper close value must be in [0, 1]")
    return args


def validate_post_grasp_pose(pose: dict, pose_name: str) -> None:
    """Require a complete right-arm, waist and leg pose."""
    joints = {int(key) for key in pose.get("joints", {})}
    waist = {int(key) for key in pose.get("waist_joints", {})}
    legs = {int(key) for key in pose.get("leg_joints", {})}
    missing = []
    if not set(range(21, 28)).issubset(joints):
        missing.append("right arm joints 21-27")
    if not {31, 32}.issubset(waist):
        missing.append("waist joints 31-32")
    if not {51, 52}.issubset(legs):
        missing.append("leg joints 51-52")
    if missing:
        raise ValueError(f"post-grasp pose {pose_name!r} is missing: {', '.join(missing)}")


def compensate_gripper_length(
    grasp_point_waist: list[float],
    quaternion_xyzw: list[float],
    gripper_length_m: float,
) -> tuple[list[float], list[float]]:
    """Return the endpoint target for a gripper extending along hand-frame -Z."""
    x, y, z, w = (float(value) for value in quaternion_xyzw)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 1e-12:
        raise ValueError("hand endpoint quaternion norm must be positive")
    x, y, z, w = (value / norm for value in (x, y, z, w))

    # Third column of R_waist_hand: the hand-frame +Z axis expressed in waist.
    hand_z_axis_waist = [
        2.0 * (x * z + w * y),
        2.0 * (y * z - w * x),
        1.0 - 2.0 * (x * x + y * y),
    ]
    target = [
        float(point) + float(gripper_length_m) * axis
        for point, axis in zip(grasp_point_waist, hand_z_axis_waist)
    ]
    return target, hand_z_axis_waist


def wait_for_tcp_stable(
    controller: RuleBasedStation,
    hands: tuple[str, ...],
    timeout_s: float,
) -> None:
    """Wait until every selected TCP is stable across consecutive samples."""
    deadline = time.monotonic() + float(timeout_s)
    previous = None
    stable_samples = 0
    while time.monotonic() < deadline:
        poses = {
            hand: [float(value) for value in pose]
            for hand, pose in controller.get_end_effector_poses().items()
            if hand in hands
        }
        if len(poses) != len(hands):
            stable_samples = 0
        elif previous is not None:
            max_translation = max(
                math.dist(previous[hand][:3], poses[hand][:3]) for hand in hands
            )
            if max_translation <= 0.0005:
                stable_samples += 1
            else:
                stable_samples = 0
            print(
                f"prepare stability: delta={max_translation:.6f}m, "
                f"stable_samples={stable_samples}/5",
                flush=True,
            )
            if stable_samples >= 5:
                print("prepare pose is stable; starting detection", flush=True)
                return
        previous = poses
        time.sleep(1.0)
    raise RuntimeError(
        f"prepare pose did not become stable within {float(timeout_s):.1f}s; "
        "camera detection and grasp were not started"
    )


def main(
    argv: list[str] | None = None,
    *,
    station: RuleBasedStation | None = None,
) -> int:
    args = parse_args(argv)
    calibration = args.calibration.expanduser().resolve()
    poses_file = args.poses_file.expanduser().resolve()
    prepare_pose_key, prepare_pose = load_pose(poses_file, args.prepare_pose)
    if args.skip_post_grasp_poses:
        post_grasp_poses = ()
    else:
        pick_pose_key, pick_pose = load_pose(poses_file, args.pick_pose)
        move_pose_key, move_pose = load_pose(poses_file, args.move_pose)
        validate_post_grasp_pose(pick_pose, pick_pose_key)
        validate_post_grasp_pose(move_pose, move_pose_key)
        post_grasp_poses = (
            (pick_pose_key, pick_pose),
            (move_pose_key, move_pose),
        )
    run_dir = args.output_dir.expanduser().resolve() / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)
    image_path = run_dir / "detection.jpg"
    result_path = run_dir / "result.json"

    print(f"mode: {'EXECUTE' if args.execute else 'OBSERVE ONLY'}")
    print(f"hand: {args.hand}")
    print("camera: wrist D405")
    print(f"prepare_pose: {'SKIPPED' if args.skip_prepare else args.prepare_pose}")
    print(
        "post_grasp_poses: "
        + (
            " -> ".join(name for name, _pose in post_grasp_poses)
            if post_grasp_poses
            else "NONE"
        )
    )
    print(f"gripper_length_m: {args.gripper_length_m:.3f} along hand-frame -Z")
    print(f"axis_order: {' -> '.join(args.axis_order.upper())}")
    if not args.execute:
        print("Dry-run: no arm or gripper command will be sent.")

    station_context = (
        nullcontext(station)
        if station is not None
        else RuleBasedStation(
            "all" if args.execute else "record",
            speed=args.speed,
            acceleration=args.acceleration,
            timeout=args.timeout,
        )
    )
    with station_context as controller:
        hands = ("left", "right") if args.hand == "auto" else (args.hand,)
        if not args.skip_prepare:
            if args.execute:
                print(f"execute prepare pose in current station: {prepare_pose_key}")
                controller.move_to_pose(prepare_pose)
                wait_for_tcp_stable(controller, hands, args.timeout)
            else:
                print(f"Dry-run: prepare pose {args.prepare_pose!r} is not executed.")
        current_poses = {
            hand: [float(value) for value in pose]
            for hand, pose in controller.get_end_effector_poses().items()
            if hand in hands
        }
        candidates = []
        detection_errors: dict[str, str] = {}
        diagnostic_images: dict[str, str] = {}
        for hand in hands:
            candidate_image = (
                run_dir / f"detection_{hand}.jpg"
                if args.hand == "auto"
                else image_path
            )
            try:
                deprojector = Deprojector(controller.station, calibration, hand)
                camera = CalibrationCheckedCamera(
                    RosWristCamera(WRIST_CAMERAS[hand]), deprojector.image_size
                )
                vision = LuggageVision(
                    camera,
                    detection_frame_count=args.frames,
                    selection=args.rail_selection,
                )
                observation = vision.detect(annotated_output=candidate_image)
                u, v = observation.center_px
                raw_pose = deprojector.deproject(
                    [u, v, observation.depth_m], face_target=False
                )
                raw_target_xyz = [float(value) for value in raw_pose[:3]]
                current_pose = current_poses[hand]
                target_xyz, hand_z_axis_waist = compensate_gripper_length(
                    raw_target_xyz,
                    current_pose[3:],
                    args.gripper_length_m,
                )
                motion_distance = math.dist(current_pose[:3], target_xyz)
                candidates.append({
                    "hand": hand,
                    "observation": observation,
                    "raw_target_xyz": raw_target_xyz,
                    "target_xyz": target_xyz,
                    "current_pose": current_pose,
                    "hand_z_axis_waist": hand_z_axis_waist,
                    "motion_distance": motion_distance,
                    "image_path": candidate_image,
                })
                print(
                    f"{hand} candidate: distance={motion_distance:.3f}m, "
                    f"depth={observation.depth_m:.3f}m, score={observation.score:.2f}",
                    flush=True,
                )
            except (VisionError, RuntimeError, ValueError) as exc:
                detection_errors[hand] = str(exc)
                if candidate_image.is_file():
                    diagnostic_images[hand] = str(candidate_image)
                print(f"{hand} candidate unavailable: {exc}", flush=True)

        if not candidates:
            failure = {
                "status": "not_detected",
                "requested_hand": args.hand,
                "errors": detection_errors,
                "diagnostic_images": diagnostic_images,
            }
            if len(diagnostic_images) == 1:
                failure["annotated_image"] = next(iter(diagnostic_images.values()))
            result_path.write_text(json.dumps(failure, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(failure, indent=2))
            return 2

        selected = min(
            candidates,
            key=lambda item: (
                item["motion_distance"],
                -item["observation"].score,
            ),
        )
        hand = selected["hand"]
        observation = selected["observation"]
        raw_target_xyz = selected["raw_target_xyz"]
        target_xyz = selected["target_xyz"]
        current_pose = selected["current_pose"]
        if selected["image_path"] != image_path:
            shutil.copyfile(selected["image_path"], image_path)
        quaternion = current_pose[3:]
        z_delta = target_xyz[2] - current_pose[2]
        targets = axis_targets(current_pose, target_xyz)
        summary = {
            "status": "detected",
            "requested_hand": args.hand,
            "selected_hand": hand,
            "camera": hand,
            "rail_selection": args.rail_selection,
            "prepare_pose": None if args.skip_prepare else args.prepare_pose,
            "observation": observation.as_dict(),
            "raw_target_waist_xyz": raw_target_xyz,
            "gripper_length_m": float(args.gripper_length_m),
            "gripper_offset_frame": "hand",
            "hand_z_axis_waist": selected["hand_z_axis_waist"],
            "gripper_offset_waist_xyz": [
                float(args.gripper_length_m) * value
                for value in selected["hand_z_axis_waist"]
            ],
            "target_waist_xyz": target_xyz,
            "current_tcp_pose": current_pose,
            "z_delta_m": z_delta,
            "preserved_quaternion_xyzw": quaternion,
            "axis_targets": {axis: pose for axis, pose in targets},
            "annotated_image": str(image_path),
            "candidate_images": {
                item["hand"]: str(item["image_path"])
                for item in candidates
            },
            "hand_candidates": [
                {
                    "hand": item["hand"],
                    "motion_distance_m": item["motion_distance"],
                    "depth_m": item["observation"].depth_m,
                    "score": item["observation"].score,
                    "target_waist_xyz": item["target_xyz"],
                }
                for item in candidates
            ],
            "detection_errors": detection_errors,
            "post_grasp_pose_sequence": [
                name for name, _pose in post_grasp_poses
            ],
            "completed_post_grasp_poses": [],
            "axis_order": list(args.axis_order),
            "motion_status": "not_started",
        }
        result_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if not args.execute:
            print("Detection complete. Inspect detection.jpg before using --execute.")
            return 0

        controller.control_gripper("open", hand)
        time.sleep(args.settle_seconds)
        motion_id = 1
        summary["motion_status"] = "started"
        axis_values = dict(zip("xyz", target_xyz))
        try:
            for axis in args.axis_order:
                motion_id = move_cartesian_axis_segmented(
                    controller,
                    hand,
                    axis,
                    axis_values[axis],
                    quaternion,
                    motion_id,
                    args.max_cartesian_segment_m,
                    allow_pose_fallback=True,
                )
                time.sleep(args.settle_seconds)
        except RuntimeError as exc:
            summary["motion_status"] = "failed"
            summary["motion_error"] = str(exc)
            result_path.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            raise
        summary["motion_status"] = "reached"

        controller.control_gripper("set", hand, args.gripper_close_value)
        time.sleep(args.settle_seconds)
        for pose_name, pose in post_grasp_poses:
            print(f"execute post-grasp pose: {pose_name}", flush=True)
            controller.move_to_pose(pose)
            summary["completed_post_grasp_poses"].append(pose_name)
            result_path.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            time.sleep(args.settle_seconds)
        final_pose = controller.get_end_effector_poses()[hand]
        summary["status"] = "grasped"
        summary["final_tcp_pose"] = [float(value) for value in final_pose]
        result_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Luggage handle grasp completed; {hand} gripper is closed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
