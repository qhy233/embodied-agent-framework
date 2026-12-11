#!/usr/bin/env python3
"""Wrist RGB-D YOLO guided orange-bag grasping without a prepare pose.

The default mode only detects and saves the target. Add ``--execute`` to open
the selected gripper, move Z -> Y -> X with MoveIt, and close the gripper.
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
from typing import Any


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
from grasp.grasp_pipeline.hotel.luggage_grasp_pipeline import (  # noqa: E402
    compensate_gripper_length,
)
from grasp.perception import Deprojector  # noqa: E402
from grasp.vision.common import (  # noqa: E402
    CalibrationCheckedCamera,
    RosWristCamera,
    VisionError,
    WristCameraConfig,
)
from grasp.vision.hotel import detect_hotel_objects  # noqa: E402
from rule_based_moveit_station import RuleBasedStation  # noqa: E402


DEFAULT_CALIBRATION = GRASP_ROOT / "perception" / "config" / "camera_calibration_24.json"
DEFAULT_OUTPUT_ROOT = PIPELINE_ROOT / "runs" / "bag_grasp"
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
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument(
        "--hand",
        choices=("auto", "left", "right"),
        default="auto",
        help="automatically choose a wrist/hand, or force left/right; default auto",
    )
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--gripper-length-m", type=float, default=0.175)
    parser.add_argument("--max-cartesian-segment-m", type=float, default=0.08)
    parser.add_argument("--speed", type=float, default=0.03)
    parser.add_argument("--acceleration", type=float, default=0.03)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--settle-seconds", type=float, default=3.0)
    parser.add_argument("--gripper-close-value", type=float, default=1.0)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.frames <= 0:
        parser.error("--frames must be positive")
    if not 0.0 <= args.confidence <= 1.0:
        parser.error("--confidence must be in [0, 1]")
    if args.gripper_length_m < 0:
        parser.error("--gripper-length-m must be non-negative")
    if args.max_cartesian_segment_m <= 0:
        parser.error("--max-cartesian-segment-m must be positive")
    if not 0 < args.speed <= 1 or not 0 < args.acceleration <= 1:
        parser.error("speed and acceleration must be in (0, 1]")
    if args.timeout <= 0 or args.settle_seconds < 0:
        parser.error("timeout must be positive and settle-seconds non-negative")
    if not 0 <= args.gripper_close_value <= 1:
        parser.error("gripper-close-value must be in [0, 1]")
    return args


def select_best_bag(
    frame_candidates: list[tuple[Any, dict[str, object]]],
) -> tuple[Any, dict[str, object]] | None:
    """Choose the highest-confidence bag, then the nearest one."""
    valid = [
        item
        for item in frame_candidates
        if item[1].get("average_depth") is not None
    ]
    if not valid:
        return None
    return min(
        valid,
        key=lambda pair: (
            -float(pair[1]["confidence"]),
            float(pair[1]["average_depth"]),
        ),
    )


def save_annotated(rgb: Any, detection: dict[str, object], output: Path) -> None:
    import cv2
    import numpy as np

    output.parent.mkdir(parents=True, exist_ok=True)
    frame = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    x1, y1, x2, y2 = (int(value) for value in detection["bbox"])
    u, v = (int(value) for value in detection["center"])
    confidence = float(detection["confidence"])
    depth_m = float(detection["average_depth"])
    color = (0, 140, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    cv2.drawMarker(frame, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
    cv2.putText(
        frame,
        f"orange_bag {confidence:.3f} {depth_m:.3f}m",
        (max(0, x1), max(28, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
        cv2.LINE_AA,
    )
    if not cv2.imwrite(str(output), frame):
        raise RuntimeError(f"failed to save {output}")


def main(
    argv: list[str] | None = None,
    *,
    station: RuleBasedStation | None = None,
) -> int:
    args = parse_args(argv)
    calibration = args.calibration.expanduser().resolve()
    run_dir = args.output_dir.expanduser().resolve() / datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    image_path = run_dir / "detection.jpg"
    result_path = run_dir / "result.json"

    print(f"mode: {'EXECUTE' if args.execute else 'OBSERVE ONLY'}")
    print(f"hand: {args.hand}")
    print("target: 橙色包 (YOLO class 0)")
    print("prepare_pose: NONE")
    print(f"confidence: {args.confidence:.3f}")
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
        current_poses = {
            hand: [float(value) for value in pose]
            for hand, pose in controller.get_end_effector_poses().items()
            if hand in hands
        }
        candidates: list[dict[str, object]] = []
        detection_errors: dict[str, str] = {}
        for hand in hands:
            candidate_image = (
                run_dir / f"detection_{hand}.jpg" if args.hand == "auto" else image_path
            )
            try:
                deprojector = Deprojector(controller.station, calibration, hand)
                camera = CalibrationCheckedCamera(
                    RosWristCamera(WRIST_CAMERAS[hand]), deprojector.image_size
                )
                frame_candidates: list[tuple[Any, dict[str, object]]] = []
                for rgb, depth, _intrinsics in camera.snapshots(args.frames):
                    detections = detect_hotel_objects(
                        rgb,
                        depth,
                        nearest_only=True,
                        confidence_threshold=args.confidence,
                    )["橙色包"]
                    if detections:
                        frame_candidates.append((rgb, detections[0]))
                selected_frame = select_best_bag(frame_candidates)
                if selected_frame is None:
                    raise VisionError(
                        f"no orange bag with valid depth in {args.frames} frames"
                    )
                rgb, detection = selected_frame
                save_annotated(rgb, detection, candidate_image)
                u, v = (int(value) for value in detection["center"])
                depth_m = float(detection["average_depth"])
                raw_pose = deprojector.deproject([u, v, depth_m], face_target=False)
                raw_target_xyz = [float(value) for value in raw_pose[:3]]
                current_pose = current_poses[hand]
                target_xyz, hand_z_axis_waist = compensate_gripper_length(
                    raw_target_xyz, current_pose[3:], args.gripper_length_m
                )
                motion_distance = math.dist(current_pose[:3], target_xyz)
                candidates.append(
                    {
                        "hand": hand,
                        "detection": detection,
                        "raw_target_xyz": raw_target_xyz,
                        "target_xyz": target_xyz,
                        "current_pose": current_pose,
                        "hand_z_axis_waist": hand_z_axis_waist,
                        "motion_distance": motion_distance,
                        "image_path": candidate_image,
                    }
                )
                print(
                    f"{hand} candidate: confidence={float(detection['confidence']):.3f}, "
                    f"depth={depth_m:.3f}m, distance={motion_distance:.3f}m",
                    flush=True,
                )
            except (VisionError, RuntimeError, ValueError) as exc:
                detection_errors[hand] = str(exc)
                print(f"{hand} candidate unavailable: {exc}", flush=True)

        if not candidates:
            failure = {
                "status": "not_detected",
                "requested_hand": args.hand,
                "target_class": "橙色包",
                "errors": detection_errors,
            }
            result_path.write_text(
                json.dumps(failure, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(json.dumps(failure, ensure_ascii=False, indent=2))
            return 2

        selected = min(
            candidates,
            key=lambda item: (
                -float(item["detection"]["confidence"]),
                float(item["motion_distance"]),
            ),
        )
        hand = str(selected["hand"])
        detection = selected["detection"]
        raw_target_xyz = selected["raw_target_xyz"]
        target_xyz = selected["target_xyz"]
        current_pose = selected["current_pose"]
        if selected["image_path"] != image_path:
            shutil.copyfile(selected["image_path"], image_path)
        quaternion = current_pose[3:]
        targets = axis_targets(current_pose, target_xyz)
        summary = {
            "status": "detected",
            "requested_hand": args.hand,
            "selected_hand": hand,
            "camera": hand,
            "target_class": "橙色包",
            "prepare_pose": None,
            "detection": detection,
            "raw_target_waist_xyz": raw_target_xyz,
            "gripper_length_m": float(args.gripper_length_m),
            "gripper_offset_frame": "hand",
            "hand_z_axis_waist": selected["hand_z_axis_waist"],
            "target_waist_xyz": target_xyz,
            "current_tcp_pose": current_pose,
            "preserved_quaternion_xyzw": quaternion,
            "axis_order": ["z", "y", "x"],
            "axis_targets": {axis: pose for axis, pose in targets},
            "annotated_image": str(image_path),
            "detection_errors": detection_errors,
        }
        result_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if not args.execute:
            print("Detection complete. Inspect detection.jpg before using --execute.")
            return 0

        print("re-enabling arm controller before bag grasp", flush=True)
        controller.prepare_arm_for_motion()
        controller.control_gripper("open", hand)
        time.sleep(args.settle_seconds)
        motion_id = 1
        for axis, value in zip(
            ("z", "y", "x"), (target_xyz[2], target_xyz[1], target_xyz[0])
        ):
            motion_id = move_cartesian_axis_segmented(
                controller,
                hand,
                axis,
                value,
                quaternion,
                motion_id,
                args.max_cartesian_segment_m,
                allow_pose_fallback=True,
            )
            time.sleep(args.settle_seconds)

        controller.control_gripper("set", hand, args.gripper_close_value)
        time.sleep(args.settle_seconds)
        summary["status"] = "grasped"
        summary["final_tcp_pose"] = [
            float(value) for value in controller.get_end_effector_poses()[hand]
        ]
        result_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Orange bag grasp completed; {hand} gripper is closed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
