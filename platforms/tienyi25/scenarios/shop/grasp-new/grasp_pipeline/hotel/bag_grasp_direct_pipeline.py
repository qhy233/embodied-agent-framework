#!/usr/bin/env python3
"""Detect and grasp an orange bag with the Direct controller.

Without ``--execute`` this only detects and saves the target.  Execution opens
the selected gripper, moves Y and Z together, moves X last, and closes it.  No
prepare, lift, carry, navigation, or post-grasp pose is included.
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
DIRECT_ROOT = GRASP_ROOT / "controllers" / "direct_based"
for path in (AGENT_ROOT, DIRECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from direct_station import DirectStation  # noqa: E402
from grasp.grasp_pipeline.hotel.luggage_grasp_direct_pipeline import (  # noqa: E402
    WRIST_CAMERAS,
    build_zy_then_x_targets,
    compensate_gripper_length,
    wait_for_target,
)
from grasp.perception import Deprojector  # noqa: E402
from grasp.vision.common import (  # noqa: E402
    CalibrationCheckedCamera,
    RosWristCamera,
    VisionError,
)
from grasp.vision.hotel import detect_hotel_objects  # noqa: E402


DEFAULT_CALIBRATION = GRASP_ROOT / "perception" / "config" / "camera_calibration_24.json"
DEFAULT_DIRECT_CONFIG = DIRECT_ROOT / "configuration.toml"
DEFAULT_OUTPUT_ROOT = PIPELINE_ROOT / "runs" / "bag_grasp_direct"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--config", type=Path, default=DEFAULT_DIRECT_CONFIG)
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("--hand", choices=("auto", "left", "right"), default="auto")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--gripper-length-m", type=float, default=0.175)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--settle-seconds", type=float, default=1.0)
    parser.add_argument("--gripper-close-value", type=float, default=1.0)
    parser.add_argument("--verify-tolerance-m", type=float, default=0.01)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.frames <= 0:
        parser.error("--frames must be positive")
    if not 0.0 <= args.confidence <= 1.0:
        parser.error("--confidence must be in [0, 1]")
    if args.gripper_length_m < 0.0:
        parser.error("--gripper-length-m must be non-negative")
    if args.timeout <= 0.0 or args.settle_seconds < 0.0:
        parser.error("timeout must be positive and settle-seconds non-negative")
    if not 0.0 <= args.gripper_close_value <= 1.0:
        parser.error("--gripper-close-value must be in [0, 1]")
    if args.verify_tolerance_m <= 0.0:
        parser.error("--verify-tolerance-m must be positive")
    return args


def select_best_bag(
    frame_candidates: list[tuple[Any, dict[str, object]]],
) -> tuple[Any, dict[str, object]] | None:
    valid = [item for item in frame_candidates if item[1].get("average_depth") is not None]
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
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 140, 255), 3)
    cv2.drawMarker(frame, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
    cv2.putText(
        frame,
        f"orange_bag {float(detection['confidence']):.3f} "
        f"{float(detection['average_depth']):.3f}m",
        (max(0, x1), max(28, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 140, 255),
        2,
        cv2.LINE_AA,
    )
    if not cv2.imwrite(str(output), frame):
        raise RuntimeError(f"failed to save {output}")


def main(
    argv: list[str] | None = None,
    *,
    station: DirectStation | None = None,
) -> int:
    args = parse_args(argv)
    calibration = args.calibration.expanduser().resolve()
    config = args.config.expanduser().resolve()
    run_dir = args.output_dir.expanduser().resolve() / datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    image_path = run_dir / "detection.jpg"
    result_path = run_dir / "result.json"

    print(f"mode: {'EXECUTE' if args.execute else 'OBSERVE ONLY'}")
    print(f"hand: {args.hand}")
    print("controller: Direct")
    print("target: 橙色包 (YOLO class 0)")
    print("motion: Y+Z together -> X -> close gripper")
    print("prepare/post-grasp poses: NONE")

    station_context = (
        nullcontext(station)
        if station is not None
        else DirectStation(
            "all" if args.execute else "record",
            timeout=args.timeout,
            config_path=config,
        )
    )
    with station_context as controller:
        hands = ("left", "right") if args.hand == "auto" else (args.hand,)
        current_poses = {
            hand: [float(value) for value in pose]
            for hand, pose in controller.get_end_effector_poses().items()
            if hand in hands
        }
        candidates: list[dict[str, Any]] = []
        errors: dict[str, str] = {}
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
                    raise VisionError("no orange bag with valid depth")
                rgb, detection = selected_frame
                save_annotated(rgb, detection, candidate_image)
                u, v = (int(value) for value in detection["center"])
                raw_pose = deprojector.deproject(
                    [u, v, float(detection["average_depth"])], face_target=False
                )
                raw_target_xyz = [float(value) for value in raw_pose[:3]]
                current_pose = current_poses[hand]
                target_xyz, hand_z_axis = compensate_gripper_length(
                    raw_target_xyz, current_pose[3:], args.gripper_length_m
                )
                zy_target, x_target = build_zy_then_x_targets(current_pose, target_xyz)
                candidates.append(
                    {
                        "hand": hand,
                        "detection": detection,
                        "raw_target_xyz": raw_target_xyz,
                        "target_xyz": target_xyz,
                        "hand_z_axis": hand_z_axis,
                        "current_pose": current_pose,
                        "motion_distance": math.dist(current_pose[:3], target_xyz),
                        "zy_target": zy_target,
                        "x_target": x_target,
                        "image_path": candidate_image,
                    }
                )
            except (VisionError, RuntimeError, ValueError) as exc:
                errors[hand] = str(exc)
                print(f"{hand} candidate unavailable: {exc}", flush=True)

        if not candidates:
            summary = {"status": "not_detected", "errors": errors}
            result_path.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            return 2

        selected = min(
            candidates,
            key=lambda item: (
                -float(item["detection"]["confidence"]),
                item["motion_distance"],
            ),
        )
        hand = selected["hand"]
        if selected["image_path"] != image_path:
            shutil.copyfile(selected["image_path"], image_path)
        summary = {
            "status": "detected",
            "controller": "direct",
            "selected_hand": hand,
            "detection": selected["detection"],
            "raw_target_waist_xyz": selected["raw_target_xyz"],
            "target_waist_xyz": selected["target_xyz"],
            "gripper_length_m": args.gripper_length_m,
            "hand_z_axis_waist": selected["hand_z_axis"],
            "current_tcp_pose": selected["current_pose"],
            "motion_sequence": ["yz_together", "x", "gripper_close"],
            "zy_target_pose": selected["zy_target"],
            "x_target_pose": selected["x_target"],
            "annotated_image": str(image_path),
            "detection_errors": errors,
            "motion_status": "not_started",
        }
        result_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if not args.execute:
            return 0

        for name, target in (("Y+Z", selected["zy_target"]), ("X", selected["x_target"])):
            if not controller.check_tcp_reachability(hand, target):
                raise RuntimeError(f"{name} target is unreachable")
        summary["motion_status"] = "started"
        controller.control_gripper("open", hand)
        time.sleep(args.settle_seconds)
        try:
            if not controller.move_tcp(hand, selected["zy_target"], check_reachability=False):
                raise RuntimeError("Direct simultaneous Y/Z motion failed")
            wait_for_target(
                controller,
                hand,
                selected["zy_target"],
                axes="yz",
                tolerance_m=args.verify_tolerance_m,
                timeout_s=args.timeout,
            )
            time.sleep(args.settle_seconds)
            if not controller.move_tcp(hand, selected["x_target"], check_reachability=False):
                raise RuntimeError("Direct X motion failed")
            wait_for_target(
                controller,
                hand,
                selected["x_target"],
                axes="xyz",
                tolerance_m=args.verify_tolerance_m,
                timeout_s=args.timeout,
            )
        except RuntimeError as exc:
            summary["motion_status"] = "failed"
            summary["motion_error"] = str(exc)
            result_path.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            raise
        controller.control_gripper("set", hand, args.gripper_close_value)
        time.sleep(args.settle_seconds)
        summary["status"] = "grasped"
        summary["motion_status"] = "completed"
        summary["final_tcp_pose"] = controller.get_end_effector_poses()[hand]
        result_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
