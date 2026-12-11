#!/usr/bin/env python3
"""Detect and grasp one luggage-handle rail with the Direct controller.

The pipeline deliberately contains no prepare, lift, carry, navigation, or
post-grasp pose.  Without ``--execute`` it only detects and saves the result.
With ``--execute`` it opens the gripper, moves Y and Z together, moves X last,
then closes the gripper.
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
from typing import Any, Sequence


HOTEL_PIPELINE_ROOT = Path(__file__).resolve().parent
PIPELINE_ROOT = HOTEL_PIPELINE_ROOT.parent
GRASP_ROOT = PIPELINE_ROOT.parent
AGENT_ROOT = GRASP_ROOT.parent
DIRECT_ROOT = GRASP_ROOT / "controllers" / "direct_based"
for path in (AGENT_ROOT, DIRECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from direct_station import DirectStation  # noqa: E402
from grasp.perception import Deprojector  # noqa: E402
from grasp.vision.common import (  # noqa: E402
    CalibrationCheckedCamera,
    RosWristCamera,
    VisionError,
    WristCameraConfig,
)
from grasp.vision.hotel import LuggageVision  # noqa: E402


DEFAULT_CALIBRATION = GRASP_ROOT / "perception" / "config" / "camera_calibration_24.json"
DEFAULT_DIRECT_CONFIG = DIRECT_ROOT / "configuration.toml"
DEFAULT_OUTPUT_ROOT = PIPELINE_ROOT / "runs" / "luggage_grasp_direct"
TCP_VERIFY_TOLERANCE_M = 0.01
WRIST_CAMERAS = {
    hand: WristCameraConfig(
        arm=hand,
        color_topic=f"/realcam_{hand}_hand/realcam_{hand}_hand/color/image_rect_raw",
        depth_topic=(
            f"/realcam_{hand}_hand/realcam_{hand}_hand/"
            "aligned_depth_to_color/image_raw"
        ),
        camera_info_topic=(
            f"/realcam_{hand}_hand/realcam_{hand}_hand/color/camera_info"
        ),
        depth_scale_16u=0.001,
        timeout_sec=10.0,
    )
    for hand in ("left", "right")
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--config", type=Path, default=DEFAULT_DIRECT_CONFIG)
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument(
        "--hand", choices=("auto", "left", "right"), default="auto"
    )
    parser.add_argument(
        "--rail-selection",
        choices=("nearest", "left", "right"),
        default="nearest",
    )
    parser.add_argument("--gripper-length-m", type=float, default=0.175)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--settle-seconds", type=float, default=1.0)
    parser.add_argument("--gripper-close-value", type=float, default=1.0)
    parser.add_argument("--verify-tolerance-m", type=float, default=TCP_VERIFY_TOLERANCE_M)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.frames <= 0:
        parser.error("--frames must be positive")
    if args.gripper_length_m < 0.0:
        parser.error("--gripper-length-m must be non-negative")
    if args.timeout <= 0.0:
        parser.error("--timeout must be positive")
    if args.settle_seconds < 0.0:
        parser.error("--settle-seconds must be non-negative")
    if not 0.0 <= args.gripper_close_value <= 1.0:
        parser.error("--gripper-close-value must be in [0, 1]")
    if args.verify_tolerance_m <= 0.0:
        parser.error("--verify-tolerance-m must be positive")
    return args


def build_zy_then_x_targets(
    current_pose: Sequence[float], target_xyz: Sequence[float]
) -> tuple[list[float], list[float]]:
    """Return a simultaneous-YZ target followed by the final-X target."""
    current = [float(value) for value in current_pose]
    target = [float(value) for value in target_xyz]
    if len(current) != 7 or len(target) != 3:
        raise ValueError("current_pose must have 7 values and target_xyz must have 3")
    if not all(math.isfinite(value) for value in current + target):
        raise ValueError("TCP targets must be finite")
    quaternion = current[3:]
    zy_target = [current[0], target[1], target[2], *quaternion]
    x_target = [target[0], target[1], target[2], *quaternion]
    return zy_target, x_target


def compensate_gripper_length(
    grasp_point_waist: Sequence[float],
    quaternion_xyzw: Sequence[float],
    gripper_length_m: float,
) -> tuple[list[float], list[float]]:
    """Offset the TCP along hand-frame +Z for a gripper extending along -Z."""
    x, y, z, w = (float(value) for value in quaternion_xyzw)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 1e-12:
        raise ValueError("hand endpoint quaternion norm must be positive")
    x, y, z, w = (value / norm for value in (x, y, z, w))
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


def wait_for_target(
    controller: DirectStation,
    hand: str,
    target: Sequence[float],
    *,
    axes: str,
    tolerance_m: float,
    timeout_s: float,
) -> list[float]:
    """Require every requested TCP axis to be within its linear tolerance."""
    if not axes or any(axis not in "xyz" for axis in axes):
        raise ValueError("axes must contain one or more of x, y and z")
    axis_indices = [(axis, "xyz".index(axis)) for axis in dict.fromkeys(axes)]
    deadline = time.monotonic() + float(timeout_s)
    latest: list[float] | None = None
    latest_errors: dict[str, float] = {}
    while time.monotonic() < deadline:
        latest = controller.get_end_effector_poses()[hand]
        latest_errors = {
            axis: abs(float(latest[index]) - float(target[index]))
            for axis, index in axis_indices
        }
        if all(error <= tolerance_m for error in latest_errors.values()):
            details = ", ".join(
                f"{axis}={error:.6f}m" for axis, error in latest_errors.items()
            )
            print(f"Direct TCP verified: {details}", flush=True)
            return latest
        time.sleep(0.1)
    raise RuntimeError(
        "Direct action returned but TCP axes did not reach their targets; "
        f"actual={None if latest is None else latest[:3]}, "
        f"target={list(target[:3])}, errors={latest_errors}, "
        f"per_axis_tolerance={tolerance_m:.4f}m"
    )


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
                observation = LuggageVision(
                    camera,
                    detection_frame_count=args.frames,
                    selection=args.rail_selection,
                ).detect(annotated_output=candidate_image)
                u, v = observation.center_px
                raw_pose = deprojector.deproject(
                    [u, v, observation.depth_m], face_target=False
                )
                raw_target_xyz = [float(value) for value in raw_pose[:3]]
                current_pose = current_poses[hand]
                target_xyz, hand_z_axis_waist = compensate_gripper_length(
                    raw_target_xyz, current_pose[3:], args.gripper_length_m
                )
                zy_target, x_target = build_zy_then_x_targets(
                    current_pose, target_xyz
                )
                candidates.append(
                    {
                        "hand": hand,
                        "observation": observation,
                        "raw_target_xyz": raw_target_xyz,
                        "target_xyz": target_xyz,
                        "current_pose": current_pose,
                        "hand_z_axis_waist": hand_z_axis_waist,
                        "motion_distance": math.dist(current_pose[:3], target_xyz),
                        "zy_target": zy_target,
                        "x_target": x_target,
                        "image_path": candidate_image,
                    }
                )
            except (VisionError, RuntimeError, ValueError) as exc:
                detection_errors[hand] = str(exc)
                if candidate_image.is_file():
                    diagnostic_images[hand] = str(candidate_image)
                print(f"{hand} candidate unavailable: {exc}", flush=True)

        if not candidates:
            summary = {
                "status": "not_detected",
                "requested_hand": args.hand,
                "errors": detection_errors,
                "diagnostic_images": diagnostic_images,
            }
            result_path.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            return 2

        selected = min(
            candidates,
            key=lambda item: (
                item["motion_distance"], -item["observation"].score
            ),
        )
        hand = selected["hand"]
        if selected["image_path"] != image_path:
            shutil.copyfile(selected["image_path"], image_path)

        summary = {
            "status": "detected",
            "controller": "direct",
            "requested_hand": args.hand,
            "selected_hand": hand,
            "rail_selection": args.rail_selection,
            "observation": selected["observation"].as_dict(),
            "raw_target_waist_xyz": selected["raw_target_xyz"],
            "gripper_length_m": args.gripper_length_m,
            "gripper_offset_frame": "hand",
            "hand_z_axis_waist": selected["hand_z_axis_waist"],
            "target_waist_xyz": selected["target_xyz"],
            "current_tcp_pose": selected["current_pose"],
            "motion_sequence": ["yz_together", "x", "gripper_close"],
            "zy_target_pose": selected["zy_target"],
            "x_target_pose": selected["x_target"],
            "annotated_image": str(image_path),
            "detection_errors": detection_errors,
            "motion_status": "not_started",
        }
        result_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if not args.execute:
            print("Detection complete; no arm or gripper command was sent.")
            return 0

        # Check both complete poses before opening the gripper or moving.
        for name, target in (
            ("Y+Z", selected["zy_target"]),
            ("X", selected["x_target"]),
        ):
            if not controller.check_tcp_reachability(hand, target):
                summary["motion_status"] = "unreachable"
                summary["motion_error"] = f"{name} target is unreachable"
                result_path.write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                raise RuntimeError(summary["motion_error"])

        summary["motion_status"] = "started"
        controller.control_gripper("open", hand)
        time.sleep(args.settle_seconds)
        try:
            if not controller.move_tcp(
                hand, selected["zy_target"], check_reachability=False
            ):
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

            if not controller.move_tcp(
                hand, selected["x_target"], check_reachability=False
            ):
                raise RuntimeError("Direct X motion failed")
            wait_for_target(
                controller,
                hand,
                selected["x_target"],
                axes="xyz",
                tolerance_m=args.verify_tolerance_m,
                timeout_s=args.timeout,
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

        controller.control_gripper("set", hand, args.gripper_close_value)
        time.sleep(args.settle_seconds)
        summary["status"] = "grasped"
        summary["motion_status"] = "completed"
        summary["final_tcp_pose"] = controller.get_end_effector_poses()[hand]
        result_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Direct luggage grasp completed; {hand} gripper is closed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
