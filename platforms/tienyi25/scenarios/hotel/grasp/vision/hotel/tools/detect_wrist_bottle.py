#!/usr/bin/env python3
"""Capture wrist RGB-D, YOLO-detect water bottles, deproject center, estimate align deltas.

Pipeline (no robot motion):
1. Snapshot wrist RGB-D via RosWristCamera.
2. Detect bottles with hotel_item_detector.
3. Take bbox center, sample local depth, deproject to camera optical 3D.
4. Compute left/right (+ optional up/down) offset that centers the bottle on
   the optical axis, and the forward depth / remaining approach distance.

Optical frame: X right, Y down, Z forward.
Images/json go to agent-zyz/image with timestamped names.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
import sys
from typing import Any

AGENT_ROOT = Path(__file__).resolve().parents[4]
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

from grasp.vision.common import (  # noqa: E402
    CameraIntrinsics,
    RosWristCamera,
    WristCameraConfig,
)
from grasp.vision.hotel import detect_hotel_items  # noqa: E402

TARGET_NAME = "水瓶"
DEFAULT_OUTPUT_DIR = AGENT_ROOT / "image"
DEPTH_PATCH_RADIUS_RATIO = 0.12
POINT_CLOUD_STRIDE = 4


def wrist_config(hand: str) -> WristCameraConfig:
    return WristCameraConfig(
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


def unique_stem(output_dir: Path, hand: str, stamp: str) -> str:
    """Return a non-colliding stem: left_wrist_YYYYMMDD_HHMMSS[_N]."""
    base = f"{hand}_wrist_{stamp}"
    if not (output_dir / f"{base}_rgb.jpg").exists():
        return base
    index = 2
    while (output_dir / f"{base}_{index}_rgb.jpg").exists():
        index += 1
    return f"{base}_{index}"


def median_depth_at(
    depth_m: Any,
    u: int,
    v: int,
    bbox: tuple[int, int, int, int],
) -> float | None:
    import numpy as np

    x1, y1, x2, y2 = bbox
    side = max(1.0, min(x2 - x1, y2 - y1))
    radius = max(3, int(round(side * DEPTH_PATCH_RADIUS_RATIO)))
    height, width = depth_m.shape
    left = max(0, u - radius)
    right = min(width, u + radius + 1)
    top = max(0, v - radius)
    bottom = min(height, v + radius + 1)
    patch = np.asarray(depth_m[top:bottom, left:right], dtype=np.float32)
    yy, xx = np.ogrid[top:bottom, left:right]
    mask = (
        ((xx - u) ** 2 + (yy - v) ** 2 <= radius**2)
        & np.isfinite(patch)
        & (patch > 0.05)
        & (patch < 2.5)
    )
    values = patch[mask]
    if values.size < 5:
        return None
    return float(np.median(values))


def local_point_cloud(
    depth_m: Any,
    intrinsics: CameraIntrinsics,
    bbox: tuple[int, int, int, int],
    *,
    stride: int = POINT_CLOUD_STRIDE,
) -> list[list[float]]:
    """Sparse camera-frame points inside the bbox (for diagnostics)."""
    import numpy as np

    x1, y1, x2, y2 = bbox
    height, width = depth_m.shape
    left = max(0, int(x1))
    right = min(width, int(x2) + 1)
    top = max(0, int(y1))
    bottom = min(height, int(y2) + 1)
    points: list[list[float]] = []
    for v in range(top, bottom, max(1, stride)):
        for u in range(left, right, max(1, stride)):
            z = float(depth_m[v, u])
            if not np.isfinite(z) or z <= 0.05 or z >= 2.5:
                continue
            x, y, z = intrinsics.deproject(u, v, z)
            points.append([x, y, z])
    return points


def estimate_alignment(
    detection: dict[str, object],
    depth_m: Any,
    intrinsics: CameraIntrinsics,
    *,
    desired_depth_m: float | None,
) -> dict[str, Any]:
    """Deproject bottle center and compute camera-frame centering deltas."""
    import numpy as np

    x1, y1, x2, y2 = (int(value) for value in detection["bbox"])
    u = int(round((x1 + x2) / 2.0))
    v = int(round((y1 + y2) / 2.0))
    bbox = (x1, y1, x2, y2)

    depth_center = median_depth_at(depth_m, u, v, bbox)
    if depth_center is None and detection.get("average_depth") is not None:
        depth_center = float(detection["average_depth"])
    if depth_center is None:
        raise RuntimeError("no valid depth at bottle center")

    cam_x, cam_y, cam_z = intrinsics.deproject(u, v, depth_center)
    cloud = local_point_cloud(depth_m, intrinsics, bbox)
    if cloud:
        arr = np.asarray(cloud, dtype=np.float64)
        cloud_median = [float(value) for value in np.median(arr, axis=0)]
    else:
        cloud_median = [cam_x, cam_y, cam_z]

    # Camera must translate by (X, Y) in optical frame to put the bottle on
    # the optical axis. Remaining approach along +Z is depth (or Z - desired).
    align_lr_m = float(cam_x)
    align_ud_m = float(cam_y)
    depth_forward_m = float(cam_z)
    approach_m = (
        None
        if desired_depth_m is None
        else float(cam_z - float(desired_depth_m))
    )

    return {
        "center_px": [u, v],
        "camera_principal_px": [float(intrinsics.cx), float(intrinsics.cy)],
        "pixel_offset_uv": [float(u - intrinsics.cx), float(v - intrinsics.cy)],
        "depth_at_center_m": depth_center,
        "camera_point_m": [cam_x, cam_y, cam_z],
        "point_cloud_count": len(cloud),
        "point_cloud_median_m": cloud_median,
        # Positive align_lr_m => bottle is to the RIGHT of optical axis;
        # move camera +X (right) by this amount to center it.
        "align_left_right_m": align_lr_m,
        "align_left_right_cm": align_lr_m * 100.0,
        "align_left_right_hint": (
            f"move camera RIGHT {abs(align_lr_m)*100:.1f} cm"
            if align_lr_m > 0
            else f"move camera LEFT {abs(align_lr_m)*100:.1f} cm"
            if align_lr_m < 0
            else "already left-right centered"
        ),
        "align_up_down_m": align_ud_m,
        "align_up_down_cm": align_ud_m * 100.0,
        "depth_forward_m": depth_forward_m,
        "depth_forward_cm": depth_forward_m * 100.0,
        "desired_depth_m": desired_depth_m,
        # Positive approach_m => still need to move FORWARD toward the bottle.
        "approach_forward_m": approach_m,
        "approach_forward_cm": None if approach_m is None else approach_m * 100.0,
        "intrinsics": {
            "fx": intrinsics.fx,
            "fy": intrinsics.fy,
            "cx": intrinsics.cx,
            "cy": intrinsics.cy,
            "width": intrinsics.width,
            "height": intrinsics.height,
            "frame_id": intrinsics.frame_id,
        },
    }


def save_annotated(
    rgb: Any,
    bottles: list[dict[str, object]],
    alignments: list[dict[str, Any] | None],
    intrinsics: CameraIntrinsics,
    output: Path,
) -> None:
    import cv2
    import numpy as np

    output.parent.mkdir(parents=True, exist_ok=True)
    frame = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    cx, cy = int(round(intrinsics.cx)), int(round(intrinsics.cy))
    cv2.drawMarker(frame, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 28, 2)
    cv2.putText(
        frame,
        "cam center",
        (cx + 10, cy - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    for index, (detection, align) in enumerate(zip(bottles, alignments), 1):
        x1, y1, x2, y2 = (int(value) for value in detection["bbox"])
        conf = float(detection["confidence"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 180, 255), 3)
        if align is None:
            cv2.putText(
                frame,
                f"bottle#{index} conf={conf:.3f} no-depth",
                (max(0, x1), max(28, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
            continue

        u, v = (int(value) for value in align["center_px"])
        cv2.drawMarker(frame, (u, v), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 24, 2)
        cv2.arrowedLine(frame, (cx, cy), (u, v), (255, 200, 0), 2, tipLength=0.03)
        lr_cm = float(align["align_left_right_cm"])
        depth_cm = float(align["depth_forward_cm"])
        approach = align.get("approach_forward_cm")
        lines = [
            f"bottle#{index} conf={conf:.3f}",
            f"LR={lr_cm:+.1f}cm depth={depth_cm:.1f}cm",
        ]
        if approach is not None:
            lines.append(f"approach={float(approach):+.1f}cm")
        for line_index, text in enumerate(lines):
            cv2.putText(
                frame,
                text,
                (max(0, x1), max(28, y1 - 8 - 22 * (len(lines) - 1 - line_index))),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 180, 255),
                2,
                cv2.LINE_AA,
            )

    if not bottles:
        cv2.putText(
            frame,
            "no bottle detected",
            (24, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    if not cv2.imwrite(str(output), frame):
        raise RuntimeError(f"failed to save {output}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hand", choices=("left", "right"), default="left")
    parser.add_argument("--confidence", type=float, default=0.15)
    parser.add_argument(
        "--desired-depth-m",
        type=float,
        default=None,
        help="If set, also report approach_forward = current_depth - desired_depth",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for images/json; default agent-zyz/image",
    )
    args = parser.parse_args()

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = unique_stem(output_dir, args.hand, stamp)
    raw_path = output_dir / f"{stem}_rgb.jpg"
    image_path = output_dir / f"{stem}_yolo_align.jpg"
    result_path = output_dir / f"{stem}_yolo_align.json"

    print(f"hand={args.hand}", flush=True)
    camera = RosWristCamera(wrist_config(args.hand))
    rgb, depth, intrinsics = camera.snapshot()
    print(
        f"captured {intrinsics.width}x{intrinsics.height} "
        f"frame_id={intrinsics.frame_id} "
        f"cxcy=({intrinsics.cx:.1f},{intrinsics.cy:.1f})",
        flush=True,
    )

    import cv2
    import numpy as np

    if not cv2.imwrite(str(raw_path), cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"failed to save {raw_path}")

    bottles = detect_hotel_items(
        rgb,
        depth,
        nearest_only=False,
        confidence_threshold=args.confidence,
    ).get(TARGET_NAME, [])

    alignments: list[dict[str, Any] | None] = []
    bottle_records: list[dict[str, Any]] = []
    for detection in bottles:
        try:
            align = estimate_alignment(
                detection,
                depth,
                intrinsics,
                desired_depth_m=args.desired_depth_m,
            )
        except RuntimeError as exc:
            print(f"alignment failed: {exc}", flush=True)
            align = None
        alignments.append(align)
        bottle_records.append(
            {
                "bbox": list(detection["bbox"]),
                "confidence": float(detection["confidence"]),
                "center": list(detection["center"]),
                "average_depth": detection.get("average_depth"),
                "alignment": align,
            }
        )

    save_annotated(rgb, bottles, alignments, intrinsics, image_path)

    summary = {
        "hand": args.hand,
        "stamp": stamp,
        "stem": stem,
        "frame_id": intrinsics.frame_id,
        "image_size": [intrinsics.width, intrinsics.height],
        "confidence_threshold": args.confidence,
        "desired_depth_m": args.desired_depth_m,
        "count": len(bottles),
        "bottles": bottle_records,
        "raw_image": str(raw_path),
        "annotated_image": str(image_path),
        "result_json": str(result_path),
        "notes": {
            "optical_frame": "X right, Y down, Z forward",
            "align_left_right_m": (
                "camera-frame X of bottle center; move camera by this X to "
                "place bottle on optical axis (center the bbox horizontally)"
            ),
            "depth_forward_m": "camera-frame Z / current standoff to bottle center",
            "approach_forward_m": (
                "depth_forward_m - desired_depth_m; positive means still need "
                "to move forward"
            ),
        },
    }
    result_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"raw_image: {raw_path}", flush=True)
    print(f"annotated_image: {image_path}", flush=True)
    return 0 if bottles and any(alignments) else 2


if __name__ == "__main__":
    raise SystemExit(main())
