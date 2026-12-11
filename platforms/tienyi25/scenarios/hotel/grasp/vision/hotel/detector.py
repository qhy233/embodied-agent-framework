"""Bottle-cap localization for the hotel scene."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from grasp.vision.common import CameraIntrinsics, ProductNotDetectedError

from .models import BottleObservation


def detect_bottle_caps(
    rgb_image: Any,
    depth_image_m: Any,
    intrinsics: CameraIntrinsics,
    *,
    min_radius_px: float = 5.0,
    max_radius_px: float = 55.0,
    min_circularity: float = 0.55,
    min_depth_m: float = 0.25,
    max_depth_m: float = 3.0,
    roi_bottom_ratio: float = 0.65,
) -> list[BottleObservation]:
    """Return white, approximately circular bottle-cap candidates, nearest first."""
    import cv2

    rgb = np.asarray(rgb_image)
    depth = np.asarray(depth_image_m, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb_image must be HxWx3 RGB")
    if depth.shape != rgb.shape[:2]:
        raise ValueError("depth_image_m must be pixel-aligned with rgb_image")
    if (rgb.shape[1], rgb.shape[0]) != (intrinsics.width, intrinsics.height):
        raise ValueError("image size does not match CameraInfo")

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    observations: list[BottleObservation] = []

    # Primary path: a cap is a circle whose center is measurably closer than
    # its surrounding annulus. This rejects flat wall marks and towel folds.
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (7, 7), 1.5)
    roi_height = int(round(rgb.shape[0] * min(roi_bottom_ratio, 0.40)))
    circles = cv2.HoughCircles(
        gray[:roi_height],
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=20,
        param1=80,
        param2=18,
        minRadius=max(8, int(round(min_radius_px))),
        maxRadius=min(24, int(round(max_radius_px))),
    )
    yy, xx = np.ogrid[: depth.shape[0], : depth.shape[1]]
    if circles is not None:
        for u_float, v_float, radius in circles[0]:
            u, v = int(round(float(u_float))), int(round(float(v_float)))
            inner = (xx - u_float) ** 2 + (yy - v_float) ** 2 <= max(3.0, radius * 0.30) ** 2
            annulus = (
                ((xx - u_float) ** 2 + (yy - v_float) ** 2 >= (radius * 1.20) ** 2)
                & ((xx - u_float) ** 2 + (yy - v_float) ** 2 <= (radius * 1.80) ** 2)
            )
            center_depths = depth[inner]
            around_depths = depth[annulus]
            center_depths = center_depths[
                np.isfinite(center_depths)
                & (center_depths >= min_depth_m)
                & (center_depths <= max_depth_m)
            ]
            around_depths = around_depths[
                np.isfinite(around_depths)
                & (around_depths >= min_depth_m)
                & (around_depths <= max_depth_m)
            ]
            if center_depths.size < 5 or around_depths.size < 10:
                continue
            depth_m = float(np.median(center_depths))
            depth_contrast = float(np.median(around_depths) - depth_m)
            if depth_contrast < 0.025:
                continue
            disk = (xx - u_float) ** 2 + (yy - v_float) ** 2 <= (radius * 0.70) ** 2
            white_fraction = float(
                np.mean((hsv[..., 1][disk] <= 145) & (hsv[..., 2][disk] >= 125))
            )
            if white_fraction < 0.45:
                continue
            point_m = intrinsics.deproject(u, v, depth_m)
            score = float(min(1.0, depth_contrast / 0.10) * white_fraction)
            r_int = int(round(float(radius)))
            observations.append(
                BottleObservation(
                    center_px=(u, v),
                    depth_m=depth_m,
                    camera_point_m=point_m,
                    radius_px=float(radius),
                    circularity=1.0,
                    bbox_xyxy=(u - r_int, v - r_int, u + r_int, v + r_int),
                    score=score,
                    camera_frame=intrinsics.frame_id,
                )
            )
    if observations:
        observations.sort(key=lambda item: (item.depth_m, -item.score))
        return observations

    # White plastic caps may contain a small colored logo, so close holes first.
    mask = ((hsv[..., 1] <= 95) & (hsv[..., 2] >= 165)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, True))
        if area < 50.0 or perimeter <= 0.0:
            continue
        circularity = 4.0 * np.pi * area / (perimeter * perimeter)
        equivalent_radius = float(np.sqrt(area / np.pi))
        if not min_radius_px <= equivalent_radius <= max_radius_px:
            continue
        if circularity < min_circularity:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        aspect = width / max(height, 1)
        if not 0.55 <= aspect <= 1.8:
            continue

        moments = cv2.moments(contour)
        if moments["m00"] <= 0:
            continue
        u = int(round(moments["m10"] / moments["m00"]))
        v = int(round(moments["m01"] / moments["m00"]))
        # In the fixed hotel head-camera view, the lower image contains both
        # robot wrists. Their white circular joints otherwise look like caps.
        if v > int(round(rgb.shape[0] * roi_bottom_ratio)):
            continue
        sample_radius = max(3, int(round(equivalent_radius * 0.35)))
        yy, xx = np.ogrid[: depth.shape[0], : depth.shape[1]]
        sample = (xx - u) ** 2 + (yy - v) ** 2 <= sample_radius**2
        values = depth[sample]
        values = values[np.isfinite(values) & (values >= min_depth_m) & (values <= max_depth_m)]
        if values.size < 5:
            continue
        depth_m = float(np.median(values))
        point_m = intrinsics.deproject(u, v, depth_m)
        brightness = float(hsv[..., 2][sample].mean()) / 255.0
        score = float(min(1.0, circularity) * brightness)
        observations.append(
            BottleObservation(
                center_px=(u, v),
                depth_m=depth_m,
                camera_point_m=point_m,
                radius_px=equivalent_radius,
                circularity=float(circularity),
                bbox_xyxy=(x, y, x + width, y + height),
                score=score,
                camera_frame=intrinsics.frame_id,
            )
        )
    observations.sort(key=lambda item: (item.depth_m, -item.score))
    return observations


class HotelVision:
    """Detect the nearest bottle from one or more head-camera frames."""

    def __init__(self, camera: Any, *, detection_frame_count: int = 5) -> None:
        if detection_frame_count <= 0:
            raise ValueError("detection_frame_count must be positive")
        self.camera = camera
        self.detection_frame_count = int(detection_frame_count)

    def detect_from_frames(self, rgb: Any, depth: Any, intrinsics: CameraIntrinsics) -> BottleObservation:
        candidates = detect_bottle_caps(rgb, depth, intrinsics)
        if not candidates:
            raise ProductNotDetectedError("no bottle-cap candidate was detected")
        return candidates[0]

    def detect(self, *, annotated_output: Path | str | None = None) -> BottleObservation:
        frames = self.camera.snapshots(self.detection_frame_count)
        best: BottleObservation | None = None
        best_rgb = None
        for rgb, depth, intrinsics in frames:
            try:
                candidate = self.detect_from_frames(rgb, depth, intrinsics)
            except ProductNotDetectedError:
                continue
            if best is None or (candidate.depth_m, -candidate.score) < (best.depth_m, -best.score):
                best, best_rgb = candidate, rgb.copy()
        if best is None:
            raise ProductNotDetectedError(
                f"no bottle was detected in {self.detection_frame_count} frames"
            )
        if annotated_output is not None:
            save_annotated(best_rgb, best, annotated_output)
        return best


def save_annotated(rgb: Any, observation: BottleObservation, output: Path | str) -> Path:
    import cv2

    destination = Path(output).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    x1, y1, x2, y2 = observation.bbox_xyxy
    u, v = observation.center_px
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.drawMarker(frame, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
    cv2.putText(
        frame,
        f"bottle {observation.depth_m:.3f}m score={observation.score:.2f}",
        (max(0, x1 - 10), max(28, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    if not cv2.imwrite(str(destination), frame):
        raise RuntimeError(f"failed to save {destination}")
    return destination
