"""RGB-D single luggage-handle-rail detection for the hotel scene."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from grasp.vision.common import CameraIntrinsics, ProductNotDetectedError


@dataclass(frozen=True)
class LuggageHandleObservation:
    """The middle grasp point on one luggage handle rail."""

    center_px: tuple[int, int]
    depth_m: float
    camera_point_m: tuple[float, float, float]
    rail_xyxy: tuple[int, int, int, int]
    score: float
    camera_frame: str

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        for key in ("center_px", "camera_point_m", "rail_xyxy"):
            value[key] = list(value[key])
        return value


@dataclass(frozen=True)
class _Rail:
    bbox: tuple[int, int, int, int]
    center_x: float
    top_y: int
    bottom_y: int
    height: int
    width: int
    depth_m: float
    verticality: float


def _true_run_at(values: np.ndarray, index: int) -> tuple[int, int] | None:
    """Return the half-open true run containing (or immediately around) index."""
    width = int(values.size)
    nearby = [offset for offset in range(-8, 9) if 0 <= index + offset < width]
    hits = [index + offset for offset in nearby if bool(values[index + offset])]
    if not hits:
        return None
    cursor = min(hits, key=lambda value: abs(value - index))
    left = cursor
    while left > 0 and values[left - 1]:
        left -= 1
    right = cursor + 1
    while right < width and values[right]:
        right += 1
    return left, right


def _median_valid_depth(
    depth: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    min_depth_m: float,
    max_depth_m: float,
) -> float | None:
    # Black plastic often has no direct D405 return. Search progressively wider
    # neighborhoods and stop at the first one with enough samples, so nearby
    # edge returns are used without drifting onto distant background geometry.
    for margin in (0, 12, 24, 36, 48, 60):
        sample = depth[
            max(0, y1 - margin):min(depth.shape[0], y2 + margin),
            max(0, x1 - margin):min(depth.shape[1], x2 + margin),
        ]
        values = sample[
            np.isfinite(sample)
            & (sample >= min_depth_m)
            & (sample <= max_depth_m)
        ]
        if values.size >= 5:
            return float(np.median(values))
    return None


def detect_luggage_handle(
    rgb_image: Any,
    depth_image_m: Any,
    intrinsics: CameraIntrinsics,
    *,
    dark_value_max: int = 90,
    max_dark_channel_spread: int = 30,
    min_depth_m: float = 0.20,
    max_depth_m: float = 3.0,
    min_rail_height_px: int = 100,
    max_rail_width_px: int = 180,
    selection: str = "nearest",
    roi_top_ratio: float = 0.0,
    roi_bottom_ratio: float = 0.95,
    max_rail_bottom_ratio: float = 0.92,
) -> LuggageHandleObservation:
    """Detect a black/neutral luggage rail and return its midpoint.

    Each rail is an independent candidate; a second rail or connected crossbar
    is not required. ``selection`` chooses among all valid single rails.
    """
    import cv2

    rgb = np.asarray(rgb_image)
    depth = np.asarray(depth_image_m, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb_image must be HxWx3 RGB")
    if depth.shape != rgb.shape[:2]:
        raise ValueError("depth_image_m must be pixel-aligned with rgb_image")
    if (rgb.shape[1], rgb.shape[0]) != (intrinsics.width, intrinsics.height):
        raise ValueError("image size does not match CameraInfo")
    if not 0.0 <= roi_top_ratio < roi_bottom_ratio <= 1.0:
        raise ValueError("ROI ratios must satisfy 0 <= top < bottom <= 1")
    if not roi_top_ratio < max_rail_bottom_ratio <= roi_bottom_ratio:
        raise ValueError("max rail bottom must lie inside the ROI")
    if selection not in {"nearest", "left", "right"}:
        raise ValueError("selection must be nearest, left or right")

    height, width = depth.shape
    roi_top = int(round(height * roi_top_ratio))
    roi_bottom = int(round(height * roi_bottom_ratio))
    # A rail is dark and close to neutral black/gray. Merely checking brightness
    # admits brown wooden uprights in shadow, which caused the 20260807_162104
    # false positive. Channel spread is stable at low brightness and preserves
    # black rails despite small illumination/JPEG differences. Do not gate this
    # mask on depth: the D405 commonly has no return from black handle plastic.
    channels = rgb.astype(np.int16)
    channel_spread = np.max(channels, axis=2) - np.min(channels, axis=2)
    dark = (
        (np.max(channels, axis=2) <= int(dark_value_max))
        & (channel_spread <= int(max_dark_channel_spread))
    )
    mask = dark.astype(np.uint8) * 255
    mask[:roi_top, :] = 0
    mask[roi_bottom:, :] = 0
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 13)),
    )
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (5, 21)),
    )

    # Extract vertical center lines from the column response. Unlike connected
    # contours, this keeps each rail independent even when both rails touch the
    # suitcase handle's top crossbar.
    binary = mask > 0
    column_score = binary.sum(axis=0).astype(np.float32)
    column_score = np.convolve(column_score, np.ones(7, dtype=np.float32) / 7.0, mode="same")
    peak_order = np.argsort(column_score)[::-1]
    peak_columns: list[int] = []
    for column in peak_order:
        column = int(column)
        if column_score[column] < min_rail_height_px * 0.35:
            break
        if any(abs(column - existing) < 24 for existing in peak_columns):
            continue
        peak_columns.append(column)
        if len(peak_columns) >= 12:
            break

    rails: list[_Rail] = []
    for center_x in peak_columns:
        x1, x2 = max(0, center_x - 8), min(width, center_x + 9)
        row_support = binary[:, x1:x2].any(axis=1).astype(np.uint8)
        # Bridge small highlights and occlusion gaps along a reflective rail.
        row_support = (np.convolve(row_support, np.ones(13, dtype=np.uint8), mode="same") > 0)
        indices = np.flatnonzero(row_support)
        if indices.size == 0:
            continue
        split_points = np.where(np.diff(indices) > 1)[0] + 1
        runs = np.split(indices, split_points)
        run = max(runs, key=len)
        y, bottom_y = int(run[0]), int(run[-1])
        rail_height = bottom_y - y + 1
        # Measure the real rail width below the handle junction. The previous
        # fixed 17 px probe made a broad horizontal handle look like many tall,
        # thin vertical rails.
        sample_y = min(bottom_y, y + int(round(rail_height * 0.65)))
        horizontal_run = _true_run_at(binary[sample_y], center_x)
        if horizontal_run is None:
            continue
        x1, x2 = horizontal_run
        rail_width = x2 - x1
        verticality = rail_height / max(1.0, rail_width)
        if (
            rail_height < min_rail_height_px
            or rail_width > max_rail_width_px
            or verticality < 2.5
        ):
            continue
        # A telescopic rail rises above the suitcase. Short vertical edges on
        # the suitcase face and robot wrists terminate much lower in the image.
        if (
            bottom_y > int(round(height * max_rail_bottom_ratio))
            and rail_height < height * 0.50
        ):
            continue
        depth_m = _median_valid_depth(
            depth,
            x1,
            y,
            x2,
            bottom_y + 1,
            min_depth_m,
            max_depth_m,
        )
        if depth_m is None:
            continue
        candidate = _Rail(
                bbox=(x1, y, x2, bottom_y + 1),
                center_x=(x1 + x2 - 1) / 2.0,
                top_y=y,
                bottom_y=bottom_y,
                height=rail_height,
                width=rail_width,
                depth_m=depth_m,
                verticality=verticality,
            )
        # Several response peaks can land on the same broad rail. Keep one.
        if any(
            max(existing.bbox[0], candidate.bbox[0])
            < min(existing.bbox[2], candidate.bbox[2])
            for existing in rails
        ):
            continue
        rails.append(candidate)

    if not rails:
        raise ProductNotDetectedError("no valid luggage handle rail found")

    if selection == "left":
        rail = min(rails, key=lambda item: item.center_x)
    elif selection == "right":
        rail = max(rails, key=lambda item: item.center_x)
    else:
        # Round depth to 1 cm so sensor noise cannot switch rails; then prefer
        # the longer, more vertical and more central candidate.
        rail = min(
            rails,
            key=lambda item: (
                round(item.depth_m, 2),
                -item.height,
                -item.verticality,
                abs(item.center_x - width / 2.0),
            ),
        )
    center_u = int(round(rail.center_x))
    center_v = int(round((rail.top_y + rail.bottom_y) / 2.0))
    center_score = max(0.0, 1.0 - abs(rail.center_x - width / 2.0) / (width / 2.0))
    score = float(
        0.45 * min(1.0, rail.height / max(1.0, height * 0.45))
        + 0.40 * min(1.0, rail.verticality / 8.0)
        + 0.15 * center_score
    )
    point_m = intrinsics.deproject(center_u, center_v, rail.depth_m)
    return LuggageHandleObservation(
        center_px=(center_u, center_v),
        depth_m=rail.depth_m,
        camera_point_m=point_m,
        rail_xyxy=rail.bbox,
        score=score,
        camera_frame=intrinsics.frame_id,
    )


class LuggageVision:
    """Choose a stable point on one luggage handle rail across RGB-D frames."""

    def __init__(
        self,
        camera: Any,
        *,
        detection_frame_count: int = 10,
        selection: str = "nearest",
        max_center_difference_px: float = 30.0,
        max_depth_difference_m: float = 0.05,
    ) -> None:
        if detection_frame_count <= 0:
            raise ValueError("detection_frame_count must be positive")
        self.camera = camera
        self.detection_frame_count = int(detection_frame_count)
        self.selection = selection
        self.max_center_difference_px = float(max_center_difference_px)
        self.max_depth_difference_m = float(max_depth_difference_m)

    def detect(self, *, annotated_output: Path | str | None = None) -> LuggageHandleObservation:
        frames = self.camera.snapshots(self.detection_frame_count)
        detections: list[tuple[LuggageHandleObservation, Any]] = []
        for rgb, depth, intrinsics in frames:
            try:
                detections.append((
                    detect_luggage_handle(
                        rgb, depth, intrinsics, selection=self.selection
                    ),
                    rgb.copy(),
                ))
            except ProductNotDetectedError:
                continue
        # Two mutually consistent frames are sufficient. Group around every
        # detection and keep the largest center/depth-consistent neighborhood,
        # so two unrelated false positives cannot satisfy the lower threshold.
        required = 2
        consistent_detections: list[tuple[LuggageHandleObservation, Any]] = []
        for anchor in detections:
            anchor_center = np.asarray(anchor[0].center_px, dtype=float)
            group = [
                item
                for item in detections
                if np.linalg.norm(
                    np.asarray(item[0].center_px, dtype=float) - anchor_center
                ) <= self.max_center_difference_px
                and abs(item[0].depth_m - anchor[0].depth_m)
                <= self.max_depth_difference_m
            ]
            if len(group) > len(consistent_detections):
                consistent_detections = group
        if len(consistent_detections) < required:
            if annotated_output is not None:
                status = (
                    f"UNSTABLE {len(consistent_detections)}/{self.detection_frame_count} "
                    f"raw={len(detections)} required={required}"
                )
                if detections:
                    observation, rgb = max(
                        detections,
                        key=lambda item: item[0].score,
                    )
                    save_luggage_annotated(
                        rgb,
                        observation,
                        annotated_output,
                        status_text=status,
                    )
                else:
                    save_luggage_diagnostic(
                        frames[-1][0],
                        annotated_output,
                        status.replace("UNSTABLE", "NOT DETECTED"),
                    )
            raise ProductNotDetectedError(
                f"luggage handle consistent in only "
                f"{len(consistent_detections)}/{self.detection_frame_count} frames "
                f"(raw detections={len(detections)}); required={required}"
            )
        detections = consistent_detections
        centers = np.asarray([item[0].center_px for item in detections], dtype=float)
        depths = np.asarray([item[0].depth_m for item in detections], dtype=float)
        median_center = np.median(centers, axis=0)
        median_depth = float(np.median(depths))
        distances = np.linalg.norm(centers - median_center, axis=1)
        representative_index = int(np.argmin(distances + 50.0 * np.abs(depths - median_depth)))
        representative, rgb = detections[representative_index]
        intrinsics = frames[0][2]
        observation = LuggageHandleObservation(
            center_px=(int(round(median_center[0])), int(round(median_center[1]))),
            depth_m=median_depth,
            camera_point_m=intrinsics.deproject(median_center[0], median_center[1], median_depth),
            rail_xyxy=representative.rail_xyxy,
            score=float(np.median([item[0].score for item in detections])),
            camera_frame=representative.camera_frame,
        )
        if annotated_output is not None:
            save_luggage_annotated(rgb, observation, annotated_output)
        return observation


def save_luggage_annotated(
    rgb_image: Any,
    observation: LuggageHandleObservation,
    output: Path | str,
    *,
    status_text: str | None = None,
) -> Path:
    import cv2

    destination = Path(output).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame = cv2.cvtColor(np.asarray(rgb_image), cv2.COLOR_RGB2BGR)
    x1, y1, x2, y2 = observation.rail_xyxy
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    u, v = observation.center_px
    cv2.drawMarker(frame, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 28, 3)
    cv2.putText(
        frame,
        f"rail midpoint z={observation.depth_m:.3f}m score={observation.score:.2f}",
        (max(0, u - 220), max(28, v - 18)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
    if status_text:
        cv2.putText(
            frame,
            status_text,
            (20, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 165, 255),
            2,
            cv2.LINE_AA,
        )
    if not cv2.imwrite(str(destination), frame):
        raise RuntimeError(f"failed to save {destination}")
    return destination


def save_luggage_diagnostic(
    rgb_image: Any,
    output: Path | str,
    status_text: str,
) -> Path:
    """Save an unannotated camera frame with a detection-failure label."""
    import cv2

    destination = Path(output).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame = cv2.cvtColor(np.asarray(rgb_image), cv2.COLOR_RGB2BGR)
    cv2.putText(
        frame,
        status_text,
        (20, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
    if not cv2.imwrite(str(destination), frame):
        raise RuntimeError(f"failed to save {destination}")
    return destination
