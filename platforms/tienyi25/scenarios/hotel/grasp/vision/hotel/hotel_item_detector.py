"""YOLO RGB-D detection for hotel-room items.

The model recognizes slippers, towels, and water bottles.  In addition to the
object bounding box, every detection contains five depth-aware grasp candidates
on the vertical centerline of the box.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "CLASS_NAMES",
    "MODEL_PATH",
    "detect_hotel_objects",
    "model_path",
]

INFERENCE_IMAGE_SIZE = 640
CONFIDENCE_THRESHOLD = 0.25
DEPTH_RADIUS_RATIO = 0.30
# Check from top to bottom while staying away from a bottle's cap and base.
# Lower points are later fallbacks because they have less clearance from the
# supporting surface and nearby clutter. All points remain on the centerline.
GRASP_Y_RATIOS = (0.10, 0.20, 0.30, 0.40, 0.50)
POINT_DEPTH_RADIUS_RATIO = 0.08
POINT_DEPTH_RADIUS_MIN_PX = 3
POINT_DEPTH_RADIUS_MAX_PX = 12
MIN_POINT_DEPTH_SUPPORT_RATIO = 0.45
MAX_POINT_DEPTH_SPREAD_M = 0.025
MAX_POINT_TO_OBJECT_DEPTH_DELTA_M = 0.08

# The training dataset stores these labels as the numeric strings 1/2/3.  The
# detector class IDs remain zero-based, so translate them to task-facing names.
CLASS_NAMES = {
    0: "拖鞋",
    1: "毛巾",
    2: "水瓶",
}
MODEL_PATH = Path(__file__).parent / "models" / "hotel_items_yolo_best.pt"
_MODEL_CACHE: Any | None = None


def model_path() -> Path:
    """Return the trained hotel-item YOLO weight path."""
    return MODEL_PATH


def detect_hotel_objects(
    rgb_image: Any,
    depth_image: Any,
    *,
    nearest_only: bool = True,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> dict[str, list[dict[str, object]]]:
    """Detect slippers, towels, and water bottles in aligned RGB-D images.

    Legacy fields are preserved:
      center, average_depth, bbox, confidence, name, class_id

    Each detection additionally contains:
      grasp_candidates

    This variant keeps only the five points on the bbox vertical centerline,
    including the center point itself. Horizontal side candidates are omitted.
    """
    _validate_inputs(rgb_image, depth_image)
    confidence_threshold = float(confidence_threshold)
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold 必须在 [0, 1] 范围内")

    height, width = rgb_image.shape[:2]
    results: dict[str, list[dict[str, object]]] = {
        name: [] for name in CLASS_NAMES.values()
    }
    for detection in _run_yolo(rgb_image, confidence_threshold):
        class_id = int(detection["class_id"])
        if class_id not in CLASS_NAMES:
            continue
        x1, y1, x2, y2 = detection["bbox"]
        x1 = max(0.0, min(float(x1), width - 1))
        x2 = max(0.0, min(float(x2), width - 1))
        y1 = max(0.0, min(float(y1), height - 1))
        y2 = max(0.0, min(float(y2), height - 1))
        if x2 <= x1 or y2 <= y1:
            continue

        bbox = (x1, y1, x2, y2)
        depth_m = _calculate_average_depth(depth_image, bbox)
        name = CLASS_NAMES[class_id]
        candidate: dict[str, object] = {
            "center": (round((x1 + x2) / 2), round((y1 + y2) / 2)),
            "average_depth": depth_m,
            "bbox": tuple(round(value) for value in bbox),
            "confidence": float(detection["confidence"]),
            "name": name,
            "class_id": class_id,
            "grasp_candidates": _generate_grasp_candidates(
                depth_image, bbox, object_depth_m=depth_m
            ),
        }
        results[name].append(candidate)

    def candidate_key(item: dict[str, object]) -> tuple[float, float]:
        depth = item["average_depth"]
        return (
            float(depth) if depth is not None else float("inf"),
            -float(item["confidence"]),
        )

    for name, candidates in results.items():
        candidates.sort(key=candidate_key)
        if nearest_only and candidates:
            results[name] = [candidates[0]]
    return results


def _generate_grasp_candidates(
    depth_image: Any,
    bbox: tuple[float, float, float, float],
    *,
    object_depth_m: float | None,
) -> list[dict[str, object]]:
    """Return stable surface points on the bbox vertical centerline.

    A point is omitted unless its local depth patch has sufficient valid
    support, low spread, and agrees with the object's bbox depth. This keeps
    background holes and depth discontinuities out of the grasp list.
    """
    x1, y1, x2, y2 = bbox
    bbox_height = y2 - y1
    center_x = (x1 + x2) / 2.0

    candidates: list[dict[str, object]] = []
    for y_ratio in GRASP_Y_RATIOS:
        u = int(round(center_x))
        v = int(round(y1 + float(y_ratio) * bbox_height))
        depth_sample = _calculate_point_depth(depth_image, (u, v), bbox)
        if depth_sample is None:
            continue
        depth_m, support_ratio, depth_spread_m = depth_sample
        if (
            object_depth_m is not None
            and abs(depth_m - object_depth_m) > MAX_POINT_TO_OBJECT_DEPTH_DELTA_M
        ):
            continue
        candidates.append(
            {
                "rank": len(candidates) + 1,
                "axis": "vertical" if float(y_ratio) != 0.50 else "center",
                "center": (u, v),
                "average_depth": depth_m,
                "depth_support_ratio": support_ratio,
                "depth_spread_m": depth_spread_m,
                "relative_x": 0.50,
                "relative_y": float(y_ratio),
                "graspable": True,
            }
        )
    return candidates


def _calculate_point_depth(
    depth_image: Any,
    point: tuple[int, int],
    bbox: tuple[float, float, float, float],
) -> tuple[float, float, float] | None:
    """Return median, valid-support ratio and robust spread for a point."""
    u, v = point
    x1, y1, x2, y2 = bbox

    bbox_min_side = max(1.0, min(x2 - x1, y2 - y1))
    radius = int(round(bbox_min_side * POINT_DEPTH_RADIUS_RATIO))
    radius = max(POINT_DEPTH_RADIUS_MIN_PX, radius)
    radius = min(POINT_DEPTH_RADIUS_MAX_PX, radius)

    image_height, image_width = depth_image.shape
    left = max(0, u - radius)
    right = min(image_width, u + radius + 1)
    top = max(0, v - radius)
    bottom = min(image_height, v + radius + 1)
    if left >= right or top >= bottom:
        return None

    depths = np.asarray(depth_image[top:bottom, left:right], dtype=np.float32)
    yy, xx = np.ogrid[top:bottom, left:right]
    mask = (
        ((xx - u) ** 2 + (yy - v) ** 2 <= radius**2)
        & np.isfinite(depths)
        & (depths > 0)
    )
    disk = (xx - u) ** 2 + (yy - v) ** 2 <= radius**2
    values = depths[mask]
    disk_size = int(np.count_nonzero(disk))
    support_ratio = float(values.size / disk_size) if disk_size else 0.0
    if values.size < 5 or support_ratio < MIN_POINT_DEPTH_SUPPORT_RATIO:
        return None
    median = float(np.median(values))
    spread = float(np.median(np.abs(values - median)))
    if spread > MAX_POINT_DEPTH_SPREAD_M:
        return None
    return median, support_ratio, spread


def _run_yolo(
    rgb_image: Any,
    confidence_threshold: float,
) -> list[dict[str, object]]:
    model = _load_yolo_model()

    # Ultralytics treats NumPy input as BGR, while callers provide RGB.
    bgr_image = np.ascontiguousarray(np.asarray(rgb_image)[..., ::-1])
    result = model.predict(
        bgr_image,
        imgsz=INFERENCE_IMAGE_SIZE,
        conf=confidence_threshold,
        verbose=False,
    )[0]
    if result.boxes is None:
        return []

    detections = []
    for bbox, class_id, confidence in zip(
        result.boxes.xyxy.cpu().tolist(),
        result.boxes.cls.cpu().tolist(),
        result.boxes.conf.cpu().tolist(),
    ):
        if float(confidence) <= confidence_threshold:
            continue
        detections.append(
            {
                "class_id": int(class_id),
                "bbox": tuple(float(value) for value in bbox),
                "confidence": float(confidence),
            }
        )
    return detections


def _load_yolo_model() -> Any:
    global _MODEL_CACHE
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"酒店物品 YOLO 权重不存在：{MODEL_PATH}")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("缺少 ultralytics，请在包含 YOLO 的 Python 环境中运行") from exc
    _MODEL_CACHE = YOLO(str(MODEL_PATH))
    model_class_ids = set(getattr(_MODEL_CACHE, "names", {}))
    if model_class_ids != set(CLASS_NAMES):
        raise RuntimeError(
            "酒店物品 YOLO 权重类别数量/索引不匹配："
            f"expected={sorted(CLASS_NAMES)}, actual={sorted(model_class_ids)}"
        )
    return _MODEL_CACHE


def _calculate_average_depth(
    depth_image: Any,
    bbox: tuple[float, float, float, float],
) -> float | None:
    x1, y1, x2, y2 = bbox
    left, top = max(0, int(x1)), max(0, int(y1))
    right = min(depth_image.shape[1], int(np.ceil(x2)))
    bottom = min(depth_image.shape[0], int(np.ceil(y2)))
    if left >= right or top >= bottom:
        return None
    center_x, center_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    radius = min(x2 - x1, y2 - y1) * DEPTH_RADIUS_RATIO
    if radius <= 0:
        return None
    depths = np.asarray(depth_image[top:bottom, left:right], dtype=np.float32)
    yy, xx = np.ogrid[top:bottom, left:right]
    mask = (
        (xx - center_x) ** 2 + (yy - center_y) ** 2 <= radius**2
    ) & np.isfinite(depths) & (depths > 0)
    values = depths[mask]
    return float(np.median(values)) if values.size else None


def _validate_inputs(rgb_image: Any, depth_image: Any) -> None:
    if not hasattr(rgb_image, "shape") or tuple(rgb_image.shape[-1:]) != (3,):
        raise ValueError("rgb_image 必须是 HxWx3 RGB 图像")
    if len(rgb_image.shape) != 3:
        raise ValueError("rgb_image 必须是 HxWx3 RGB 图像")
    if not hasattr(depth_image, "shape") or len(depth_image.shape) != 2:
        raise ValueError("depth_image 必须是 HxW 深度图")
    if tuple(depth_image.shape) != tuple(rgb_image.shape[:2]):
        raise ValueError("depth_image 必须与 rgb_image 对齐且分辨率相同")
