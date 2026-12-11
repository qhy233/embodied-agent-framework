"""YOLO detection for the hotel luggage scene."""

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
CLASS_NAMES = {0: "橙色包", 1: "杆"}
MODEL_PATH = Path(__file__).parent / "models" / "hotel_luggage_yolo_best.pt"
_MODEL_CACHE: Any | None = None


def model_path() -> Path:
    """Return the conventional hotel YOLO weight path."""
    return MODEL_PATH


def detect_hotel_objects(
    rgb_image: Any,
    depth_image: Any,
    *,
    nearest_only: bool = True,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> dict[str, list[dict[str, object]]]:
    """Detect orange bags and luggage rods in aligned RGB-D images.

    The result always contains both Chinese class names. Each detection contains
    ``center``, ``average_depth``, ``bbox``, ``confidence``, ``name`` and
    zero-based ``class_id``. Detections with no valid depth remain available;
    this matters for dark luggage rods whose depth can be sparse.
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

        depth_m = _calculate_average_depth(depth_image, (x1, y1, x2, y2))
        name = CLASS_NAMES[class_id]
        candidate: dict[str, object] = {
            "center": (round((x1 + x2) / 2), round((y1 + y2) / 2)),
            "average_depth": depth_m,
            "bbox": tuple(round(value) for value in (x1, y1, x2, y2)),
            "confidence": float(detection["confidence"]),
            "name": name,
            "class_id": class_id,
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


def _run_yolo(
    rgb_image: Any,
    confidence_threshold: float,
) -> list[dict[str, object]]:
    model = _load_yolo_model()
    if model is None:
        return []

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


def _load_yolo_model() -> Any | None:
    global _MODEL_CACHE
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE
    if not MODEL_PATH.is_file():
        return None
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("缺少 ultralytics，请在包含 YOLO 的 Python 环境中运行") from exc
    _MODEL_CACHE = YOLO(str(MODEL_PATH))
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
