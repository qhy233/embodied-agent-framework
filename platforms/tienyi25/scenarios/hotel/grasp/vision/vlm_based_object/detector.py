"""Turn VLM bounding boxes plus aligned depth into grasp-pipeline detections."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np


PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "vlm_package"
QWEN_SERVER_ROOT = PACKAGE_ROOT / "qwen_server"
DEFAULT_MODEL = PACKAGE_ROOT / "models" / "Qwen3.5-4B-Instruct"
DEFAULT_BASE_URL = "http://127.0.0.1:8006/v1"
GRASP_Y_RATIOS = (0.10, 0.20, 0.30, 0.40, 0.50)

DEPTH_RADIUS_RATIO = 0.30
POINT_DEPTH_RADIUS_RATIO = 0.08
POINT_DEPTH_RADIUS_MIN_PX = 3
POINT_DEPTH_RADIUS_MAX_PX = 12
MIN_POINT_DEPTH_SUPPORT_RATIO = 0.45
MAX_POINT_DEPTH_SPREAD_M = 0.025
MAX_POINT_TO_OBJECT_DEPTH_DELTA_M = 0.08

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "GRASP_Y_RATIOS",
    "VlmObjectDetector",
    "detect_vlm_objects",
]


def _new_client(*, base_url: str, model: str | Path, timeout: float):
    return OpenAICompatVisionClient(
        base_url=base_url, model=str(model), timeout=timeout
    )


class OpenAICompatVisionClient:
    """Standard-library client for the local OpenAI-compatible VLM server."""

    def __init__(self, *, base_url: str, model: str, timeout: float) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = str(model)
        self.timeout = float(timeout)

    def detect(self, image: Any, targets: list[str], *, max_boxes_per_target: int = 5,
               extra_instructions: str = "") -> Any:
        import base64
        import json
        from types import SimpleNamespace
        from urllib.request import Request, urlopen
        import cv2

        rgb = np.asarray(image)
        ok, encoded = cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1]))
        if not ok:
            raise RuntimeError("failed to encode RGB image")
        data_url = "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")
        prompt = (
            "你是目标检测器。检测目标：" + json.dumps(targets, ensure_ascii=False)
            + f"。每类最多{int(max_boxes_per_target)}个框。"
            + ("额外要求：" + extra_instructions if extra_instructions else "")
            + "只返回JSON对象："
            + '{"mode":"detector","image_size":{"width":图宽,"height":图高},'
              '"boxes":[{"label":"目标名称","bbox_1000":[x1,y1,x2,y2],"conf":0.9}]}。'
            + "bbox_1000为0到1000归一化坐标；没有目标时boxes为空。"
        )
        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": prompt},
            ]}],
            "max_tokens": 768,
            "temperature": 0.1,
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode("utf-8")
        request = Request(self.base_url + "/chat/completions", data=payload,
                          headers={"Content-Type": "application/json",
                                   "Authorization": "Bearer EMPTY"}, method="POST")
        with urlopen(request, timeout=self.timeout) as response:
            response_json = json.loads(response.read().decode("utf-8"))
        raw = response_json["choices"][0]["message"]["content"]
        # Qwen grounding commonly returns either {"boxes": [...]} or a bare
        # [{"bbox_2d": [...], "label": ...}] array, often in a code fence.
        array_start, array_end = raw.find("["), raw.rfind("]")
        object_start, object_end = raw.find("{"), raw.rfind("}")
        try:
            if array_start >= 0 and array_end > array_start:
                parsed = json.loads(raw[array_start:array_end + 1])
            elif object_start >= 0 and object_end > object_start:
                parsed = json.loads(raw[object_start:object_end + 1])
            else:
                parsed = []
        except json.JSONDecodeError:
            parsed = []
        items = parsed if isinstance(parsed, list) else parsed.get("boxes", [])
        height, width = rgb.shape[:2]
        boxes = []
        for item in items:
            if not isinstance(item, dict):
                continue
            normalized = item.get("bbox_1000")
            qwen_bbox = item.get("bbox_2d")
            coords = normalized or qwen_bbox or item.get("bbox_xyxy")
            if not isinstance(coords, list) or len(coords) != 4:
                continue
            values = [float(value) for value in coords]
            # Qwen bbox_2d is also expressed in its native 0-1000 grounding
            # coordinate system. Pixel bbox_xyxy is left unchanged.
            if normalized is not None or qwen_bbox is not None:
                values = [values[0] / 1000 * width, values[1] / 1000 * height,
                          values[2] / 1000 * width, values[3] / 1000 * height]
            bbox = SimpleNamespace(as_list=lambda values=values: list(values))
            boxes.append(SimpleNamespace(
                label=str(item.get("label") or targets[0]),
                conf=float(item.get("conf", item.get("confidence", 1.0))),
                bbox_xyxy=bbox,
            ))
        return SimpleNamespace(boxes=boxes, raw_response=raw)


def _validate_inputs(rgb_image: Any, depth_image: Any) -> tuple[np.ndarray, np.ndarray]:
    rgb = np.asarray(rgb_image)
    depth = np.asarray(depth_image, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb_image 必须是 HxWx3 RGB 图像")
    if depth.ndim != 2 or depth.shape != rgb.shape[:2]:
        raise ValueError("depth_image 必须是与 RGB 像素对齐的 HxW 米制深度图")
    return rgb, depth


def _clip_bbox(
    bbox: Sequence[float], width: int, height: int
) -> tuple[float, float, float, float] | None:
    if len(bbox) != 4:
        return None
    x1, y1, x2, y2 = (float(value) for value in bbox)
    x1 = max(0.0, min(x1, width - 1.0))
    x2 = max(0.0, min(x2, width - 1.0))
    y1 = max(0.0, min(y1, height - 1.0))
    y2 = max(0.0, min(y2, height - 1.0))
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def _average_depth(depth: np.ndarray, bbox: tuple[float, float, float, float]) -> float | None:
    x1, y1, x2, y2 = bbox
    left, top = max(0, int(x1)), max(0, int(y1))
    right = min(depth.shape[1], int(np.ceil(x2)))
    bottom = min(depth.shape[0], int(np.ceil(y2)))
    center_x, center_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    radius = min(x2 - x1, y2 - y1) * DEPTH_RADIUS_RATIO
    if left >= right or top >= bottom or radius <= 0:
        return None
    patch = depth[top:bottom, left:right]
    yy, xx = np.ogrid[top:bottom, left:right]
    valid = (
        ((xx - center_x) ** 2 + (yy - center_y) ** 2 <= radius**2)
        & np.isfinite(patch)
        & (patch > 0)
    )
    values = patch[valid]
    return float(np.median(values)) if values.size else None


def _point_depth(
    depth: np.ndarray,
    point: tuple[int, int],
    bbox: tuple[float, float, float, float],
) -> tuple[float, float, float] | None:
    u, v = point
    x1, y1, x2, y2 = bbox
    radius = int(round(min(x2 - x1, y2 - y1) * POINT_DEPTH_RADIUS_RATIO))
    radius = max(POINT_DEPTH_RADIUS_MIN_PX, min(POINT_DEPTH_RADIUS_MAX_PX, radius))
    left, right = max(0, u - radius), min(depth.shape[1], u + radius + 1)
    top, bottom = max(0, v - radius), min(depth.shape[0], v + radius + 1)
    if left >= right or top >= bottom:
        return None
    patch = depth[top:bottom, left:right]
    yy, xx = np.ogrid[top:bottom, left:right]
    disk = (xx - u) ** 2 + (yy - v) ** 2 <= radius**2
    valid = disk & np.isfinite(patch) & (patch > 0)
    values = patch[valid]
    disk_size = int(np.count_nonzero(disk))
    support = float(values.size / disk_size) if disk_size else 0.0
    if values.size < 5 or support < MIN_POINT_DEPTH_SUPPORT_RATIO:
        return None
    median = float(np.median(values))
    spread = float(np.median(np.abs(values - median)))
    if spread > MAX_POINT_DEPTH_SPREAD_M:
        return None
    return median, support, spread


def _grasp_candidates(
    depth: np.ndarray,
    bbox: tuple[float, float, float, float],
    object_depth_m: float | None,
) -> list[dict[str, object]]:
    x1, y1, x2, y2 = bbox
    u = int(round((x1 + x2) / 2.0))
    candidates: list[dict[str, object]] = []
    for rank, ratio in enumerate(GRASP_Y_RATIOS, 1):
        v = int(round(y1 + ratio * (y2 - y1)))
        sample = _point_depth(depth, (u, v), bbox)
        graspable = sample is not None
        depth_m = support = spread = None
        reason = ""
        if sample is None:
            reason = "invalid_or_unstable_depth"
        else:
            depth_m, support, spread = sample
            if object_depth_m is not None and abs(depth_m - object_depth_m) > MAX_POINT_TO_OBJECT_DEPTH_DELTA_M:
                graspable = False
                reason = "depth_disagrees_with_object"
        candidates.append({
            "rank": rank,
            "axis": "center" if ratio == 0.50 else "vertical",
            "center": (u, v),
            "average_depth": depth_m,
            "depth_support_ratio": support,
            "depth_spread_m": spread,
            "relative_x": 0.50,
            "relative_y": ratio,
            "graspable": graspable,
            "rejection_reason": reason,
        })
    return candidates


class VlmObjectDetector:
    """Reusable VLM detector whose output matches the current grasp pipeline."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        model: str | Path = DEFAULT_MODEL,
        timeout: float = 120.0,
        client: Any | None = None,
    ) -> None:
        self.client = client or _new_client(base_url=base_url, model=model, timeout=timeout)

    def detect(
        self,
        rgb_image: Any,
        depth_image: Any,
        *,
        targets: Sequence[str],
        nearest_only: bool = True,
        confidence_threshold: float = 0.0,
        max_boxes_per_target: int = 5,
        extra_instructions: str = "",
    ) -> dict[str, list[dict[str, object]]]:
        rgb, depth = _validate_inputs(rgb_image, depth_image)
        names = [str(target).strip() for target in targets if str(target).strip()]
        if not names:
            raise ValueError("targets 不能为空")
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold 必须在 [0, 1]")
        result = self.client.detect(
            rgb,
            targets=names,
            max_boxes_per_target=max_boxes_per_target,
            extra_instructions=extra_instructions,
        )
        output: dict[str, list[dict[str, object]]] = {name: [] for name in names}
        width, height = rgb.shape[1], rgb.shape[0]
        for box in result.boxes:
            confidence = float(box.conf)
            if confidence < confidence_threshold:
                continue
            label = str(box.label).strip()
            # Prefer the model label when exact, otherwise bind a single-target
            # request to that target so translated/synonymous labels still work.
            name = label if label in output else (names[0] if len(names) == 1 else label)
            if name not in output:
                continue
            clipped = _clip_bbox(box.bbox_xyxy.as_list(), width, height)
            if clipped is None:
                continue
            object_depth = _average_depth(depth, clipped)
            x1, y1, x2, y2 = clipped
            output[name].append({
                "center": (round((x1 + x2) / 2.0), round((y1 + y2) / 2.0)),
                "average_depth": object_depth,
                "bbox": tuple(round(value) for value in clipped),
                "confidence": confidence,
                "name": name,
                "class_id": names.index(name),
                "source": "vlm",
                "grasp_candidates": _grasp_candidates(depth, clipped, object_depth),
            })
        for name, detections in output.items():
            detections.sort(key=lambda item: (
                float(item["average_depth"]) if item["average_depth"] is not None else float("inf"),
                -float(item["confidence"]),
            ))
            if nearest_only and detections:
                output[name] = [detections[0]]
        return output


def detect_vlm_objects(
    rgb_image: Any,
    depth_image: Any,
    *,
    targets: Sequence[str],
    nearest_only: bool = True,
    confidence_threshold: float = 0.0,
    max_boxes_per_target: int = 5,
    extra_instructions: str = "",
    base_url: str = DEFAULT_BASE_URL,
    model: str | Path = DEFAULT_MODEL,
    timeout: float = 120.0,
    client: Any | None = None,
) -> dict[str, list[dict[str, object]]]:
    """One-shot convenience wrapper; reuse ``VlmObjectDetector`` in loops."""
    return VlmObjectDetector(
        base_url=base_url, model=model, timeout=timeout, client=client
    ).detect(
        rgb_image,
        depth_image,
        targets=targets,
        nearest_only=nearest_only,
        confidence_threshold=confidence_threshold,
        max_boxes_per_target=max_boxes_per_target,
        extra_instructions=extra_instructions,
    )
