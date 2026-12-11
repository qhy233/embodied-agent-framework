"""识别整个壶与壶口，并融合壶口边缘/壶身深度得到壶口中心 UVD。"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

import settings
from camera_io import read_head_camera


_DEFAULTS = {
    "model": "models/pot_opening_best.pt",
    "confidence": 0.15,
    "imgsz": 640,
    "depth_frames": 5,
    "min_depth_m": 0.20,
    "max_depth_m": 5.0,
    "body_depth_band_m": 0.15,
    "min_depth_samples": 6,
}
_CONFIG = {**_DEFAULTS, **settings.TASK.get("pot_vision", {})}
_model_cache = None


def _model():
    global _model_cache
    if _model_cache is None:
        from ultralytics import YOLO

        _model_cache = YOLO(str(settings.ROOT / _CONFIG["model"]))
    return _model_cache


def _detections(prediction) -> list[dict]:
    result = []
    if prediction.boxes is None:
        return result
    for box in prediction.boxes:
        result.append(
            {
                "class_name": str(prediction.names[int(box.cls.item())]),
                "confidence": float(box.conf.item()),
                "bbox_xyxy": [float(v) for v in box.xyxy[0].tolist()],
            }
        )
    return result


def _select_pair(detections: list[dict]) -> tuple[dict, dict]:
    pots = [item for item in detections if item["class_name"] == "pot"]
    openings = [item for item in detections if item["class_name"] == "pot_opening"]
    if not pots:
        raise RuntimeError("未检测到 pot")
    if not openings:
        raise RuntimeError("未检测到 pot_opening")
    pot = max(pots, key=lambda item: item["confidence"])
    px1, py1, px2, py2 = pot["bbox_xyxy"]
    margin_x = max(5.0, (px2 - px1) * 0.15)
    margin_y = max(5.0, (py2 - py1) * 0.15)
    matched = []
    for opening in openings:
        x1, y1, x2, y2 = opening["bbox_xyxy"]
        center_u, center_v = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        if px1 - margin_x <= center_u <= px2 + margin_x and py1 - margin_y <= center_v <= py2 + margin_y:
            matched.append(opening)
    if not matched:
        raise RuntimeError("检测到壶口，但未与最高置信度的壶匹配")
    return pot, max(matched, key=lambda item: item["confidence"])


def _map_bbox(bbox, color_shape, depth_shape) -> tuple[int, int, int, int]:
    color_h, color_w = color_shape
    depth_h, depth_w = depth_shape
    x1, y1, x2, y2 = bbox
    du1 = int(round(x1 * (depth_w - 1) / max(1, color_w - 1)))
    dv1 = int(round(y1 * (depth_h - 1) / max(1, color_h - 1)))
    du2 = int(round(x2 * (depth_w - 1) / max(1, color_w - 1)))
    dv2 = int(round(y2 * (depth_h - 1) / max(1, color_h - 1)))
    return (
        max(0, min(depth_w - 1, du1)),
        max(0, min(depth_h - 1, dv1)),
        max(0, min(depth_w - 1, du2)),
        max(0, min(depth_h - 1, dv2)),
    )


def _valid(values: np.ndarray) -> np.ndarray:
    low = float(_CONFIG["min_depth_m"]) * 1000.0
    high = float(_CONFIG["max_depth_m"]) * 1000.0
    values = values.astype(np.float64)
    return values[(values >= low) & (values <= high)]


def _opening_depth_m(depth_mm: np.ndarray, color_shape, pot_bbox, opening_bbox) -> tuple[float, str]:
    """避开壶口空心中心，以壶身深度约束壶口边缘深度。"""
    depth_shape = depth_mm.shape[:2]
    px1, py1, px2, py2 = _map_bbox(pot_bbox, color_shape, depth_shape)
    ox1, oy1, ox2, oy2 = _map_bbox(opening_bbox, color_shape, depth_shape)
    if px2 <= px1 or py2 <= py1 or ox2 <= ox1 or oy2 <= oy1:
        raise RuntimeError("壶或壶口检测框尺寸无效")

    # 壶身参考区域：壶口下方、壶身中间 60%，避免桌面与壶口空洞。
    body_x1 = px1 + int((px2 - px1) * 0.20)
    body_x2 = px2 - int((px2 - px1) * 0.20)
    body_y1 = max(oy2, py1 + int((py2 - py1) * 0.25))
    body_y2 = py1 + int((py2 - py1) * 0.85)
    body_values = _valid(depth_mm[body_y1:body_y2 + 1, body_x1:body_x2 + 1])
    if body_values.size < int(_CONFIG["min_depth_samples"]):
        raise RuntimeError("壶身区域有效深度不足")
    body_seed = float(np.percentile(body_values, 30.0))
    body_cluster = body_values[np.abs(body_values - body_seed) <= 80.0]
    body_depth = float(np.median(body_cluster if body_cluster.size else body_values))

    opening_roi = depth_mm[oy1:oy2 + 1, ox1:ox2 + 1]
    ring = np.ones(opening_roi.shape, dtype=bool)
    height, width = opening_roi.shape
    inner_x1, inner_x2 = int(width * 0.28), int(width * 0.72)
    inner_y1, inner_y2 = int(height * 0.28), int(height * 0.72)
    ring[inner_y1:inner_y2 + 1, inner_x1:inner_x2 + 1] = False
    ring_values = _valid(opening_roi[ring])
    band_mm = float(_CONFIG["body_depth_band_m"]) * 1000.0
    matched = ring_values[np.abs(ring_values - body_depth) <= band_mm]
    if matched.size >= int(_CONFIG["min_depth_samples"]):
        return float(np.median(matched)) * 0.001, "opening_ring"
    # 壶口边缘深度太稀疏时，用同一壶身的前表面距离，绝不读取空心中心。
    return body_depth * 0.001, "pot_body_fallback"


def get_pot_opening_observation(station: Any, *, output_dir: Path | None = None) -> dict:
    """返回壶/壶口框及壶口中心 UVD；识别或深度失败时抛 RuntimeError。

    给了 output_dir 时无论成败都存图：成功存选中帧的标注图，全帧失败存最后一帧的
    原图与全类别标注图，另附逐帧失败原因。部分帧失败时把原因一并写进成功的 JSON。
    """
    observations = []
    failures = []
    frame_count = int(_CONFIG["depth_frames"])
    detector = _model()
    for index in range(frame_count):
        if index:
            time.sleep(0.1)
        bgr, depth_mm = read_head_camera(station)
        prediction = detector.predict(
            bgr,
            conf=float(_CONFIG["confidence"]),
            imgsz=int(_CONFIG["imgsz"]),
            verbose=False,
        )[0]
        detections = _detections(prediction)
        try:
            pot, opening = _select_pair(detections)
            x1, y1, x2, y2 = opening["bbox_xyxy"]
            center_u, center_v = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            depth_m, depth_source = _opening_depth_m(
                depth_mm, bgr.shape[:2], pot["bbox_xyxy"], opening["bbox_xyxy"]
            )
            observations.append(
                {
                    "pot": pot,
                    "pot_opening": opening,
                    "opening_uvd": [center_u, center_v, depth_m],
                    "depth_source": depth_source,
                    "bgr": bgr,
                    "detections": detections,
                }
            )
        except RuntimeError as exc:
            failures.append(
                {"frame": index, "error": str(exc), "detections": detections, "bgr": bgr}
            )

    if not observations:
        if output_dir is not None:
            _save_failure(output_dir, failures)
        reason = failures[-1]["error"] if failures else "未取到任何帧"
        raise RuntimeError(f"{frame_count} 帧内没有可用壶口观测：{reason}")
    samples = np.asarray([item["opening_uvd"] for item in observations], dtype=np.float64)
    median = np.median(samples, axis=0)
    scales = np.array([20.0, 20.0, 0.05])
    best = int(np.argmin(np.linalg.norm((samples - median) / scales, axis=1)))
    selected = observations[best]
    result = {key: value for key, value in selected.items() if key not in ("bgr", "detections")}
    result["frame_uvds"] = [item["opening_uvd"] for item in observations]
    result["failed_frames"] = [
        {"frame": item["frame"], "error": item["error"]} for item in failures
    ]
    if output_dir is not None:
        debug_selected = dict(selected)
        debug_selected["frame_uvds"] = result["frame_uvds"]
        debug_selected["failed_frames"] = result["failed_frames"]
        _save_debug(output_dir, debug_selected)
    return result


def _annotate(bgr: np.ndarray, detections: list[dict], banner: str) -> np.ndarray:
    """画出全部类别的检测框，顶部叠一行说明。"""
    annotated = bgr.copy()
    palette = {"pot": (0, 255, 0), "pot_opening": (0, 165, 255)}
    for item in detections:
        x1, y1, x2, y2 = [int(round(value)) for value in item["bbox_xyxy"]]
        color = palette.get(item["class_name"], (200, 200, 200))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            annotated,
            f"{item['class_name']} {item['confidence']:.2f}",
            (x1, max(20, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )
    cv2.putText(annotated, banner, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return annotated


def _save_failure(output_dir: Path, failures: list[dict]) -> None:
    """全帧失败时存最后一帧的原图与全类别标注图，附逐帧原因。

    只存一帧图：场景是静态的，多存几张诊断价值有限却会占盘（失败可能被无限重试）。
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "result": "failed",
        "frames": [
            {"frame": item["frame"], "error": item["error"], "detections": item["detections"]}
            for item in failures
        ],
    }
    (output_dir / "failure.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if not failures:
        return
    last = failures[-1]
    cv2.imwrite(str(output_dir / "rgb_raw.jpg"), last["bgr"])
    cv2.imwrite(
        str(output_dir / "rgb_failed.jpg"),
        _annotate(last["bgr"], last["detections"], _ascii_banner(last)),
    )


def _ascii_banner(failure: dict) -> str:
    """给标注图用的纯 ASCII 摘要：这一帧检到了什么、缺了哪一类。"""
    found = {item["class_name"] for item in failure["detections"]}
    detected = ", ".join(
        f"{item['class_name']}={item['confidence']:.2f}" for item in failure["detections"]
    )
    missing = ", ".join(sorted({"pot", "pot_opening"} - found))
    return (
        f"FAILED frame {failure['frame']}  det: {detected or 'none'}"
        + (f"  MISSING: {missing}" if missing else "  (pair match failed)")
    )


def get_pot_opening_uvd(station: Any, *, output_dir: Path | None = None) -> list[float]:
    """简化接口：返回 [壶口中心u, 壶口中心v, 融合深度m]。"""
    return get_pot_opening_observation(station, output_dir=output_dir)["opening_uvd"]


def _save_debug(output_dir: Path, selected: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    bgr = selected["bgr"]
    cv2.imwrite(str(output_dir / "rgb_raw.jpg"), bgr)
    annotated = bgr.copy()
    for key, color in (("pot", (0, 255, 0)), ("pot_opening", (0, 165, 255))):
        item = selected[key]
        x1, y1, x2, y2 = [int(round(v)) for v in item["bbox_xyxy"]]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
        cv2.putText(annotated, f"{key} {item['confidence']:.2f}", (x1, max(25, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    u, v, depth_m = selected["opening_uvd"]
    cv2.circle(annotated, (int(round(u)), int(round(v))), 7, (0, 255, 255), -1)
    cv2.putText(annotated, f"depth={depth_m:.3f}m {selected['depth_source']}", (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
    cv2.imwrite(str(output_dir / "rgb_target.jpg"), annotated)
    report = {
        "result": "ok",
        "pot": selected["pot"],
        "pot_opening": selected["pot_opening"],
        "opening_uvd": [round(float(v), 6) for v in selected["opening_uvd"]],
        "depth_source": selected["depth_source"],
        "frame_uvds": [
            [round(float(v), 6) for v in uvd]
            for uvd in selected["frame_uvds"]
        ],
        # 部分帧失败也记下来：失败帧多说明识别在临界状态，值得关注
        "failed_frames": selected.get("failed_frames", []),
    }
    (output_dir / "target.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
