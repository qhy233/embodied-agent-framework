"""识别壶与壶口，用中心像素射线和固定腰系高度计算壶口中心。"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

import settings
from camera_io import read_hand_camera, read_head_camera
from deproject import (
    deproject_uvd,
    hand_waist_point_camera_depth,
    intersect_hand_waist_height,
    intersect_waist_height,
    waist_point_camera_depth,
)

_CONFIG = settings.TASK.get("pot_vision", {})
_model_cache = None


class GeometryValidationError(RuntimeError):
    """几何校验失败，同时保留用于现场诊断的中间结果。"""

    def __init__(self, message: str, geometry: dict) -> None:
        super().__init__(message)
        self.geometry = geometry


def yolo_init():
    """加载壶/壶口 YOLO，仅加载一次；返回缓存好的模型。

    主流程启动时先调一次，免得第一次识别时才现加载权重卡住几秒。加载后跑一次空预测
    做 GPU 预热：YOLO() 只把权重读进 CPU，首次 predict 还要建 CUDA context、搬显存、
    fuse、按 imgsz 做 cuDNN autotune，不预热的话第一帧照样卡几秒。imgsz 必须和真实
    推理一致，否则 autotune 白做。
    """
    global _model_cache
    if _model_cache is None:
        from ultralytics import YOLO

        _model_cache = YOLO(str(settings.ROOT / _CONFIG["model"]))
        _model_cache.predict(
            np.zeros((720, 1280, 3), dtype=np.uint8),
            imgsz=int(_CONFIG["imgsz"]),
            verbose=False,
        )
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


def _junction_uvs(opening_bbox) -> list[list[float]]:
    """按壶口框比例给出左右实体交界区域中心；比例均由配置控制。"""
    x1, y1, x2, y2 = [float(value) for value in opening_bbox]
    y = y1 + (y2 - y1) * float(_CONFIG["junction_y_ratio"])
    ratios = [float(value) for value in _CONFIG["junction_x_ratios"]]
    if len(ratios) != 2:
        raise RuntimeError("junction_x_ratios 必须包含左右两个比例")
    return [[x1 + (x2 - x1) * ratio, y] for ratio in ratios]


def _junction_uvd(depth_mm: np.ndarray, color_shape, uv, reference_depth_m: float) -> list[float]:
    """返回交界ROI内一个真实前景像素的 ``[u,v,depth_m]``。"""
    color_h, color_w = color_shape
    depth_h, depth_w = depth_mm.shape[:2]
    u, v = [float(value) for value in uv]
    radius = int(_CONFIG["junction_roi_radius_px"])
    du = int(round(u * (depth_w - 1) / max(1, color_w - 1)))
    dv = int(round(v * (depth_h - 1) / max(1, color_h - 1)))
    dr = max(1, int(round(radius * depth_w / max(1, color_w))))
    x1, x2 = max(0, du - dr), min(depth_w - 1, du + dr)
    y1, y2 = max(0, dv - dr), min(depth_h - 1, dv + dr)
    roi = depth_mm[y1:y2 + 1, x1:x2 + 1].astype(np.float64) * 0.001
    valid = (
        (roi >= float(_CONFIG["min_depth_m"]))
        & (roi <= float(_CONFIG["max_depth_m"]))
        & (np.abs(roi - float(reference_depth_m)) <= float(_CONFIG["junction_depth_band_m"]))
    )
    values = roi[valid]
    if values.size < int(_CONFIG["junction_min_depth_samples"]):
        raise RuntimeError("壶耳交界区域有效前景深度不足")
    median_depth = float(np.median(values))
    local = valid & (
        np.abs(roi - median_depth)
        <= float(_CONFIG["junction_local_depth_tolerance_m"])
    )
    rows, columns = np.nonzero(local)
    if rows.size == 0:
        raise RuntimeError("壶耳交界区域没有稳定深度簇")
    depth_us, depth_vs = columns + x1, rows + y1
    distances = (depth_us - du) ** 2 + (depth_vs - dv) ** 2
    best = int(np.argmin(distances))
    selected_du, selected_dv = int(depth_us[best]), int(depth_vs[best])
    selected_u = selected_du * max(1, color_w - 1) / max(1, depth_w - 1)
    selected_v = selected_dv * max(1, color_h - 1) / max(1, depth_h - 1)
    return [float(selected_u), float(selected_v), float(depth_mm[selected_dv, selected_du]) * 0.001]


def _opening_waist(station: Any, depth_mm: np.ndarray, color_shape, opening_bbox,
                   reference_depth_m: float) -> dict:
    """用左右交界深度验证壶口中心射线，并以固定高度交点作为最终坐标。"""
    junction_uvs = _junction_uvs(opening_bbox)
    junction_uvds = [
        _junction_uvd(depth_mm, color_shape, uv, reference_depth_m)
        for uv in junction_uvs
    ]
    junction_points = np.asarray(
        [deproject_uvd(station, uvd)[:3] for uvd in junction_uvds], dtype=np.float64
    )
    measured = np.mean(junction_points, axis=0) + np.asarray(
        _CONFIG["junction_to_opening_offset_waist_m"], dtype=np.float64
    )
    z_fixed = float(_CONFIG["opening_height_waist_m"])
    center_u = float(sum(uv[0] for uv in junction_uvs) * 0.5)
    center_v = float(sum(uv[1] for uv in junction_uvs) * 0.5)
    plane_center = intersect_waist_height(station, center_u, center_v, z_fixed)
    z_difference = abs(float(junction_points[0, 2] - junction_points[1, 2]))
    height_error = abs(float(measured[2] - z_fixed))
    horizontal_error = float(np.linalg.norm(measured[:2] - plane_center[:2]))
    geometry = {
        "opening_waist_xyz": plane_center.tolist(),
        "junction_uvds": junction_uvds,
        "junction_waist_xyz": junction_points.tolist(),
        "junction_center_waist_xyz": measured.tolist(),
        "validation_errors_m": {
            "junction_z_difference": z_difference,
            "height": height_error,
            "horizontal": horizontal_error,
        },
    }
    if z_difference > float(_CONFIG["max_junction_z_difference_m"]):
        raise GeometryValidationError(
            f"左右交界点高度差过大：{z_difference:.3f} m", geometry
        )
    if height_error > float(_CONFIG["max_height_error_m"]):
        raise GeometryValidationError(
            f"交界点估计高度偏离固定高度：{height_error:.3f} m", geometry
        )
    if horizontal_error > float(_CONFIG["max_horizontal_error_m"]):
        raise GeometryValidationError(
            f"交界点与固定高度射线水平误差过大：{horizontal_error:.3f} m", geometry
        )
    return geometry


def _fixed_height_geometry(station: Any, opening_bbox) -> dict:
    """仅用壶口框中心射线与固定腰系高度平面计算壶口中心。"""
    x1, y1, x2, y2 = [float(value) for value in opening_bbox]
    center_u, center_v = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    center = intersect_waist_height(
        station, center_u, center_v, float(_CONFIG["opening_height_waist_m"])
    )
    return {
        "opening_waist_xyz": center.tolist(),
        "opening_uvd": [
            center_u,
            center_v,
            waist_point_camera_depth(station, center),
        ],
        "depth_source": "fixed_height_plane",
        "geometry_mode": "fixed_height_ray",
    }


def _opening_depth_m(
    depth_mm: np.ndarray,
    color_shape,
    pot_bbox,
    opening_bbox,
    *,
    inverted_vertical: bool = False,
) -> tuple[float, str]:
    """避开壶口空心中心，以壶身深度约束壶口边缘深度。"""
    depth_shape = depth_mm.shape[:2]
    px1, py1, px2, py2 = _map_bbox(pot_bbox, color_shape, depth_shape)
    ox1, oy1, ox2, oy2 = _map_bbox(opening_bbox, color_shape, depth_shape)
    if px2 <= px1 or py2 <= py1 or ox2 <= ox1 or oy2 <= oy1:
        raise RuntimeError("壶或壶口检测框尺寸无效")

    # 壶身参考区域取壶身中间 60%，避开桌面与壶口空洞。
    body_x1 = px1 + int((px2 - px1) * 0.20)
    body_x2 = px2 - int((px2 - px1) * 0.20)
    if inverted_vertical:
        body_y1 = py2 - int((py2 - py1) * 0.85)
        body_y2 = min(oy1, py2 - int((py2 - py1) * 0.25))
    else:
        body_y1 = max(oy2, py1 + int((py2 - py1) * 0.25))
        body_y2 = py1 + int((py2 - py1) * 0.85)
    if body_x2 <= body_x1 or body_y2 <= body_y1:
        raise RuntimeError(
            "壶身深度区域为空："
            f"body_roi=({body_x1},{body_y1})-({body_x2},{body_y2})"
        )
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


def _get_hand_camera_observation(
    station: Any, detector: Any, *, output_dir: Path | None = None
) -> dict:
    """识别腕部相机中的壶口，并用左腕标定与实时关节状态转换到腰坐标系。"""
    observations = []
    failures = []
    frame_count = int(_CONFIG["depth_frames"])
    for index in range(frame_count):
        if index:
            time.sleep(0.1)
        bgr = None
        camera_raw_bgr = None
        detections = []
        try:
            bgr, depth_mm = read_hand_camera(station)
            camera_raw_bgr = bgr
            # 硬件安装已调整，腕部相机画面直接送模型识别。
            prediction = detector.predict(
                bgr,
                conf=float(_CONFIG["confidence"]),
                imgsz=int(_CONFIG["imgsz"]),
                verbose=False,
            )[0]
            detections = _detections(prediction)
            pot, opening = _select_pair(detections)
            x1, y1, x2, y2 = opening["bbox_xyxy"]
            height, width = bgr.shape[:2]
            pot_bbox_camera_raw = list(pot["bbox_xyxy"])
            opening_bbox_camera_raw = list(opening["bbox_xyxy"])
            detection_u = (x1 + x2) * 0.5
            detection_v = (y1 + y2) * 0.5
            raw_u = detection_u
            raw_v = detection_v
            opening_waist = intersect_hand_waist_height(
                station,
                raw_u,
                raw_v,
                float(_CONFIG["opening_height_waist_m"]),
            )
            equivalent_depth_m = hand_waist_point_camera_depth(station, opening_waist)
            opening_uvd_detection = [detection_u, detection_v, equivalent_depth_m]
            opening_uvd = [raw_u, raw_v, equivalent_depth_m]
            observations.append(
                {
                    "camera": "hand",
                    "camera_key": settings.TASK["station"]["hand_camera_key"],
                    "pot": pot,
                    "pot_opening": opening,
                    "opening_uvd": opening_uvd,
                    "opening_uvd_detection": opening_uvd_detection,
                    "pot_bbox_camera_raw": pot_bbox_camera_raw,
                    "opening_bbox_camera_raw": opening_bbox_camera_raw,
                    "opening_waist_xyz": opening_waist.tolist(),
                    "depth_source": "fixed_height_plane",
                    "geometry_mode": "fixed_height_ray",
                    "preprocessing": "none",
                    "camera_raw_bgr": camera_raw_bgr,
                    "bgr": bgr,
                    "detections": detections,
                }
            )
        except (RuntimeError, KeyError) as exc:
            failures.append(
                {
                    "frame": index,
                    "error": str(exc),
                    "camera_raw_bgr": camera_raw_bgr,
                    "bgr": bgr,
                    "detections": detections,
                }
            )

    # Keep full OpenCV frames in ``failures`` for debug image output, but do
    # not expose ndarrays in the JSON-serializable result returned below.
    failure_reports = [
        {
            "frame": item["frame"],
            "error": item["error"],
            "detections": item["detections"],
        }
        for item in failures
    ]

    if not observations:
        if output_dir is not None:
            _save_failure(output_dir / "hand", failures)
        reason = failures[-1]["error"] if failures else "未取到任何帧"
        return {
            "camera": "hand",
            "camera_key": settings.TASK["station"]["hand_camera_key"],
            "status": "failed",
            "error": f"{frame_count} 帧内没有可用壶口观测：{reason}",
            "failed_frames": failure_reports,
        }

    samples = np.asarray(
        [item["opening_waist_xyz"] for item in observations], dtype=np.float64
    )
    median = np.median(samples, axis=0)
    scales = np.array([0.05, 0.05, 0.01])
    best = int(np.argmin(np.linalg.norm((samples - median) / scales, axis=1)))
    selected = observations[best]
    result = {
        key: value
        for key, value in selected.items()
        if key not in ("camera_raw_bgr", "bgr", "detections")
    }
    result["status"] = "ok"
    result["frame_uvds"] = [item["opening_uvd"] for item in observations]
    result["failed_frames"] = failure_reports
    if output_dir is not None:
        hand_dir = output_dir / "hand"
        hand_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(hand_dir / "rgb_raw.jpg"), selected["camera_raw_bgr"])
        cv2.imwrite(str(hand_dir / "rgb_detection_input.jpg"), selected["bgr"])
        cv2.imwrite(
            str(hand_dir / "rgb_target.jpg"),
            _annotate(selected["bgr"], selected["detections"], "hand camera"),
        )
        (hand_dir / "target.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return result


def get_pot_opening_observation(station: Any, *, output_dir: Path | None = None) -> dict:
    """返回壶/壶口框及壶口中心 UVD；识别或深度失败时抛 RuntimeError。

    给了 output_dir 时无论成败都存图：成功存选中帧的标注图，全帧失败存最后一帧的
    原图与全类别标注图，另附逐帧失败原因。部分帧失败时把原因一并写进成功的 JSON。
    """
    observations = []
    failures = []
    frame_count = int(_CONFIG["depth_frames"])
    detector = yolo_init()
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
            mode = str(_CONFIG["position_mode"])
            if mode == "fixed_height_ray":
                waist_geometry = _fixed_height_geometry(station, opening["bbox_xyxy"])
            elif mode == "junction_validated_ray":
                depth_m, depth_source = _opening_depth_m(
                    depth_mm, bgr.shape[:2], pot["bbox_xyxy"], opening["bbox_xyxy"]
                )
                waist_geometry = _opening_waist(
                    station, depth_mm, bgr.shape[:2], opening["bbox_xyxy"], depth_m
                )
                waist_geometry.update(
                    {
                        "opening_uvd": [center_u, center_v, depth_m],
                        "depth_source": depth_source,
                        "geometry_mode": mode,
                    }
                )
            else:
                raise RuntimeError(f"不支持的 pot_vision.position_mode：{mode}")
            observations.append(
                {
                    "pot": pot,
                    "pot_opening": opening,
                    **waist_geometry,
                    "bgr": bgr,
                    "detections": detections,
                }
            )
        except RuntimeError as exc:
            failures.append(
                {
                    "frame": index,
                    "error": str(exc),
                    "detections": detections,
                    "bgr": bgr,
                    "geometry": getattr(exc, "geometry", None),
                }
            )

    if not observations:
        if output_dir is not None:
            _save_failure(output_dir, failures)
        reason = failures[-1]["error"] if failures else "未取到任何帧"
        raise RuntimeError(f"{frame_count} 帧内没有可用壶口观测：{reason}")
    samples = np.asarray([item["opening_waist_xyz"] for item in observations], dtype=np.float64)
    median = np.median(samples, axis=0)
    scales = np.array([0.05, 0.05, 0.01])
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
    # 保留原有头部字段供导航/瞄准使用，并额外明确给出头部、腕部两路结果。
    result["camera"] = "head"
    result["camera_key"] = settings.TASK["station"]["head_camera_key"]
    result["status"] = "ok"
    result["head_observation"] = dict(result)
    result["hand_observation"] = _get_hand_camera_observation(
        station, detector, output_dir=output_dir
    )
    return result


def _annotate(
    bgr: np.ndarray,
    detections: list[dict],
    banner: str,
    geometry: dict | None = None,
) -> np.ndarray:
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
    if geometry:
        for label, point in zip(("L", "R"), geometry.get("junction_uvds", [])):
            pixel = (int(round(point[0])), int(round(point[1])))
            cv2.circle(annotated, pixel, 8, (255, 255, 0), 2)
            cv2.putText(
                annotated,
                f"{label} {point[2]:.3f}m",
                (pixel[0] + 9, pixel[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 0),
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
            {
                "frame": item["frame"],
                "error": item["error"],
                "detections": item.get("detections", []),
                "geometry": item.get("geometry"),
            }
            for item in failures
        ],
    }
    (output_dir / "failure.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    captured = [item for item in failures if item.get("bgr") is not None]
    if not captured:
        return
    last = captured[-1]
    if last.get("camera_raw_bgr") is not None:
        cv2.imwrite(str(output_dir / "rgb_raw.jpg"), last["camera_raw_bgr"])
        cv2.imwrite(str(output_dir / "rgb_detection_input.jpg"), last["bgr"])
    else:
        cv2.imwrite(str(output_dir / "rgb_raw.jpg"), last["bgr"])
    cv2.imwrite(
        str(output_dir / "rgb_failed.jpg"),
        _annotate(
            last["bgr"],
            last["detections"],
            last["error"],
            last.get("geometry"),
        ),
    )


def get_pot_opening_hand_observation(station: Any, *, output_dir: Path | None = None) -> dict:
    """只跑腕部（手眼）相机那一路，不受头部识别成败影响。

    与 get_pot_opening_observation 的区别有两处：那个函数头部先跑，头部一帧都识别不到
    就整体抛 RuntimeError，腕部根本轮不上；而且腕部结果挂在 ``hand_observation`` 旁支。
    这里直接返回腕部结果本身，失败时返回 ``status="failed"`` 的字典而不抛。
    结果里的 ``opening_waist_xyz`` 已经用腕部标定与实时臂关节转到腰系，不要再过
    deproject_uvd——那条链绑的是头部外参。
    """
    return _get_hand_camera_observation(station, yolo_init(), output_dir=output_dir)


def get_pot_opening_uvd(station: Any, *, output_dir: Path | None = None) -> list[float]:
    """兼容接口：返回 [u, v, 等效相机轴向深度m]，可继续交给 deproject_uvd。"""
    return get_pot_opening_observation(station, output_dir=output_dir)["opening_uvd"]


def get_pot_opening_waist(station: Any, *, output_dir: Path | None = None) -> list[float]:
    """直接返回固定高度射线交点在腰坐标系下的 ``[x,y,z]``。"""
    return get_pot_opening_observation(station, output_dir=output_dir)["opening_waist_xyz"]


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
    for label, point in zip(("L", "R"), selected.get("junction_uvds", [])):
        pixel = (int(round(point[0])), int(round(point[1])))
        cv2.circle(annotated, pixel, 7, (255, 255, 0), 2)
        cv2.putText(annotated, label, (pixel[0] + 8, pixel[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(annotated, f"depth={depth_m:.3f}m {selected['depth_source']}", (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
    cv2.imwrite(str(output_dir / "rgb_target.jpg"), annotated)
    report = {
        "result": "ok",
        "pot": selected["pot"],
        "pot_opening": selected["pot_opening"],
        "opening_uvd": [round(float(v), 6) for v in selected["opening_uvd"]],
        "depth_source": selected["depth_source"],
        "geometry_mode": selected["geometry_mode"],
        "opening_waist_xyz": selected["opening_waist_xyz"],
        "junction_uvds": selected.get("junction_uvds", []),
        "junction_waist_xyz": selected.get("junction_waist_xyz", []),
        "junction_center_waist_xyz": selected.get("junction_center_waist_xyz"),
        "validation_errors_m": selected.get("validation_errors_m", {}),
        "frame_uvds": [
            [round(float(v), 6) for v in uvd]
            for uvd in selected["frame_uvds"]
        ],
        # 部分帧失败也记下来：失败帧多说明识别在临界状态，值得关注
        "failed_frames": selected.get("failed_frames", []),
    }
    (output_dir / "target.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")