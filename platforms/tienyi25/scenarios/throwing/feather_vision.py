"""左手专用的箭羽识别：只跑 arrow_tail 检测模型，输出箭羽最上端附近的有效深度点。

刻意做减法——不加载箭姿态模型，不做箭轴、暗杆、关键点或箭羽框匹配。多个箭羽
时优先在画面中央偏左下的左手抓取甜点区中，选择位置合适且与其他候选足够分离的
箭羽，并在后续帧中锁定同一目标。

输出的 u、v 与 depth 始终来自同一个真实深度像素：先利用红色箭羽前景确定图像最
上端，再在框内较近的前景深度簇中选择离该上端最近的有效深度像素。多帧同理，取最
接近多帧中值的一次真实观测，不把不同帧的 u/v/depth 拼接。
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

import settings

_VISION = settings.TASK["vision"]
_FEATHER_VISION = settings.TASK["feather_vision"]
# 深度相机在物体边缘有轻微噪声，前景簇取 30 mm 宽
_FOREGROUND_BAND_MM = 30.0
# 箭羽最大有效深度由 task.json 配置，内部统一换算为毫米
_MAX_FEATHER_DEPTH_MM = (
    float(settings.TASK["feather_vision"]["max_depth_m"]) * 1000.0
)
# 多帧比较时把像素与米归一到同一量纲
_UVD_SCALES = np.array([20.0, 20.0, 0.03], dtype=np.float64)

_tail_model_cache = None


def yolo_init():
    """加载箭羽 YOLO，仅加载一次；返回缓存好的模型。

    主流程启动时先调一次，免得第一次识别时才现加载权重卡住几秒。加载后跑一次空预测
    做 GPU 预热：YOLO() 只把权重读进 CPU，首次 predict 还要建 CUDA context、搬显存、
    fuse、按 imgsz 做 cuDNN autotune，不预热的话第一帧照样卡几秒。imgsz 必须和真实
    推理一致，否则 autotune 白做。
    权重与 arrow_vision 的 tail_model 是同一个文件（都读 vision.tail_model），
    但两边各自缓存，同一进程里会各占一份显存。
    """
    global _tail_model_cache
    if _tail_model_cache is None:
        from ultralytics import YOLO

        _tail_model_cache = YOLO(str(settings.ROOT / _VISION["tail_model"]))
        _tail_model_cache.predict(
            np.zeros((720, 1280, 3), dtype=np.uint8),
            imgsz=int(_VISION["imgsz"]),
            verbose=False,
        )
    return _tail_model_cache


def _arrow_tail_boxes(prediction) -> list[dict]:
    """把 YOLO 结果里 arrow_tail 类别的框取出来。"""
    if prediction.boxes is None:
        return []
    detections = []
    for box in prediction.boxes:
        if str(prediction.names[int(box.cls.item())]) != "arrow_tail":
            continue
        detections.append(
            {
                "confidence": float(box.conf.item()),
                "bbox_xyxy": [float(value) for value in box.xyxy[0].tolist()],
            }
        )
    return detections


def _bbox_center(detection: dict) -> tuple[float, float]:
    """返回检测框中心像素。"""
    x1, y1, x2, y2 = detection["bbox_xyxy"]
    return (x1 + x2) * 0.5, (y1 + y2) * 0.5


def _distance_to_bbox(uv, detection: dict) -> float:
    """返回像素到检测框的最短距离；像素位于框内时为零。"""
    u, v = (float(value) for value in uv)
    x1, y1, x2, y2 = detection["bbox_xyxy"]
    return float(
        np.hypot(max(x1 - u, 0.0, u - x2), max(y1 - v, 0.0, v - y2))
    )


def _bbox_gap(left: dict, right: dict) -> float:
    """返回两个检测框边界的最短像素距离；相交或相切时为零。"""
    lx1, ly1, lx2, ly2 = left["bbox_xyxy"]
    rx1, ry1, rx2, ry2 = right["bbox_xyxy"]
    return float(
        np.hypot(max(lx1 - rx2, rx1 - lx2, 0.0), max(ly1 - ry2, ry1 - ly2, 0.0))
    )


def _bbox_area(detection: dict) -> float:
    """返回检测框面积。"""
    x1, y1, x2, y2 = detection["bbox_xyxy"]
    return max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))


def _bbox_intersection_over_smaller(left: dict, right: dict) -> float:
    """交集面积占较小框面积的比例，用于识别嵌套碎片框。"""
    lx1, ly1, lx2, ly2 = left["bbox_xyxy"]
    rx1, ry1, rx2, ry2 = right["bbox_xyxy"]
    intersection_width = max(0.0, min(lx2, rx2) - max(lx1, rx1))
    intersection_height = max(0.0, min(ly2, ry2) - max(ly1, ry1))
    smaller_area = min(_bbox_area(left), _bbox_area(right))
    if smaller_area <= 0.0:
        return 0.0
    return float(intersection_width * intersection_height / smaller_area)


def _isolation_score(detection: dict, detections: list[dict]) -> float:
    """用与最近其他箭羽的边界间距表示单支箭的离散程度。"""
    gaps = [_bbox_gap(detection, other) for other in detections if other is not detection]
    return min(gaps) if gaps else float("inf")


def _eligible_detections(detections: list[dict], image_shape) -> list[dict]:
    """基础过滤：置信度、图像边缘与箭羽框长宽比。"""
    _, width = image_shape[:2]
    edge_margin = float(_FEATHER_VISION["left_edge_margin_ratio"]) * width
    min_conf = float(_FEATHER_VISION["min_select_conf"])
    min_aspect = float(_FEATHER_VISION.get("min_bbox_aspect_ratio", 0.85))
    eligible = []
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox_xyxy"]
        aspect = max(1.0, y2 - y1) / max(1.0, x2 - x1)
        if detection["confidence"] < min_conf:
            continue
        if x1 <= edge_margin or x2 >= width - edge_margin:
            continue
        if aspect < min_aspect:
            continue
        eligible.append(detection)
    return eligible


def _two_x_groups(detections: list[dict]) -> list[list[dict]]:
    """按稳定箭羽间最大横向空隙动态分出左、右两个箭箱群。"""
    min_size = int(_FEATHER_VISION.get("min_box_cluster_size", 2))
    ordered = sorted(detections, key=lambda item: _bbox_center(item)[0])
    if len(ordered) < 2 * min_size:
        return [list(detections)] if detections else []
    gaps = []
    for split in range(min_size, len(ordered) - min_size + 1):
        left_u = _bbox_center(ordered[split - 1])[0]
        right_u = _bbox_center(ordered[split])[0]
        gaps.append((right_u - left_u, split))
    _, best_split = max(gaps)
    return [ordered[:best_split], ordered[best_split:]]


def rank_dynamic_corner_detections(detections: list[dict], image_shape) -> list[dict]:
    """动态生成两个箭箱的左下/右下候选，并按全局从左到右排序。"""
    eligible = _eligible_detections(detections, image_shape)
    if not eligible:
        return []
    ranked = []
    used = set()
    lower_fraction = float(_FEATHER_VISION.get("cluster_lower_fraction", 0.55))
    for group in _two_x_groups(eligible):
        if len(group) < int(_FEATHER_VISION.get("min_box_cluster_size", 2)):
            continue
        centers = np.array([_bbox_center(item) for item in group], dtype=np.float64)
        widths = [item["bbox_xyxy"][2] - item["bbox_xyxy"][0] for item in group]
        heights = [item["bbox_xyxy"][3] - item["bbox_xyxy"][1] for item in group]
        safe_gap = float(_FEATHER_VISION.get("min_corner_gap_bbox_ratio", 0.5)) * float(np.median(widths))
        min_u, max_u = float(np.min(centers[:, 0])), float(np.max(centers[:, 0]))
        min_v, max_v = float(np.min(centers[:, 1])), float(np.max(centers[:, 1]))
        mid_u = (min_u + max_u) * 0.5
        lower_cut = max_v - (max_v - min_v) * lower_fraction
        has_vertical_layers = (max_v - min_v) >= 0.5 * float(np.median(heights))
        for side in ("left", "right"):
            side_items = [
                item
                for item in group
                if (_bbox_center(item)[0] <= mid_u if side == "left" else _bbox_center(item)[0] > mid_u)
            ]
            if not side_items:
                continue
            lower_items = [item for item in side_items if _bbox_center(item)[1] >= lower_cut]
            # 群内明显存在上下层时，该侧没有下层箭就不把上层箭当成下角。
            if has_vertical_layers and not lower_items:
                continue
            pool = lower_items or side_items
            safe_pool = [
                item for item in pool if _isolation_score(item, group) >= safe_gap
            ]
            # 离散度是区域内优选条件，不再作为导致整个角位消失的硬门槛。
            # 角位中没有完全孤立的箭时，仍从该角位选最佳候选。
            candidate_pool = safe_pool or pool
            chosen = max(
                candidate_pool,
                key=lambda item: (
                    _bbox_center(item)[1],
                    _isolation_score(item, group),
                    item["confidence"],
                ),
            )
            if id(chosen) not in used:
                ranked.append(chosen)
                used.add(id(chosen))
    for item in sorted(eligible, key=lambda candidate: -candidate["confidence"]):
        if id(item) not in used:
            ranked.append(item)
            used.add(id(item))
    return ranked


def _build_detection_tracks(frame_records: list[dict], image_shape) -> list[dict]:
    """将静止相机的多帧检测按中心距离关联成稳定箭羽轨迹。"""
    width = image_shape[1]
    max_distance = float(_FEATHER_VISION["association_max_distance_ratio"]) * width
    tracks: list[dict] = []
    for record in frame_records:
        used_tracks = set()
        detections = _eligible_detections(record["detections"], image_shape)
        for detection in sorted(detections, key=lambda item: -item["confidence"]):
            center = np.asarray(_bbox_center(detection), dtype=np.float64)
            choices = []
            for index, track in enumerate(tracks):
                if index in used_tracks:
                    continue
                distance = float(np.linalg.norm(center - track["last_center"]))
                if distance <= max_distance:
                    choices.append((distance, index))
            if choices:
                _, track_index = min(choices)
                track = tracks[track_index]
            else:
                track_index = len(tracks)
                track = {"observations": [], "last_center": center}
                tracks.append(track)
            track["observations"].append((record["frame"], detection))
            track["last_center"] = center
            used_tracks.add(track_index)
    for track in tracks:
        boxes = np.array([item[1]["bbox_xyxy"] for item in track["observations"]])
        confidences = [item[1]["confidence"] for item in track["observations"]]
        track["representative"] = {
            "confidence": float(np.median(confidences)),
            "bbox_xyxy": np.median(boxes, axis=0).astype(float).tolist(),
        }
        track["frames_seen"] = len(track["observations"])
    return tracks


def select_nearest_waist_x(candidates: list[dict]) -> dict | None:
    """选择 WAIST_YAW_LINK 下 x 最小的候选；仅作为纯逻辑接口便于测试。"""
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda item: (
            float(item["waist_pose"][0]),
            int(item.get("dynamic_rank", 0)),
            -float(item["representative"]["confidence"]),
        ),
    )


def select_leftmost_from_nearest_x(
    candidates: list[dict], count: int
) -> dict | None:
    """先取 WAIST_YAW_LINK.x 最小的 count 支，再取 y 最大的一支。"""
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count 必须是大于等于 1 的整数")
    if not candidates:
        return None

    nearest_x = sorted(
        candidates,
        key=lambda item: (
            float(item["waist_pose"][0]),
            -float(item["representative"]["confidence"]),
        ),
    )[:count]
    return max(
        nearest_x,
        key=lambda item: (
            float(item["waist_pose"][1]),
            -float(item["waist_pose"][0]),
            float(item["representative"]["confidence"]),
        ),
    )


def meets_minimum_waist_z(waist_pose: Any, min_z_m: float) -> bool:
    """候选的 WAIST_YAW_LINK.z 是否达到硬性高度阈值。"""
    return len(waist_pose) >= 3 and float(waist_pose[2]) >= float(min_z_m)


def deduplicate_spatial_candidates(
    candidates: list[dict], image_width: int | None = None
) -> list[dict]:
    """按最终 UVD 与腰坐标位置合并同一物理箭羽的重复检测轨迹。"""
    del image_width
    max_uv_distance = float(
        _FEATHER_VISION.get("dedup_max_uv_distance_px", 30.0)
    )
    max_xyz_distance = float(
        _FEATHER_VISION.get("dedup_max_xyz_distance_m", 0.03)
    )
    min_containment = float(
        _FEATHER_VISION.get("dedup_min_containment_ratio", 0.80)
    )
    fragment_max_xyz_distance = float(
        _FEATHER_VISION.get("fragment_max_xyz_distance_m", 0.06)
    )
    fragment_max_depth_difference = float(
        _FEATHER_VISION.get("fragment_max_depth_difference_m", 0.05)
    )
    unique: list[dict] = []
    for candidate in candidates:
        uv = np.asarray(candidate["uvd"][:2], dtype=np.float64)
        xyz = np.asarray(candidate["waist_pose"][:3], dtype=np.float64)
        duplicate_index = None
        for index, kept in enumerate(unique):
            kept_uv = np.asarray(kept["uvd"][:2], dtype=np.float64)
            kept_xyz = np.asarray(kept["waist_pose"][:3], dtype=np.float64)
            uv_distance = float(np.linalg.norm(uv - kept_uv))
            xyz_distance = float(np.linalg.norm(xyz - kept_xyz))
            same_depth_layer = (
                abs(float(candidate["uvd"][2]) - float(kept["uvd"][2]))
                <= fragment_max_depth_difference
            )
            contained_fragment = (
                _bbox_intersection_over_smaller(
                    candidate["representative"], kept["representative"]
                )
                >= min_containment
                and xyz_distance <= fragment_max_xyz_distance
                and same_depth_layer
            )
            if (
                (uv_distance <= max_uv_distance and xyz_distance <= max_xyz_distance)
                or contained_fragment
            ):
                duplicate_index = index
                break
        if duplicate_index is None:
            unique.append(candidate)
            continue

        kept = unique[duplicate_index]
        candidate_quality = (
            _bbox_area(candidate["representative"]),
            int(candidate.get("frames_seen", 0)),
            float(candidate["representative"]["confidence"]),
        )
        kept_quality = (
            _bbox_area(kept["representative"]),
            int(kept.get("frames_seen", 0)),
            float(kept["representative"]["confidence"]),
        )
        if candidate_quality > kept_quality:
            unique[duplicate_index] = candidate
    return unique


def _inside_normalized_roi(
    detection: dict,
    image_shape,
    roi: list[float],
) -> bool:
    """检测框中心是否位于归一化 ROI [x1, y1, x2, y2] 内。"""
    height, width = image_shape[:2]
    center_u, center_v = _bbox_center(detection)
    x1, y1, x2, y2 = (float(value) for value in roi)
    return x1 * width <= center_u <= x2 * width and y1 * height <= center_v <= y2 * height


def _distance_to_region_center(
    detection: dict,
    image_shape,
    center_ratio: list[float],
) -> float:
    """返回检测框中心到指定归一化角位中心的距离。"""
    height, width = image_shape[:2]
    center_u, center_v = _bbox_center(detection)
    target_x, target_y = (float(value) for value in center_ratio)
    return float(
        np.hypot(center_u / width - target_x, center_v / height - target_y)
    )


def select_feather_detection(
    detections: list[dict],
    image_shape,
    *,
    track_uv: tuple[float, float] | None = None,
) -> dict | None:
    """按四个箭箱角位从左到右选箭；跟踪时只匹配原目标。

    首帧依次检查“左箱左下、左箱右下、右箱左下、右箱右下”。每个区域内
    优先选择满足安全间距的箭；四区都无合格目标时，退化为全部可靠检测中
    置信度最高的一个。后续帧使用像素锚点匹配原目标。
    """
    _, width = image_shape[:2]
    min_conf = float(_FEATHER_VISION["min_select_conf"])
    edge_margin = float(_FEATHER_VISION["left_edge_margin_ratio"]) * width
    eligible = []
    for detection in detections:
        x1, _, x2, _ = detection["bbox_xyxy"]
        if detection["confidence"] < min_conf:
            continue
        # 排除仅贴在左右图像边界上的截断框，避免把边缘误检当作“最左”。
        if x1 <= edge_margin or x2 >= width - edge_margin:
            continue
        eligible.append(detection)
    if not eligible:
        return None

    if track_uv is None:
        mode = str(
            _FEATHER_VISION.get(
                "selection_mode", "nearest_x_count_then_maximum_y"
            )
        )
        if mode == "highest_confidence":
            return max(eligible, key=lambda item: item["confidence"])
        if mode == "leftmost":
            return min(
                eligible,
                key=lambda item: (_bbox_center(item)[0], -item["confidence"]),
            )
        if mode in (
            "dynamic_box_corners",
            "minimum_waist_x",
            "nearest_x_count_then_maximum_y",
        ):
            ranked = rank_dynamic_corner_detections(eligible, image_shape)
            return ranked[0] if ranked else max(
                eligible, key=lambda item: item["confidence"]
            )
        if mode == "ordered_corner_isolated":
            min_gap = float(_FEATHER_VISION["min_isolation_ratio"]) * width
            safe = [
                item
                for item in eligible
                if _isolation_score(item, eligible) >= min_gap
            ]
            for region_config in _FEATHER_VISION["ordered_grasp_regions"]:
                region = [
                    item
                    for item in safe
                    if _inside_normalized_roi(
                        item, image_shape, region_config["roi_ratio"]
                    )
                ]
                if region:
                    return min(
                        region,
                        key=lambda item: (
                            _distance_to_region_center(
                                item, image_shape, region_config["center_ratio"]
                            ),
                            -_isolation_score(item, eligible),
                            -item["confidence"],
                        ),
                    )
            return max(eligible, key=lambda item: item["confidence"])
        if mode == "most_isolated":
            return max(
                eligible,
                key=lambda item: (
                    _isolation_score(item, eligible),
                    item["confidence"],
                ),
            )
        raise ValueError(f"未知箭羽选择模式：{mode}")

    max_distance = float(_FEATHER_VISION["track_max_center_distance_ratio"]) * width
    ranked = sorted(eligible, key=lambda item: _distance_to_bbox(track_uv, item))
    nearest = ranked[0]
    distance = _distance_to_bbox(track_uv, nearest)
    return nearest if distance <= max_distance else None


def _map_pixel(uv, source_shape, target_shape) -> tuple[int, int]:
    """彩色像素等比映射到深度图像素。"""
    source_h, source_w = source_shape
    target_h, target_w = target_shape
    u = int(round(float(uv[0]) * (target_w - 1) / max(1, source_w - 1)))
    v = int(round(float(uv[1]) * (target_h - 1) / max(1, source_h - 1)))
    return max(0, min(target_w - 1, u)), max(0, min(target_h - 1, v))


def _depth_to_color_pixel(uv, depth_shape, color_shape) -> tuple[float, float]:
    """深度图像素映射回对应的彩色像素。"""
    depth_h, depth_w = depth_shape
    color_h, color_w = color_shape
    u = float(uv[0]) * max(1, color_w - 1) / max(1, depth_w - 1)
    v = float(uv[1]) * max(1, color_h - 1) / max(1, depth_h - 1)
    return u, v


def _feather_top_uv(bgr: np.ndarray, bbox_xyxy) -> tuple[float, float]:
    """返回箭羽红色主体的图像最上端；提取失败时退化为检测框上边缘中心。"""
    height, width = bgr.shape[:2]
    x1, y1, x2, y2 = [float(value) for value in bbox_xyxy]
    left = max(0, min(width - 1, int(np.floor(x1))))
    top = max(0, min(height - 1, int(np.floor(y1))))
    right = max(left + 1, min(width, int(np.ceil(x2))))
    bottom = max(top + 1, min(height, int(np.ceil(y2))))
    roi = bgr[top:bottom, left:right]
    if roi.size == 0:
        return (x1 + x2) * 0.5, y1

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # 红色跨越 HSV 色相轴两端；适当放宽饱和度与亮度以兼容阴影。
    red_low = cv2.inRange(hsv, (0, 65, 45), (15, 255, 255))
    red_high = cv2.inRange(hsv, (165, 65, 45), (179, 255, 255))
    mask = cv2.bitwise_or(red_low, red_high)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return (x1 + x2) * 0.5, y1

    # 取最大的红色连通区域，避免框内零碎红色背景影响最上端。
    component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    rows, columns = np.nonzero(labels == component)
    if rows.size == 0:
        return (x1 + x2) * 0.5, y1

    min_row = int(np.min(rows))
    # 顶部可能是分叉形状；在最顶端约 5% 高度内取横向中值，避免选择孤立边角。
    top_band = max(2, int(round((bottom - top) * 0.05)))
    top_columns = columns[rows <= min_row + top_band]
    return float(left + np.median(top_columns)), float(top + min_row)


def _feather_red_support(
    bgr: np.ndarray, bbox_xyxy
) -> tuple[int, int, np.ndarray] | None:
    """返回检测框内最大红色连通区域的原点与膨胀掩码。"""
    height, width = bgr.shape[:2]
    x1, y1, x2, y2 = [float(value) for value in bbox_xyxy]
    left = max(0, min(width - 1, int(np.floor(x1))))
    top = max(0, min(height - 1, int(np.floor(y1))))
    right = max(left + 1, min(width, int(np.ceil(x2))))
    bottom = max(top + 1, min(height, int(np.ceil(y2))))
    roi = bgr[top:bottom, left:right]
    if roi.size == 0:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 65, 45), (15, 255, 255)),
        cv2.inRange(hsv, (165, 65, 45), (179, 255, 255)),
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return None
    component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    component_mask = np.where(labels == component, 255, 0).astype(np.uint8)
    component_mask = cv2.dilate(
        component_mask, np.ones((5, 5), np.uint8), iterations=1
    )
    return left, top, component_mask


def bbox_valid_uvd(
    depth_mm: np.ndarray,
    color_shape,
    bbox_xyxy,
    bgr: np.ndarray | None = None,
) -> list[float] | None:
    """返回最靠近箭羽最上端的真实有效深度像素，全无效返回 None。"""
    x1, y1, x2, y2 = [float(value) for value in bbox_xyxy]
    inset_x = max(1.0, (x2 - x1) * 0.08)
    inset_y = max(1.0, (y2 - y1) * 0.08)
    depth_shape = depth_mm.shape[:2]
    if bgr is None:
        target_u, target_v = (x1 + x2) * 0.5, y1
    else:
        target_u, target_v = _feather_top_uv(bgr, bbox_xyxy)
    depth_u1, depth_v1 = _map_pixel((x1 + inset_x, y1 + inset_y), color_shape, depth_shape)
    depth_u2, depth_v2 = _map_pixel((x2 - inset_x, y2 - inset_y), color_shape, depth_shape)
    if depth_u2 < depth_u1 or depth_v2 < depth_v1:
        return None

    roi = depth_mm[depth_v1:depth_v2 + 1, depth_u1:depth_u2 + 1]
    valid_mask = (roi > 50) & (roi <= _MAX_FEATHER_DEPTH_MM)
    if bgr is not None:
        support = _feather_red_support(bgr, bbox_xyxy)
        if support is None:
            return None
        support_left, support_top, support_mask = support
        depth_rows, depth_columns = np.indices(roi.shape)
        depth_us_all = depth_columns + depth_u1
        depth_vs_all = depth_rows + depth_v1
        color_us = np.rint(
            depth_us_all * max(1, color_shape[1] - 1) / max(1, depth_shape[1] - 1)
        ).astype(int)
        color_vs = np.rint(
            depth_vs_all * max(1, color_shape[0] - 1) / max(1, depth_shape[0] - 1)
        ).astype(int)
        local_us = color_us - support_left
        local_vs = color_vs - support_top
        inside = (
            (local_us >= 0)
            & (local_us < support_mask.shape[1])
            & (local_vs >= 0)
            & (local_vs < support_mask.shape[0])
        )
        red_support_mask = np.zeros_like(valid_mask)
        red_support_mask[inside] = support_mask[
            local_vs[inside], local_us[inside]
        ] > 0
        valid_mask &= red_support_mask
    if not np.any(valid_mask):
        return None

    foreground_depth = float(np.median(roi[valid_mask].astype(np.float64)))
    foreground_mask = valid_mask & (
        np.abs(roi.astype(np.float64) - foreground_depth) <= _FOREGROUND_BAND_MM
    )
    rows, columns = np.nonzero(foreground_mask)
    if rows.size == 0:
        return None

    depth_us = columns + depth_u1
    depth_vs = rows + depth_v1
    color_points = np.asarray(
        [
            _depth_to_color_pixel((du, dv), depth_shape, color_shape)
            for du, dv in zip(depth_us, depth_vs)
        ],
        dtype=np.float64,
    )
    distances = (
        (color_points[:, 0] - target_u) ** 2 + (color_points[:, 1] - target_v) ** 2
    )
    best = int(np.argmin(distances))
    return [
        float(color_points[best, 0]),
        float(color_points[best, 1]),
        float(depth_mm[depth_vs[best], depth_us[best]]) * 0.001,
    ]


def most_representative_index(frame_uvds: list[list[float]]) -> int:
    """返回最接近多帧中值的那一次观测的下标。"""
    samples = np.asarray(frame_uvds, dtype=np.float64)
    median = np.median(samples, axis=0)
    distances = np.linalg.norm((samples - median) / _UVD_SCALES, axis=1)
    return int(np.argmin(distances))


def _save_debug(
    output_dir: Path,
    bgr: np.ndarray,
    selected: dict,
    detections: list[dict],
    uvd: list[float],
    frame_uvds: list[list[float]],
) -> None:
    """保存原图、标注图与结果 JSON，便于现场排查。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / "rgb_raw.jpg"), bgr)

    annotated = bgr.copy()
    x1, y1, x2, y2 = [int(round(value)) for value in selected["bbox_xyxy"]]
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 3)
    cv2.circle(
        annotated,
        (int(round(uvd[0])), int(round(uvd[1]))),
        7,
        (0, 255, 255),
        -1,
        cv2.LINE_AA,
    )
    cv2.putText(
        annotated,
        f"arrow_tail conf={selected['confidence']:.2f} depth={uvd[2]:.3f}m",
        (max(0, x1), max(25, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(output_dir / "rgb_target.jpg"), annotated)

    (output_dir / "target.json").write_text(
        json.dumps(
            {
                "uvd": [round(float(value), 6) for value in uvd],
                "selected": selected,
                "detections": detections,
                "frame_uvds": [
                    [round(float(value), 6) for value in frame_uvd]
                    for frame_uvd in frame_uvds
                ],
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )


def _save_failure_debug(
    output_dir: Path,
    bgr: np.ndarray,
    frame_reports: list[dict],
) -> None:
    """识别失败时仍保存最后一帧、全部框和逐帧失败原因。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / "failure_rgb_raw.jpg"), bgr)
    annotated = bgr.copy()
    last_report = frame_reports[-1] if frame_reports else {"detections": []}
    selected_bbox = last_report.get("selected_bbox_xyxy")
    for detection in last_report.get("detections", []):
        x1, y1, x2, y2 = [
            int(round(value)) for value in detection["bbox_xyxy"]
        ]
        is_selected = selected_bbox == detection["bbox_xyxy"]
        color = (0, 255, 255) if is_selected else (255, 180, 0)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            annotated,
            f"conf={detection['confidence']:.2f} u={(x1 + x2) * 0.5:.0f}",
            (max(0, x1), max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    reason = str(last_report.get("reason", "unknown"))
    cv2.putText(
        annotated,
        reason,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(output_dir / "failure_rgb_candidates.jpg"), annotated)
    (output_dir / "failure.json").write_text(
        json.dumps({"frames": frame_reports}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def get_feather_uvd(
    station: Any,
    *,
    output_dir: Path | None = None,
    preferred_uv: tuple[float, float] | list[float] | None = None,
    count: int = 4,
) -> list[float]:
    """识别箭羽并返回 [u, v, depth_m]。

    首次选择时先取 WAIST_YAW_LINK.x 最小的 ``count`` 支，再取其中
    WAIST_YAW_LINK.y 最大的一支。传入 ``preferred_uv`` 时只跟踪原目标，
    不重新执行空间排序。检测或深度不可用时抛 RuntimeError。
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count 必须是大于等于 1 的整数")
    from camera_io import read_head_camera

    model = yolo_init()
    frame_count = int(_VISION["depth_frames"])
    frame_records = []
    last_bgr = None
    for frame_index in range(frame_count):
        if frame_index:
            time.sleep(0.1)
        bgr, depth_mm = read_head_camera(station)
        last_bgr = bgr
        prediction = model.predict(
            bgr,
            conf=float(_VISION["predict_conf"]),
            imgsz=int(_VISION["imgsz"]),
            verbose=False,
        )[0]
        detections = _arrow_tail_boxes(prediction)
        frame_records.append(
            {
                "frame": frame_index,
                "bgr": bgr,
                "depth_mm": depth_mm,
                "detections": detections,
            }
        )

    detected_frames = sum(bool(record["detections"]) for record in frame_records)
    if not detected_frames:
        if output_dir is not None and last_bgr is not None:
            _save_failure_debug(
                output_dir,
                last_bgr,
                [{"frame": item["frame"], "reason": "未检测到 arrow_tail", "detections": []} for item in frame_records],
            )
        raise RuntimeError(f"{frame_count} 帧内均未检测到 arrow_tail")

    image_shape = frame_records[0]["bgr"].shape[:2]
    tracks = _build_detection_tracks(frame_records, image_shape)
    min_track_frames = min(
        frame_count,
        int(_FEATHER_VISION.get("stable_track_min_frames", 3)),
    )
    stable_tracks = [track for track in tracks if track["frames_seen"] >= min_track_frames]
    candidate_tracks = stable_tracks or sorted(
        tracks,
        key=lambda track: (
            track["frames_seen"],
            track["representative"]["confidence"],
        ),
        reverse=True,
    )
    representatives = [track["representative"] for track in candidate_tracks]
    if preferred_uv is None:
        ranked_representatives = rank_dynamic_corner_detections(
            representatives, image_shape
        )
    else:
        anchor = (float(preferred_uv[0]), float(preferred_uv[1]))
        max_distance = (
            float(_FEATHER_VISION["track_max_center_distance_ratio"])
            * image_shape[1]
        )
        ranked_representatives = sorted(
            representatives,
            key=lambda item: _distance_to_bbox(anchor, item),
        )
        ranked_representatives = [
            item
            for item in ranked_representatives
            if _distance_to_bbox(anchor, item) <= max_distance
        ]
    # 动态角位失败时依然用稳定轨迹的多帧置信度降序兜底。
    if not ranked_representatives and preferred_uv is None:
        ranked_representatives = sorted(
            representatives, key=lambda item: -item["confidence"]
        )
    track_by_representative = {
        id(track["representative"]): track for track in candidate_tracks
    }
    from deproject import deproject_uvd

    attempts = []
    spatial_candidates = []
    for dynamic_rank, representative in enumerate(ranked_representatives):
        track = track_by_representative[id(representative)]
        valid_results = []
        for frame_index, detection in track["observations"]:
            record = frame_records[frame_index]
            frame_uvd = bbox_valid_uvd(
                record["depth_mm"],
                record["bgr"].shape[:2],
                detection["bbox_xyxy"],
                record["bgr"],
            )
            if frame_uvd is not None:
                valid_results.append((frame_uvd, record, detection))
        attempt = {
            "representative": representative,
            "dynamic_rank": dynamic_rank,
            "frames_seen": track["frames_seen"],
            "valid_depth_frames": len(valid_results),
        }
        attempts.append(attempt)
        if not valid_results:
            continue
        frame_uvds = [item[0] for item in valid_results]
        frame_uvd, record, selected = valid_results[
            most_representative_index(frame_uvds)
        ]
        try:
            waist_pose = deproject_uvd(station, frame_uvd)
            print("waist_pose :",waist_pose[:3])
        except Exception as error:
            attempt["deproject_error"] = str(error)
            continue
        attempt["uvd"] = [float(value) for value in frame_uvd]
        attempt["waist_xyz_m"] = [float(value) for value in waist_pose[:3]]
        min_waist_z_m = float(_FEATHER_VISION.get("min_waist_z_m", 0.30))
        if not meets_minimum_waist_z(waist_pose, min_waist_z_m):
            attempt["rejection_reason"] = "waist_z_below_minimum"
            attempt["min_waist_z_m"] = min_waist_z_m
            continue
        spatial_candidates.append(
            {
                "representative": representative,
                "dynamic_rank": dynamic_rank,
                "frames_seen": track["frames_seen"],
                "waist_pose": waist_pose,
                "uvd": frame_uvd,
                "frame_uvds": frame_uvds,
                "record": record,
                "selected": selected,
            }
        )

    unique_spatial_candidates = deduplicate_spatial_candidates(spatial_candidates)
    if preferred_uv is None:
        chosen = select_leftmost_from_nearest_x(unique_spatial_candidates, count)
        selection_rule = "nearest_x_count_then_maximum_y"
    else:
        # preferred_uv 用于复核同一支箭，候选已按到锚点的距离排序。
        chosen = unique_spatial_candidates[0] if unique_spatial_candidates else None
        selection_rule = "preferred_uv_tracking"
    if chosen is not None:
        if output_dir is not None:
            _save_debug(
                output_dir,
                chosen["record"]["bgr"],
                chosen["selected"],
                chosen["record"]["detections"],
                chosen["uvd"],
                chosen["frame_uvds"],
            )
            (output_dir / "selection_debug.json").write_text(
                json.dumps(
                    {
                        "selection_rule": selection_rule,
                        "count": count,
                        "min_waist_z_m": float(
                            _FEATHER_VISION.get("min_waist_z_m", 0.30)
                        ),
                        "selected_waist_xyz_m": [
                            float(value) for value in chosen["waist_pose"][:3]
                        ],
                        "stable_tracks": len(stable_tracks),
                        "all_tracks": len(tracks),
                        "spatial_candidates_before_dedup": len(spatial_candidates),
                        "spatial_candidates_after_dedup": len(
                            unique_spatial_candidates
                        ),
                        "attempts": attempts,
                    },
                    ensure_ascii=False,
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
        return chosen["uvd"]

    frame_reports = [
        {
            "frame": record["frame"],
            "reason": "无稳定候选或所有候选深度无效",
            "detections": record["detections"],
        }
        for record in frame_records
    ]
    if output_dir is not None and last_bgr is not None:
        _save_failure_debug(output_dir, last_bgr, frame_reports)
        (output_dir / "selection_attempts.json").write_text(
            json.dumps({"attempts": attempts}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if preferred_uv is not None and not ranked_representatives:
        raise RuntimeError("多帧内未找到跟踪锚点附近的稳定箭羽")
    if not attempts:
        raise RuntimeError("多帧检测未形成可用的稳定箭羽轨迹")
    raise RuntimeError(
        "已形成稳定箭羽轨迹，但所有候选的深度无效或 WAIST_YAW_LINK.z 低于阈值"
    )