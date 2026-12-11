"""头部相机识别箭：姿态模型定位箭轴与抓取像素，检测模型匹配箭羽框并做多帧深度估计。"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

import settings
from camera_io import read_head_camera

_VISION = settings.TASK["vision"]
_model_cache = None


def yolo_init():
    """加载两个 YOLO 模型（箭轴姿态 + 箭羽检测），仅加载一次。"""
    global _model_cache
    if _model_cache is None:
        from ultralytics import YOLO

        _model_cache = (
            YOLO(str(settings.ROOT / _VISION["pose_model"])),
            YOLO(str(settings.ROOT / _VISION["tail_model"])),
        )
    return _model_cache


@dataclass
class Candidate:
    """姿态模型给出的候选箭及其 2D 质量评估。"""

    conf: float
    tail_root: np.ndarray
    shaft_mid: np.ndarray
    grasp_px: tuple[float, float]
    refined_px: tuple[float, float] | None
    status: str
    reason: str
    score: float

    @property
    def best_px(self) -> tuple[float, float]:
        return self.grasp_px if self.refined_px is None else self.refined_px


def _map_pixel(uv, src_shape, dst_shape) -> tuple[int, int]:
    """彩色图像素坐标映射到深度图像素坐标。"""
    src_h, src_w = src_shape
    dst_h, dst_w = dst_shape
    u = int(round(float(uv[0]) * (dst_w - 1) / max(1, src_w - 1)))
    v = int(round(float(uv[1]) * (dst_h - 1) / max(1, src_h - 1)))
    return max(0, min(dst_w - 1, u)), max(0, min(dst_h - 1, v))


def _depth_at(depth_mm, color_uv, color_shape, *, radius=2, percentile=25.0) -> float | None:
    """取彩色像素对应深度图邻域的分位数深度（米），无有效值返回 None。"""
    color_h, color_w = color_shape
    cu, cv_ = int(round(float(color_uv[0]))), int(round(float(color_uv[1])))
    if cu < 0 or cu >= color_w or cv_ < 0 or cv_ >= color_h:
        return None
    depth_h, depth_w = depth_mm.shape[:2]
    du, dv = _map_pixel((cu, cv_), color_shape, (depth_h, depth_w))
    patch = depth_mm[max(0, dv - radius):dv + radius + 1, max(0, du - radius):du + radius + 1]
    valid = patch[patch > 0].astype(np.float64)
    if valid.size == 0:
        return None
    return float(np.percentile(valid, percentile)) * 0.001


def _refine_on_dark_shaft(bgr, tail_root, shaft_mid, grasp_px):
    """沿箭轴在暗色箭杆像素上拟合直线，把抓取点吸附到杆上。

    返回 (精修点或 None, 暗像素占比, 拟合误差或 None, 原因)。
    """
    height, width = bgr.shape[:2]
    axis = shaft_mid - tail_root
    axis_len = float(np.linalg.norm(axis))
    if axis_len < 1e-6:
        return None, 0.0, None, "箭轴长度为零"
    ux, uy = axis / axis_len
    nx, ny = -uy, ux
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    half_len = int(_VISION["shaft_roi_half_length_px"])
    half_width = int(_VISION["shaft_roi_half_width_px"])
    dark_threshold = float(_VISION["dark_pixel_threshold"])
    points = []
    for along in range(-half_len, half_len + 1, 2):
        cx = grasp_px[0] + ux * along
        cy = grasp_px[1] + uy * along
        best = None
        for across in range(-half_width, half_width + 1):
            x = int(round(cx + nx * across))
            y = int(round(cy + ny * across))
            if x < 0 or x >= width or y < 0 or y >= height:
                continue
            value = float(gray[y, x])
            if value > dark_threshold:
                continue
            # 优先选靠近预测箭轴的暗像素
            cost = value + abs(across) * 3.0
            if best is None or cost < best[2]:
                best = (float(x), float(y), cost)
        if best is not None:
            points.append(best)

    dark_ratio = len(points) / max(1, half_len * 2 // 2 + 1)
    if len(points) < 4:
        return None, dark_ratio, None, "暗色箭杆像素过少"

    xy = np.asarray([(p[0], p[1]) for p in points], dtype=np.float32)
    center = xy.mean(axis=0)
    centered = xy - center
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    line_dir = vh[0] if float(np.dot(vh[0], (ux, uy))) >= 0 else -vh[0]
    normal = np.asarray([-line_dir[1], line_dir[0]], dtype=np.float32)
    fit_error = float(np.median(np.abs(np.matmul(centered, normal))))

    grasp = np.asarray(grasp_px, dtype=np.float32)
    refined = center + line_dir * float(np.dot(grasp - center, line_dir))
    refined_px = (
        max(0.0, min(float(width - 1), float(refined[0]))),
        max(0.0, min(float(height - 1), float(refined[1]))),
    )
    return refined_px, dark_ratio, fit_error, "ok"


def _classify(conf, dark_ratio, fit_error, refine_reason) -> tuple[str, str]:
    """综合置信度与箭杆证据给出 OK / LOW_CONF / BAD。"""
    reasons = []
    if conf < float(_VISION["min_usable_conf"]):
        reasons.append(f"置信度极低:{conf:.2f}")
    elif conf < float(_VISION["min_ready_conf"]):
        reasons.append(f"置信度偏低:{conf:.2f}")
    if refine_reason != "ok":
        reasons.append(refine_reason)
    if dark_ratio < float(_VISION["min_shaft_dark_ratio"]):
        reasons.append(f"暗杆占比低:{dark_ratio:.2f}")
    if fit_error is not None and fit_error > float(_VISION["max_shaft_fit_error_px"]):
        reasons.append(f"箭杆拟合差:{fit_error:.1f}px")
    if not reasons:
        return "OK", "ok"
    shaft_ok = (
        refine_reason == "ok"
        and dark_ratio >= float(_VISION["min_shaft_dark_ratio"])
        and (fit_error is None or fit_error <= float(_VISION["max_shaft_fit_error_px"]))
    )
    if shaft_ok and conf >= float(_VISION["min_usable_conf"]):
        return "LOW_CONF", ",".join(reasons)
    return "BAD", ",".join(reasons)


def _select_candidate(prediction, bgr) -> Candidate | None:
    """从姿态模型输出中选出得分最高的候选箭；无候选返回 None。"""
    if prediction.boxes is None or prediction.keypoints is None or len(prediction.boxes) == 0:
        return None
    height, width = bgr.shape[:2]
    confs = prediction.boxes.conf.cpu().numpy()
    keypoints = prediction.keypoints.xy.cpu().numpy()
    alpha = float(_VISION["alpha"])

    candidates = []
    for index in range(len(confs)):
        tail_root = keypoints[index, 0].astype(np.float64)
        shaft_mid = keypoints[index, 1].astype(np.float64)
        axis_len = float(np.linalg.norm(shaft_mid - tail_root))
        if axis_len < float(_VISION["min_axis_len_px"]):
            continue
        grasp_px = (
            max(0.0, min(float(width - 1), tail_root[0] + alpha * (shaft_mid[0] - tail_root[0]))),
            max(0.0, min(float(height - 1), tail_root[1] + alpha * (shaft_mid[1] - tail_root[1]))),
        )
        refined_px, dark_ratio, fit_error, refine_reason = _refine_on_dark_shaft(
            bgr, tail_root, shaft_mid, grasp_px
        )
        status, reason = _classify(float(confs[index]), dark_ratio, fit_error, refine_reason)
        score = (
            float(confs[index]) * 100.0
            + min(axis_len, 220.0) * 0.15
            + grasp_px[1] * 0.002
            + min(dark_ratio, 0.45) * 35.0
        )
        if fit_error is not None:
            score -= min(fit_error, 20.0) * 1.2
        if status == "BAD":
            score -= 35.0
        candidates.append(
            Candidate(
                conf=float(confs[index]),
                tail_root=tail_root,
                shaft_mid=shaft_mid,
                grasp_px=grasp_px,
                refined_px=refined_px,
                status=status,
                reason=reason,
                score=score,
            )
        )
    if not candidates:
        return None
    return max(candidates, key=lambda candidate: candidate.score)


def _match_tail_bbox(candidate, tail_prediction) -> list[float] | None:
    """把候选箭的 tail_root 与检测模型的 arrow_tail 框匹配；不可靠返回 None。"""
    if tail_prediction.boxes is None or len(tail_prediction.boxes) == 0:
        return None
    names = tail_prediction.names
    tx, ty = candidate.tail_root
    matches = []
    for box in tail_prediction.boxes:
        if str(names[int(box.cls.item())]) != "arrow_tail":
            continue
        x1, y1, x2, y2 = (float(value) for value in box.xyxy[0].tolist())
        diagonal = math.hypot(max(1.0, x2 - x1), max(1.0, y2 - y1))
        distance_to_box = math.hypot(max(x1 - tx, 0.0, tx - x2), max(y1 - ty, 0.0, ty - y2))
        center_distance = math.hypot(tx - (x1 + x2) * 0.5, ty - (y1 + y2) * 0.5)
        # tail_root 通常位于箭羽框内或紧邻箭羽根部，框外距离优先级最高
        score = distance_to_box * 10.0 + center_distance / diagonal - float(box.conf.item()) * 0.2
        matches.append((score, distance_to_box, diagonal, [x1, y1, x2, y2]))
    if not matches:
        return None
    _, distance_to_box, diagonal, best = min(matches, key=lambda item: item[0])
    if distance_to_box > max(18.0, diagonal * 0.45):
        return None
    return best


def _tail_box_depth(bgr, depth_mm, candidate, tail_bbox) -> tuple[float | None, str]:
    """箭羽框内采样前景深度并用框外背景排除穿透，返回 (深度米或 None, 原因)。"""
    color_shape = bgr.shape[:2]
    tail_root = candidate.tail_root
    shaft = candidate.shaft_mid - tail_root
    shaft_len = float(np.linalg.norm(shaft))
    if shaft_len < 1e-6:
        return None, "箭轴长度为零"
    # 箭羽位于箭轴反方向
    feather_dir = -shaft / shaft_len
    feather_normal = np.array([-feather_dir[1], feather_dir[0]])

    x1, y1, x2, y2 = tail_bbox
    inset_x = max(2.0, (x2 - x1) * 0.10)
    inset_y = max(2.0, (y2 - y1) * 0.10)
    foreground = []
    for cv_ in np.arange(y1 + inset_y, y2 - inset_y + 0.1, 2.0):
        for cu in np.arange(x1 + inset_x, x2 - inset_x + 0.1, 2.0):
            point = np.array([cu, cv_])
            # 只采 tail_root 箭羽一侧，排除箭杆一侧
            if float(np.dot(point - tail_root, feather_dir)) < -2.0:
                continue
            value_m = _depth_at(depth_mm, point, color_shape)
            if value_m is not None and 0.05 < value_m < 0.8:
                foreground.append(value_m)

    # 沿箭轴取框中心序列，在垂直方向的框外两侧采背景
    corners = np.asarray([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]) - tail_root
    along_values = np.matmul(corners, feather_dir)
    normal_extent = float(np.max(np.abs(np.matmul(corners, feather_normal))))
    background = []
    for along in np.arange(max(0.0, float(along_values.min())), float(along_values.max()) + 0.1, 4.0):
        center = tail_root + feather_dir * along
        for across in (-(normal_extent + 12.0), -(normal_extent + 6.0), normal_extent + 6.0, normal_extent + 12.0):
            value_m = _depth_at(depth_mm, center + feather_normal * across, color_shape, radius=1, percentile=50.0)
            # 背景比箭远得多，上限放宽到 3 m
            if value_m is not None and 0.05 < value_m < 3.0:
                background.append(value_m)

    if len(foreground) < 8:
        return None, "箭羽框深度样本不足"
    if len(background) < 6:
        return None, "背景深度样本不足"

    foreground = np.asarray(foreground)
    # 1cm 分箱取支持数最多的深度簇，拒绝孤立噪点
    bins = np.floor(foreground / 0.01).astype(int)
    unique_bins, counts = np.unique(bins, return_counts=True)
    best_bin = int(unique_bins[int(np.argmax(counts))])
    cluster = foreground[np.abs(foreground - (best_bin + 0.5) * 0.01) <= 0.012]
    if cluster.size < 6:
        return None, "深度簇过小"

    depth_m = float(np.median(cluster))
    mad_max = float(_VISION["depth_mad_max_m"])
    if depth_m >= float(np.median(background)) - 0.012:
        return None, "箭羽深度未领先背景（疑似穿透）"
    if float(np.median(np.abs(cluster - depth_m))) > mad_max:
        return None, "深度簇不稳定"
    return depth_m, "ok"


def _save_debug(output_dir: Path, bgr, candidate, tail_bbox, uvd) -> None:
    """保存识别可视化与结果，便于现场排查。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / "rgb_raw.jpg"), bgr)
    vis = bgr.copy()
    root = tuple(int(round(value)) for value in candidate.tail_root)
    mid = tuple(int(round(value)) for value in candidate.shaft_mid)
    cv2.arrowedLine(vis, root, mid, (0, 255, 0), 3, cv2.LINE_AA, tipLength=0.12)
    point = tuple(int(round(value)) for value in candidate.best_px)
    cv2.circle(vis, point, 9, (0, 255, 255), -1, cv2.LINE_AA)
    x1, y1, x2, y2 = (int(round(value)) for value in tail_bbox)
    cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 255), 3)
    cv2.putText(
        vis,
        f"{candidate.status} conf={candidate.conf:.2f} depth={uvd[2]:.3f}m",
        (16, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(output_dir / "rgb_target.jpg"), vis)
    report = {
        "uvd": [round(float(value), 6) for value in uvd],
        "conf": round(candidate.conf, 4),
        "status": candidate.status,
        "reason": candidate.reason,
        "tail_bbox_xyxy": [round(float(value), 2) for value in tail_bbox],
    }
    (output_dir / "target.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def get_arrow_uvd(station: Any, *, output_dir: Path | None = None) -> list[float]:
    """识别一支箭并返回抓取像素与箭羽深度 [u, v, depth_m]；不可抓时抛 RuntimeError。"""
    pose_model, tail_model = yolo_init()
    bgr, depth_mm = read_head_camera(station)
    prediction = pose_model.predict(
        bgr, conf=float(_VISION["predict_conf"]), imgsz=int(_VISION["imgsz"]), verbose=False
    )[0]
    candidate = _select_candidate(prediction, bgr)
    if candidate is None:
        raise RuntimeError("未检测到箭")
    if candidate.status == "BAD":
        raise RuntimeError(f"2D 质量不合格：{candidate.reason}")
    if candidate.conf < float(_VISION["min_ready_conf"]):
        raise RuntimeError(f"置信度过低：{candidate.conf:.2f}")
    tail_prediction = tail_model.predict(
        bgr, conf=float(_VISION["tail_predict_conf"]), imgsz=int(_VISION["imgsz"]), verbose=False
    )[0]
    tail_bbox = _match_tail_bbox(candidate, tail_prediction)
    if tail_bbox is None:
        raise RuntimeError("未匹配到箭羽框")

    # 多帧箭羽深度：过半有效且时间中值稳定才接受
    frame_count = int(_VISION["depth_frames"])
    depths = []
    reason = "ok"
    for frame_index in range(frame_count):
        if frame_index:
            time.sleep(0.1)
            bgr, depth_mm = read_head_camera(station)
        depth_m, reason = _tail_box_depth(bgr, depth_mm, candidate, tail_bbox)
        if depth_m is not None:
            depths.append(depth_m)
    if len(depths) < 3:
        raise RuntimeError(f"有效深度帧不足：{len(depths)}/{frame_count}（{reason}）")
    depth_array = np.asarray(depths)
    final_depth = float(np.median(depth_array))
    if float(np.median(np.abs(depth_array - final_depth))) > float(_VISION["depth_mad_max_m"]):
        raise RuntimeError("多帧箭羽深度不稳定")

    u, v = candidate.best_px
    uvd = [float(u), float(v), final_depth]
    if output_dir is not None:
        _save_debug(output_dir, bgr, candidate, tail_bbox, uvd)
    return uvd
