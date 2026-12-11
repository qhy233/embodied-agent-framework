#!/usr/bin/env python3
"""从已有 Station 读取 RGB-D，返回 ``[x,y,z,dx,dy,dz]``。

``x,y,z`` 是 waist_yaw_link 下的箭羽最高点（米）；``dx,dy,dz`` 是
从红色箭羽指向黑色箭杆的三维单位向量。

面向天轶 2.0 Pro：头部 3 自由度，内外参与相机安装读 camera_calibration.json，
输出坐标系与项目其余部分（deproject.py、aim.py）统一为 waist_yaw_link。
"""

from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

import settings


CAMERA_NAME = "head"
OUTPUT_FRAME = "waist_yaw_link"
CAPTURE_TIMEOUT_S = 10.0
HEAD_DOF = 3
# 内参、图像尺寸与相机安装外参统一从标定文件读，重新标定后自动跟随
_CAMERA_MATRIX = np.asarray(settings.CAMERA["camera_matrix"], dtype=np.float64)
_T_MOUNT_CAMERA = np.asarray(settings.CAMERA["T_mount_camera"], dtype=np.float64)
REFERENCE_SIZE = tuple(int(value) for value in settings.CAMERA["image_size"])
REFERENCE_INTRINSICS = (
    float(_CAMERA_MATRIX[0, 0]),
    float(_CAMERA_MATRIX[1, 1]),
    float(_CAMERA_MATRIX[0, 2]),
    float(_CAMERA_MATRIX[1, 2]),
)


# 识别参数；直接放在文件顶部，方便上机调整。
MINIMUM_RED_PIXELS = 100              # 红色连通区域至少 100 像素
MAXIMUM_RED_CENTER_V_FRACTION = 0.65 # 只接受画面上方 65% 的红色区域
DARK_VALUE_MAXIMUM = 90              # 黑色箭杆的 HSV 亮度上限
SHAFT_CORRIDOR_HALF_WIDTH_PX = 10.0  # 箭杆搜索走廊左右各 10 像素
MAXIMUM_SHAFT_SEARCH_PX = 560.0      # 沿箭羽主轴最多搜索 560 像素
SHAFT_DEPTH_WINDOW_M = 0.08          # 箭杆与箭羽深度最多相差 8 厘米
LINE_INLIER_DISTANCE_M = 0.006       # 距三维直线 6 毫米内算内点
MINIMUM_SHAFT_POINTS = 30            # 至少需要 30 个真实箭杆深度点
TOP_RED_FRACTION = 0.001             # 用最高千分之一红色点估计最高点

# waist_yaw_link 下的最终结果安全门限。范围以一组确认正确的结果
# [0.424885, -0.056186, 0.601442, 0.099339, 0.059136, -0.993295]
# 为中心，位置保留约 10～12 cm 余量，方向允许偏离 15 度。
ARROW_POINT_MIN_M = np.array([0.32, -0.16, 0.48], dtype=np.float64)
ARROW_POINT_MAX_M = np.array([0.53, 0.05, 0.72], dtype=np.float64)
ARROW_EXPECTED_DIRECTION = np.array(
    [0.099339, 0.059136, -0.993295], dtype=np.float64
)
ARROW_DIRECTION_NORM_MIN = 0.98
ARROW_DIRECTION_NORM_MAX = 1.02
ARROW_MAX_DIRECTION_ERROR_DEG = 15.0
ARROW_MAX_DIRECTION_Z = -0.93
ARROW_FRAME_COUNT = 5
ARROW_MIN_CONSISTENT_FRAMES = 3
ARROW_FRAME_INTERVAL_S = 0.15
ARROW_POINT_CONSISTENCY_M = 0.04
ARROW_DIRECTION_CONSISTENCY_DEG = 8.0
ARROW_DEBUG_ROOT = Path.home() / "eai" / "lifted_arrow_interface"


def scaled_intrinsics(width: int, height: int) -> dict[str, float]:
    """按图像分辨率缩放 1280x720 标定内参。"""

    fx, fy, cx, cy = REFERENCE_INTRINSICS
    sx, sy = width / REFERENCE_SIZE[0], height / REFERENCE_SIZE[1]
    return {"fx": fx * sx, "fy": fy * sy, "cx": cx * sx, "cy": cy * sy}


def depth_to_meters(depth: np.ndarray) -> np.ndarray:
    values = np.asarray(depth)
    scale = 0.001 if values.dtype == np.uint16 or np.nanmax(values) > 20.0 else 1.0
    return values.astype(np.float32) * scale


def pixels_to_xyz(
    u: np.ndarray,
    v: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: dict[str, float],
) -> np.ndarray:
    x = (u.astype(np.float32) - intrinsics["cx"]) * depth_m / intrinsics["fx"]
    y = (v.astype(np.float32) - intrinsics["cy"]) * depth_m / intrinsics["fy"]
    return np.column_stack((x, y, depth_m)).astype(np.float32, copy=False)


def valid_depth(depth_m: np.ndarray) -> np.ndarray:
    return np.isfinite(depth_m) & (depth_m >= 0.15) & (depth_m <= 1.50)


def red_mask(color_bgr: np.ndarray) -> np.ndarray:
    """提取高饱和度红色箭羽并删除孤立噪声。"""

    hsv = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    mask = (
        ((hue <= 12) | (hue >= 168))
        & (saturation >= 90)
        & (value >= 60)
    ).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def _debug_depth_colormap(depth_m: np.ndarray) -> np.ndarray:
    valid = valid_depth(depth_m)
    normalized = np.zeros(depth_m.shape, dtype=np.uint8)
    normalized[valid] = np.clip(
        (1.50 - depth_m[valid]) / (1.50 - 0.15) * 255.0,
        0.0,
        255.0,
    ).astype(np.uint8)
    result = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    result[~valid] = 0
    return result


def _debug_project(
    point_camera: np.ndarray | None,
    intrinsics: dict[str, float] | None,
) -> tuple[int, int] | None:
    if point_camera is None or intrinsics is None:
        return None
    x, y, z = np.asarray(point_camera, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite([x, y, z])) or z <= 1e-6:
        return None
    return (
        int(round(intrinsics["fx"] * x / z + intrinsics["cx"])),
        int(round(intrinsics["fy"] * y / z + intrinsics["cy"])),
    )


def _save_debug_observation(
    output_dir: Path,
    status: str,
    *,
    reason: str | None,
    color_bgr: np.ndarray | None,
    depth_m: np.ndarray | None,
    mask: np.ndarray | None,
    intrinsics: dict[str, float] | None,
    point_camera: np.ndarray | None,
    direction_camera: np.ndarray | None,
    arrow_candidate: np.ndarray | None,
) -> None:
    """保存正式接口某一帧的同帧图像、六维结果和成功/拒绝原因。"""

    output_dir.mkdir(parents=True, exist_ok=True)
    succeeded = status == "ok"
    prefix = "success" if succeeded else "failure"
    report = {
        "status": status,
        "reason": reason,
        "frame": OUTPUT_FRAME,
        "arrow_candidate": (
            None
            if arrow_candidate is None
            else np.asarray(arrow_candidate, dtype=float).round(9).tolist()
        ),
    }
    (output_dir / f"{prefix}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if reason is not None:
        (output_dir / "failure_reason.txt").write_text(
            reason + "\n", encoding="utf-8"
        )
    if color_bgr is None:
        return

    cv2.imwrite(str(output_dir / "rgb_raw.jpg"), color_bgr)
    if mask is None:
        mask = red_mask(color_bgr)
    cv2.imwrite(str(output_dir / "red_mask.png"), mask.astype(np.uint8) * 255)
    if depth_m is not None:
        cv2.imwrite(
            str(output_dir / "depth_color.jpg"),
            _debug_depth_colormap(depth_m),
        )

    result = color_bgr.copy()
    overlay = result.copy()
    overlay[mask.astype(bool)] = (0, 255, 0)
    result = cv2.addWeighted(overlay, 0.35, result, 0.65, 0.0)
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(result, contours, -1, (0, 255, 0), 1)

    start = _debug_project(point_camera, intrinsics)
    end = None
    if point_camera is not None and direction_camera is not None:
        end = _debug_project(
            np.asarray(point_camera) + np.asarray(direction_camera) * 0.30,
            intrinsics,
        )
    if start is not None:
        cv2.circle(result, start, 9, (0, 255, 255), -1)
    if start is not None and end is not None:
        cv2.arrowedLine(result, start, end, (255, 0, 255), 4, tipLength=0.08)

    lines = [
        "ACCEPTED - see success.json"
        if succeeded
        else "REJECTED - see failure.json"
    ]
    if arrow_candidate is not None:
        values = np.asarray(arrow_candidate, dtype=float)
        lines.extend(
            [
                "point=" + ", ".join(f"{value:+.4f}" for value in values[:3]),
                "direction=" + ", ".join(f"{value:+.4f}" for value in values[3:]),
            ]
        )
    text_color = (0, 180, 0) if succeeded else (0, 0, 255)
    for index, text in enumerate(lines):
        y = 34 + index * 30
        cv2.putText(
            result, text, (17, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 4
        )
        cv2.putText(
            result, text, (17, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, text_color, 2
        )
    cv2.imwrite(str(output_dir / f"{prefix}_result.jpg"), result)


def select_red_feather(
    mask: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: dict[str, float],
    transform_waist_camera: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """选择具有有效深度且最高点位于允许工作空间内的红色连通区域。

    提供 ``transform_waist_camera`` 时，每个红色候选先计算三维最高点并转换到
    waist_yaw_link；越过最终 XYZ 安全门限的候选不会进入箭杆搜索。
    """

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    candidates = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < MINIMUM_RED_PIXELS:
            continue
        v, u = np.nonzero(labels == label)
        if float(np.median(v)) > mask.shape[0] * MAXIMUM_RED_CENTER_V_FRACTION:
            continue
        depth = depth_m[v, u]
        keep = valid_depth(depth)
        if np.count_nonzero(keep) < max(20, area // 10):
            continue
        xyz = pixels_to_xyz(u[keep], v[keep], depth[keep], intrinsics)
        if transform_waist_camera is not None:
            top_y = float(np.quantile(xyz[:, 1], TOP_RED_FRACTION))
            highest_point = np.median(xyz[xyz[:, 1] <= top_y], axis=0)
            point_waist = np.matmul(
                np.asarray(transform_waist_camera, dtype=np.float64),
                np.append(highest_point, 1.0),
            )[:3]
            if (
                not np.all(np.isfinite(point_waist))
                or np.any(point_waist < ARROW_POINT_MIN_M)
                or np.any(point_waist > ARROW_POINT_MAX_M)
            ):
                continue
        # 相机光学坐标系 +Y 向下，Y 越小表示位置越高。
        candidates.append((float(np.median(xyz[:, 1])), labels == label, v, u, xyz))
    if not candidates:
        workspace_text = (
            "且最高点位于允许腰坐标范围内"
            if transform_waist_camera is not None
            else ""
        )
        raise RuntimeError(
            f"未找到位于画面上方、具有有效深度{workspace_text}的红色箭羽"
        )
    _, component, v, u, xyz = min(candidates, key=lambda item: item[0])
    return component, v, u, xyz


def principal_axis_uv(v: np.ndarray, u: np.ndarray):
    """仅在二维图像中求红色箭羽的中心、长轴和两个端点。

    此处只需要确定“从哪个像素、沿哪个图像方向搜索箭杆”，所以使用 UV
    即可。深度 D 可能存在空洞和跳变，不参与箭羽二维主轴估计；找到候选
    箭杆像素后，再读取这些像素的 D 并转换成 XYZ 做三维直线拟合。
    """

    # OpenCV 坐标是 (u, v)：u 向右，v 向下。
    uv = np.column_stack((u, v)).astype(np.float64)
    center = np.mean(uv, axis=0)
    # SVD 第一主方向表示红色箭羽在图像中的长轴，但不区分正反方向。
    _, _, vh = np.linalg.svd(uv - center, full_matrices=False)
    axis = vh[0]
    projection = np.matmul(uv - center, axis)
    # 使用 2% 和 98% 分位点作为两端，避免孤立边缘像素拉偏端点。
    low = center + axis * np.percentile(projection, 2.0)
    high = center + axis * np.percentile(projection, 98.0)
    return center, low, high


def shaft_candidates(
    color_bgr: np.ndarray,
    depth_m: np.ndarray,
    red_component: np.ndarray,
    endpoint_uv: np.ndarray,
    direction_uv: np.ndarray,
    feather_depth: float,
):
    """从一个箭羽端点出发，在二维走廊中筛选具有可信深度的箭杆像素。

    ``endpoint_uv`` 和 ``direction_uv`` 只定义图像中的搜索起点和方向；
    ``depth_m`` 随后提供每个候选像素的 D。返回的 v、u 会在调用处与
    ``depth_m[v, u]`` 组成 UVD，再反投影成 XYZ，因此并未丢失深度信息。
    """

    height, width = depth_m.shape
    yy, xx = np.mgrid[0:height, 0:width]
    rel_u = xx - endpoint_uv[0]
    rel_v = yy - endpoint_uv[1]
    # along 是沿箭杆搜索方向的像素距离；perpendicular 是偏离中心线的距离。
    along = rel_u * direction_uv[0] + rel_v * direction_uv[1]
    perpendicular = np.abs(rel_u * direction_uv[1] - rel_v * direction_uv[0])
    value = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2HSV)[:, :, 2]
    # 候选点必须同时满足：颜色较黑、D 有效且接近箭羽、位于端点前方走廊内。
    selected = (
        (value <= DARK_VALUE_MAXIMUM)
        & valid_depth(depth_m)
        & (np.abs(depth_m - feather_depth) <= SHAFT_DEPTH_WINDOW_M)
        & ~red_component
        & (along >= 0.0)
        & (along <= MAXIMUM_SHAFT_SEARCH_PX)
        & (perpendicular <= SHAFT_CORRIDOR_HALF_WIDTH_PX)
    )
    v, u = np.nonzero(selected)
    selected_along = along[v, u]
    span = (
        0.0
        if selected_along.size < 2
        else float(np.percentile(selected_along, 98) - np.percentile(selected_along, 2))
    )
    score = span + 0.05 * math.sqrt(float(selected_along.size))
    return score, v, u


def find_shaft_pixels(
    color_bgr: np.ndarray,
    depth_m: np.ndarray,
    red_component: np.ndarray,
    red_v: np.ndarray,
    red_u: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """从箭羽两个端点分别搜索，采用黑色箭杆证据更强的一端。"""

    center, end_a, end_b = principal_axis_uv(red_v, red_u)
    feather_depth = float(np.median(depth_m[red_component & valid_depth(depth_m)]))
    options = []
    for endpoint in (end_a, end_b):
        direction = endpoint - center
        direction /= max(float(np.linalg.norm(direction)), 1e-9)
        score, shaft_v, shaft_u = shaft_candidates(
            color_bgr,
            depth_m,
            red_component,
            endpoint,
            direction,
            feather_depth,
        )
        options.append((score, shaft_v, shaft_u))
    _, shaft_v, shaft_u = max(options, key=lambda item: item[0])
    return shaft_v, shaft_u


def fit_line_ransac(
    points: np.ndarray,
    threshold_m: float,
    minimum_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    """从稀疏真实深度点中鲁棒拟合箭杆三维直线。"""

    if points.shape[0] < minimum_points:
        raise RuntimeError(f"真实箭杆深度点不足: {points.shape[0]}")
    rng = np.random.default_rng(20260813)
    best = None
    for _ in range(2500):
        a, b = points[rng.integers(0, points.shape[0], size=2)]
        direction = b - a
        length = float(np.linalg.norm(direction))
        if length < 0.05:
            continue
        direction /= length
        residual = np.linalg.norm(np.cross(points - a, direction), axis=1)
        inliers = residual <= threshold_m
        if np.count_nonzero(inliers) < minimum_points:
            continue
        projected = np.matmul(points[inliers] - a, direction)
        span = float(np.percentile(projected, 98) - np.percentile(projected, 2))
        score = np.count_nonzero(inliers) + 1000.0 * span
        if best is None or score > best[0]:
            best = (score, inliers)
    if best is None:
        raise RuntimeError("无法从真实深度点拟合箭杆直线")

    cloud = points[best[1]]
    origin = np.mean(cloud, axis=0)
    _, _, vh = np.linalg.svd(cloud - origin, full_matrices=False)
    direction = vh[0]
    residual = np.linalg.norm(np.cross(cloud - origin, direction), axis=1)
    cloud = cloud[residual <= threshold_m]
    origin = np.mean(cloud, axis=0)
    _, _, vh = np.linalg.svd(cloud - origin, full_matrices=False)
    direction = vh[0]
    return origin.astype(np.float32), direction.astype(np.float32)


def detect_lifted_arrow_axis(
    color_bgr: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: dict[str, float],
    transform_waist_camera: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """从一帧真实 RGB-D 输出相机系最高点和箭杆单位方向。"""

    color_bgr = np.asarray(color_bgr)
    depth_m = np.asarray(depth_m, dtype=np.float32)
    if color_bgr.ndim != 3 or color_bgr.shape[2] < 3:
        raise ValueError(f"彩色图形状错误: {color_bgr.shape}")
    if depth_m.shape != color_bgr.shape[:2]:
        raise ValueError(f"RGB-D 尺寸不一致: {color_bgr.shape[:2]} != {depth_m.shape}")

    component, red_v, red_u, red_xyz = select_red_feather(
        red_mask(color_bgr),
        depth_m,
        intrinsics,
        transform_waist_camera=transform_waist_camera,
    )
    shaft_v, shaft_u = find_shaft_pixels(
        color_bgr, depth_m, component, red_v, red_u
    )
    shaft_xyz = pixels_to_xyz(
        shaft_u, shaft_v, depth_m[shaft_v, shaft_u], intrinsics
    )
    # 到这里每个候选点都已由 (u, v, D) 反投影为真实三维 XYZ。
    _, direction = fit_line_ransac(
        shaft_xyz, LINE_INLIER_DISTANCE_M, MINIMUM_SHAFT_POINTS
    )
    red_center = np.median(red_xyz, axis=0)
    if float(np.dot(np.mean(shaft_xyz, axis=0) - red_center, direction)) < 0.0:
        direction = -direction
    direction /= np.linalg.norm(direction)

    # 最高点不是单个像素，而是最高千分之一有效红色三维点的中位数。
    top_y = float(np.quantile(red_xyz[:, 1], TOP_RED_FRACTION))
    highest_point = np.median(red_xyz[red_xyz[:, 1] <= top_y], axis=0)
    return highest_point.astype(np.float64), direction.astype(np.float64)


def read_rgbd_and_head(station: Any, timeout_s: float = CAPTURE_TIMEOUT_S):
    """从同一次 Station observation 获取 RGB、深度和头部反馈。"""

    from xrocs.utils.camera_utils import CameraUtils

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        observation = station.get_obs()
        color_data = observation.get("images", {}).get(CAMERA_NAME)
        depth_data = observation.get("depths", {}).get(CAMERA_NAME)
        head = np.asarray(observation.get("head_joints"), dtype=float).reshape(-1)
        if color_data is not None and depth_data is not None and head.size == HEAD_DOF:
            color_rgb = CameraUtils.decode_color_image(
                np.asarray(color_data, dtype=np.uint8), output_format="rgb"
            )
            depth = CameraUtils.decode_depth_image(np.asarray(depth_data))
            if color_rgb.shape[:2] == depth.shape and np.all(np.isfinite(head)):
                return color_rgb[:, :, :3].copy(), depth_to_meters(depth), head.copy()
        time.sleep(0.05)
    raise RuntimeError("等待同步头部 RGB-D 和关节反馈超时")


def waist_camera_transform(station: Any, head_joints: np.ndarray) -> np.ndarray:
    """计算 ``waist_yaw_link <- 头部相机`` 变换。
    """

    robot = station.get_robot_handle().get("robot")
    pin_kine = None if robot is None else getattr(robot, "pin_kine", None)
    if pin_kine is None:
        raise RuntimeError("Station 未启用机器人 Pinocchio 运动学")
    transform_waist_mount = np.asarray(
        pin_kine.get_head_pose(
            np.asarray(head_joints, dtype=float)
        ).get_affine_matrix_m_ndarray(),
        dtype=np.float64,
    )
    transform = np.matmul(transform_waist_mount, _T_MOUNT_CAMERA)
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        raise RuntimeError("Station 返回的相机变换无效")
    return transform


def transform_geometry(
    point_camera: np.ndarray,
    direction_camera: np.ndarray,
    transform_waist_camera: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """点使用旋转和平移，方向只使用旋转。"""

    transform = np.asarray(transform_waist_camera, dtype=np.float64)
    point = np.matmul(transform, np.append(point_camera, 1.0))[:3]
    direction = np.matmul(transform[:3, :3], np.asarray(direction_camera, dtype=np.float64))
    norm = float(np.linalg.norm(direction))
    if not np.isfinite(norm) or norm < 1e-9:
        raise RuntimeError("箭杆方向向量无效")
    return point, direction / norm


def validate_lifted_arrow_axis(arrow: np.ndarray) -> np.ndarray:
    """校验腰坐标系中的箭羽位置和箭杆方向，失败时拒绝返回结果。

    返回归一化后的 ``[x,y,z,dx,dy,dz]``，便于调用方始终收到单位方向。
    """

    result = np.asarray(arrow, dtype=np.float64).reshape(-1).copy()
    if result.size != 6 or not np.all(np.isfinite(result)):
        raise RuntimeError(f"箭识别结果格式或数值无效：shape={result.shape}")

    point = result[:3]
    if np.any(point < ARROW_POINT_MIN_M) or np.any(point > ARROW_POINT_MAX_M):
        raise RuntimeError(
            "箭羽位置超出允许范围："
            f"point={np.round(point, 6).tolist()}，"
            f"min={ARROW_POINT_MIN_M.tolist()}，max={ARROW_POINT_MAX_M.tolist()}"
        )

    direction = result[3:]
    norm = float(np.linalg.norm(direction))
    if not ARROW_DIRECTION_NORM_MIN <= norm <= ARROW_DIRECTION_NORM_MAX:
        raise RuntimeError(f"箭杆方向向量长度异常：norm={norm:.6f}")
    direction /= norm

    expected = ARROW_EXPECTED_DIRECTION / np.linalg.norm(ARROW_EXPECTED_DIRECTION)
    cosine = float(np.clip(np.dot(direction, expected), -1.0, 1.0))
    error_deg = float(np.degrees(np.arccos(cosine)))
    if error_deg > ARROW_MAX_DIRECTION_ERROR_DEG:
        raise RuntimeError(
            f"箭杆方向偏差过大：error={error_deg:.2f} deg，"
            f"direction={np.round(direction, 6).tolist()}"
        )
    if float(direction[2]) > ARROW_MAX_DIRECTION_Z:
        raise RuntimeError(
            f"箭杆没有明显指向腰坐标系负Z方向：dz={direction[2]:.6f}"
        )

    result[3:] = direction
    return result


def _get_lifted_arrow_axis_once(
    station: Any,
    timeout_s: float = CAPTURE_TIMEOUT_S,
    *,
    debug_dir: Path | None = None,
) -> np.ndarray:
    """读取并校验单帧举箭结果，供正式多帧接口内部调用。"""

    color_bgr = None
    depth_m = None
    mask = None
    intrinsics = None
    point_camera = None
    direction_camera = None
    arrow_candidate = None
    try:
        color_rgb, depth_m, head_joints = read_rgbd_and_head(station, timeout_s)
        color_bgr = cv2.cvtColor(color_rgb, cv2.COLOR_RGB2BGR)
        intrinsics = scaled_intrinsics(color_bgr.shape[1], color_bgr.shape[0])
        mask = red_mask(color_bgr)
        transform_waist_camera = waist_camera_transform(station, head_joints)
        point_camera, direction_camera = detect_lifted_arrow_axis(
            color_bgr,
            depth_m,
            intrinsics,
            transform_waist_camera=transform_waist_camera,
        )
        point_waist, direction_waist = transform_geometry(
            point_camera,
            direction_camera,
            transform_waist_camera,
        )
        arrow_candidate = np.concatenate((point_waist, direction_waist))
        result = validate_lifted_arrow_axis(arrow_candidate)
    except (RuntimeError, ValueError) as exc:
        if debug_dir is not None:
            try:
                _save_debug_observation(
                    debug_dir,
                    "rejected",
                    reason=str(exc),
                    color_bgr=color_bgr,
                    depth_m=depth_m,
                    mask=mask,
                    intrinsics=intrinsics,
                    point_camera=point_camera,
                    direction_camera=direction_camera,
                    arrow_candidate=arrow_candidate,
                )
            except (OSError, cv2.error) as save_exc:
                print(f"举箭失败帧保存失败：{save_exc}", flush=True)
        raise

    if debug_dir is not None:
        try:
            _save_debug_observation(
                debug_dir,
                "ok",
                reason=None,
                color_bgr=color_bgr,
                depth_m=depth_m,
                mask=mask,
                intrinsics=intrinsics,
                point_camera=point_camera,
                direction_camera=direction_camera,
                arrow_candidate=result,
            )
        except (OSError, cv2.error) as save_exc:
            print(f"举箭成功帧保存失败：{save_exc}", flush=True)
    return result


def _direction_error_deg(direction: np.ndarray, reference: np.ndarray) -> float:
    direction = np.asarray(direction, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    reference = reference / np.linalg.norm(reference)
    cosine = float(np.clip(np.dot(direction, reference), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _select_consistent_arrow_axis(
    observations: list[np.ndarray],
    *,
    required: int,
    point_consistency_m: float,
    direction_consistency_deg: float,
) -> np.ndarray:
    """从通过单帧门限的结果中选择至少 ``required`` 帧的一致簇中心帧。"""

    if len(observations) < required:
        raise RuntimeError(
            f"通过单帧门限的结果不足：{len(observations)} < {required}"
        )
    samples = np.asarray(observations, dtype=np.float64)
    best = None
    for center_index, center in enumerate(samples):
        point_errors = np.linalg.norm(samples[:, :3] - center[:3], axis=1)
        direction_errors = np.array(
            [
                _direction_error_deg(direction, center[3:])
                for direction in samples[:, 3:]
            ],
            dtype=np.float64,
        )
        members = (
            (point_errors <= point_consistency_m)
            & (direction_errors <= direction_consistency_deg)
        )
        member_indices = np.flatnonzero(members)
        normalized_error = float(
            np.sum(point_errors[members] / point_consistency_m)
            + np.sum(direction_errors[members] / direction_consistency_deg)
        )
        candidate = (member_indices.size, -normalized_error, center_index, member_indices)
        if best is None or candidate[:2] > best[:2]:
            best = candidate

    assert best is not None
    member_count, _, _, member_indices = best
    if member_count < required:
        raise RuntimeError(
            f"多帧结果没有形成一致簇：最大一致帧={member_count}，至少需要={required}，"
            f"位置阈值={point_consistency_m:.3f} m，"
            f"方向阈值={direction_consistency_deg:.2f} deg"
        )

    cluster = samples[member_indices]
    point_center = np.median(cluster[:, :3], axis=0)
    direction_center = np.mean(cluster[:, 3:], axis=0)
    direction_center /= np.linalg.norm(direction_center)
    point_errors = np.linalg.norm(cluster[:, :3] - point_center, axis=1)
    direction_errors = np.array(
        [
            _direction_error_deg(direction, direction_center)
            for direction in cluster[:, 3:]
        ],
        dtype=np.float64,
    )
    score = (
        point_errors / point_consistency_m
        + direction_errors / direction_consistency_deg
    )
    return cluster[int(np.argmin(score))].copy()


def get_lifted_arrow_axis(
    station: Any,
    timeout_s: float = CAPTURE_TIMEOUT_S,
    *,
    frame_count: int = ARROW_FRAME_COUNT,
    required: int = ARROW_MIN_CONSISTENT_FRAMES,
    interval_s: float = ARROW_FRAME_INTERVAL_S,
    point_consistency_m: float = ARROW_POINT_CONSISTENCY_M,
    direction_consistency_deg: float = ARROW_DIRECTION_CONSISTENCY_DEG,
    output_dir: Path | None = None,
    save_debug: bool = True,
) -> np.ndarray:
    """连续读取多帧并返回一致的腰部坐标系举箭结果。

    输出格式为 ``np.ndarray(shape=(6,), dtype=float64)``：
    ``[x, y, z, dx, dy, dz]``。

    - ``x, y, z``：红色箭羽最高点在 ``waist_yaw_link`` 下的位置，单位米。
    - ``dx, dy, dz``：从红色箭羽指向黑色箭杆的三维单位向量，无单位。

    默认连续读取 5 帧；每帧先执行候选工作空间过滤和最终安全门限，至少 3 帧
    还需满足位置相差不超过 4 cm、方向相差不超过 8 deg。返回一致簇中最接近
    中心的一帧真实结果。默认把 5 帧成功/失败图保存到
    ``~/eai/lifted_arrow_interface/时间戳``；可用 ``output_dir`` 指定目录，或用
    ``save_debug=False`` 关闭。Station 由任务主程序创建和关闭，本函数只读取状态。
    """

    if frame_count < 1 or required < 1 or required > frame_count:
        raise ValueError("必须满足 frame_count >= required >= 1")
    debug_root = None
    if save_debug:
        debug_root = Path(output_dir) if output_dir is not None else (
            ARROW_DEBUG_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        )
    observations: list[np.ndarray] = []
    failures: list[str] = []
    for index in range(frame_count):
        if index:
            time.sleep(interval_s)
        try:
            observations.append(
                _get_lifted_arrow_axis_once(
                    station,
                    timeout_s,
                    debug_dir=(
                        debug_root / f"frame_{index + 1:02d}"
                        if debug_root is not None
                        else None
                    ),
                )
            )
        except (RuntimeError, ValueError) as exc:
            failures.append(f"第 {index + 1} 帧：{exc}")

    try:
        result = _select_consistent_arrow_axis(
            observations,
            required=required,
            point_consistency_m=point_consistency_m,
            direction_consistency_deg=direction_consistency_deg,
        )
    except RuntimeError as exc:
        failure_text = "；".join(failures) if failures else "无单帧拒绝信息"
        final_error = RuntimeError(
            f"连续 {frame_count} 帧举箭识别失败：{exc}。{failure_text}"
        )
        if debug_root is not None:
            debug_root.mkdir(parents=True, exist_ok=True)
            (debug_root / "summary_failure.json").write_text(
                json.dumps(
                    {
                        "status": "rejected",
                        "reason": str(final_error),
                        "frame_count": frame_count,
                        "accepted_frames": len(observations),
                        "required_frames": required,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            print(f"举箭识别调试目录：{debug_root}", flush=True)
        raise final_error from exc

    if debug_root is not None:
        debug_root.mkdir(parents=True, exist_ok=True)
        (debug_root / "summary_success.json").write_text(
            json.dumps(
                {
                    "status": "ok",
                    "frame": OUTPUT_FRAME,
                    "frame_count": frame_count,
                    "accepted_frames": len(observations),
                    "required_frames": required,
                    "arrow": np.asarray(result, dtype=float).round(9).tolist(),
                    "single_frame_failures": failures,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"举箭识别调试目录：{debug_root}", flush=True)
    return result
