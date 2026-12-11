#!/usr/bin/env python3
"""可视化 lifted_arrow_station 的中间结果；只读相机，不移动机器人。"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from xrocs.core.config_loader import ConfigLoader
from xrocs.entity.station.TienYi2Pro.tienyi2_pro_ros2_station import (
    TienYi2ProRos2Station,
)
from xrocs.utils.path_manager import path_manager

from lifted_arrow_station import (
    LINE_INLIER_DISTANCE_M,
    MINIMUM_SHAFT_POINTS,
    OUTPUT_FRAME,
    detect_lifted_arrow_axis,
    find_shaft_pixels,
    fit_line_ransac,
    pixels_to_xyz,
    principal_axis_uv,
    read_rgbd_and_head,
    red_mask,
    scaled_intrinsics,
    select_red_feather,
    transform_geometry,
    waist_camera_transform,
)


def _project(point_xyz: np.ndarray, intrinsics: dict[str, float]) -> tuple[int, int] | None:
    """把相机系三维点投影为整数像素。"""
    x, y, z = (float(value) for value in point_xyz)
    if not np.isfinite([x, y, z]).all() or z <= 1e-6:
        return None
    u = intrinsics["fx"] * x / z + intrinsics["cx"]
    v = intrinsics["fy"] * y / z + intrinsics["cy"]
    return int(round(u)), int(round(v))


def _depth_colormap(depth_m: np.ndarray) -> np.ndarray:
    """把0.15～1.50m深度转换成便于查看的伪彩色图。"""
    valid = np.isfinite(depth_m) & (depth_m >= 0.15) & (depth_m <= 1.50)
    normalized = np.zeros(depth_m.shape, dtype=np.uint8)
    normalized[valid] = np.clip(
        (1.50 - depth_m[valid]) / (1.50 - 0.15) * 255.0,
        0.0,
        255.0,
    ).astype(np.uint8)
    colored = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    colored[~valid] = 0
    return colored


def _save_image(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"图像保存失败：{path}")


def _draw_result(
    color_bgr: np.ndarray,
    component: np.ndarray,
    red_v: np.ndarray,
    red_u: np.ndarray,
    shaft_v: np.ndarray,
    shaft_u: np.ndarray,
    shaft_inliers: np.ndarray,
    point_camera: np.ndarray,
    direction_camera: np.ndarray,
    point_waist: np.ndarray,
    direction_waist: np.ndarray,
    intrinsics: dict[str, float],
) -> np.ndarray:
    result = color_bgr.copy()

    # 绿色半透明区域：最终选中的红色箭羽连通域。
    overlay = result.copy()
    overlay[component] = (0, 255, 0)
    result = cv2.addWeighted(overlay, 0.30, result, 0.70, 0.0)
    contours, _ = cv2.findContours(
        component.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(result, contours, -1, (0, 255, 0), 2)

    # 蓝色：箭羽二维主轴及两个搜索端点。
    center, end_a, end_b = principal_axis_uv(red_v, red_u)
    center_px = tuple(np.rint(center).astype(int))
    end_a_px = tuple(np.rint(end_a).astype(int))
    end_b_px = tuple(np.rint(end_b).astype(int))
    cv2.line(result, end_a_px, end_b_px, (255, 80, 0), 2)
    cv2.circle(result, center_px, 5, (255, 80, 0), -1)
    cv2.circle(result, end_a_px, 6, (255, 80, 0), 2)
    cv2.circle(result, end_b_px, 6, (255, 80, 0), 2)

    # 暗青色：全部黑色箭杆候选；亮青色：三维RANSAC直线内点。
    result[shaft_v, shaft_u] = (180, 130, 0)
    result[shaft_v[shaft_inliers], shaft_u[shaft_inliers]] = (255, 255, 0)

    # 黄色点为箭羽最高点；紫色箭头表示最终“箭羽指向箭杆”的三维方向。
    top_px = _project(point_camera, intrinsics)
    direction_end_px = _project(point_camera + direction_camera * 0.30, intrinsics)
    if top_px is not None:
        cv2.circle(result, top_px, 9, (0, 255, 255), -1)
        cv2.circle(result, top_px, 12, (0, 0, 0), 2)
    if top_px is not None and direction_end_px is not None:
        cv2.arrowedLine(
            result,
            top_px,
            direction_end_px,
            (255, 0, 255),
            4,
            tipLength=0.08,
        )

    lines = [
        f"frame={OUTPUT_FRAME}",
        "point_m=" + ", ".join(f"{value:+.4f}" for value in point_waist),
        "direction=" + ", ".join(f"{value:+.4f}" for value in direction_waist),
        f"red_px={int(np.count_nonzero(component))}  shaft={shaft_u.size}  inliers={int(np.count_nonzero(shaft_inliers))}",
    ]
    for index, text in enumerate(lines):
        y = 30 + index * 28
        cv2.putText(result, text, (17, y + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
        cv2.putText(result, text, (17, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--show",
        action="store_true",
        help="保存后使用OpenCV窗口显示；SSH无图形界面时不要添加",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="指定输出目录；默认保存到 ~/eai/lifted_arrow_tests/时间戳",
    )
    args = parser.parse_args()

    output_dir = args.output_dir or (
        Path.home()
        / "eai"
        / "lifted_arrow_tests"
        / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    config = ConfigLoader(path_manager.config_toml_path).get_config()
    station = TienYi2ProRos2Station(
        robot_dict=config.get("robot", {}),
        camera_dict=config.get("camera", {}),
        hand_dict=config.get("hand", {}),
        force_sensor_dict=config.get("force_sensor", {}),
        control_rate_hz=config.get("basic", {}).get("control_rate_hz", 100),
    )

    try:
        input("本测试只读取头部RGB-D和关节状态，不移动机器人。确认画面中有举起的箭后按 Enter：")
        color_rgb, depth_m, head_joints = read_rgbd_and_head(station)
        color_bgr = cv2.cvtColor(color_rgb, cv2.COLOR_RGB2BGR)
        intrinsics = scaled_intrinsics(color_bgr.shape[1], color_bgr.shape[0])

        mask = red_mask(color_bgr)
        component, red_v, red_u, red_xyz = select_red_feather(
            mask, depth_m, intrinsics
        )
        shaft_v, shaft_u = find_shaft_pixels(
            color_bgr, depth_m, component, red_v, red_u
        )
        shaft_xyz = pixels_to_xyz(
            shaft_u, shaft_v, depth_m[shaft_v, shaft_u], intrinsics
        )
        line_origin, _ = fit_line_ransac(
            shaft_xyz, LINE_INLIER_DISTANCE_M, MINIMUM_SHAFT_POINTS
        )

        # 权威数值仍由正式识别接口计算，调试绘图不改变算法输出。
        point_camera, direction_camera = detect_lifted_arrow_axis(
            color_bgr, depth_m, intrinsics
        )
        residual = np.linalg.norm(
            np.cross(shaft_xyz - line_origin, direction_camera), axis=1
        )
        shaft_inliers = residual <= LINE_INLIER_DISTANCE_M

        point_waist, direction_waist = transform_geometry(
            point_camera,
            direction_camera,
            waist_camera_transform(station, head_joints),
        )
        result = _draw_result(
            color_bgr,
            component,
            red_v,
            red_u,
            shaft_v,
            shaft_u,
            shaft_inliers,
            point_camera,
            direction_camera,
            point_waist,
            direction_waist,
            intrinsics,
        )

        _save_image(output_dir / "rgb_raw.jpg", color_bgr)
        _save_image(output_dir / "red_mask.png", mask * 255)
        _save_image(output_dir / "red_selected.png", component.astype(np.uint8) * 255)
        _save_image(output_dir / "depth_color.jpg", _depth_colormap(depth_m))
        _save_image(output_dir / "result.jpg", result)

        arrow = np.concatenate((point_waist, direction_waist))
        print(
            f"ARROW_AXIS {OUTPUT_FRAME} [x,y,z,dx,dy,dz] = "
            f"{np.round(arrow, 6).tolist()}",
            flush=True,
        )
        print(f"结果图：{output_dir / 'result.jpg'}", flush=True)
        print(f"全部调试图：{output_dir}", flush=True)

        if args.show:
            cv2.imshow("lifted arrow result", result)
            cv2.imshow("red mask", mask * 255)
            cv2.imshow("depth", _depth_colormap(depth_m))
            print("按任意键关闭图像窗口", flush=True)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    finally:
        station.shutdown()


if __name__ == "__main__":
    main()
