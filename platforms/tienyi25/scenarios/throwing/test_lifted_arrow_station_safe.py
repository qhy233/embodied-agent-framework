#!/usr/bin/env python3
"""安全测试举箭识别正式接口；只读相机和机器人状态，不移动机械臂。

本脚本只调用 ``lifted_arrow_station.get_lifted_arrow_axis``，不会绕过正式接口中的
位置、方向和数值校验。连续采集多帧后，还要求结果形成空间与方向一致簇。
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import time

import cv2
import numpy as np
from xrocs.core.config_loader import ConfigLoader
from xrocs.entity.station.TienYi2Pro.tienyi2_pro_ros2_station import (
    TienYi2ProRos2Station,
)
from xrocs.utils.path_manager import path_manager

from lifted_arrow_station import (
    OUTPUT_FRAME,
    detect_lifted_arrow_axis,
    read_rgbd_and_head,
    red_mask,
    scaled_intrinsics,
    transform_geometry,
    validate_lifted_arrow_axis,
    waist_camera_transform,
)


DEFAULT_ATTEMPTS = 5
DEFAULT_REQUIRED = 3
DEFAULT_POINT_CONSISTENCY_M = 0.04
DEFAULT_DIRECTION_CONSISTENCY_DEG = 8.0
DEFAULT_INTERVAL_S = 0.15


def _depth_colormap(depth_m: np.ndarray) -> np.ndarray:
    valid = np.isfinite(depth_m) & (depth_m >= 0.15) & (depth_m <= 1.50)
    normalized = np.zeros(depth_m.shape, dtype=np.uint8)
    normalized[valid] = np.clip(
        (1.50 - depth_m[valid]) / (1.50 - 0.15) * 255.0,
        0.0,
        255.0,
    ).astype(np.uint8)
    result = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    result[~valid] = 0
    return result


def _project(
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


def _save_observation(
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
    """仅供测试使用：保存成功或失败的同一帧及数值。"""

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

    result = color_bgr.copy()
    overlay = result.copy()
    overlay[mask.astype(bool)] = (0, 255, 0)
    result = cv2.addWeighted(overlay, 0.35, result, 0.65, 0.0)
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(result, contours, -1, (0, 255, 0), 1)

    start = _project(point_camera, intrinsics)
    end = None
    if point_camera is not None and direction_camera is not None:
        end = _project(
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
    for index, text in enumerate(lines):
        y = 34 + index * 30
        cv2.putText(result, text, (17, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 4)
        text_color = (0, 180, 0) if succeeded else (0, 0, 255)
        cv2.putText(result, text, (17, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, text_color, 2)
    cv2.imwrite(str(output_dir / f"{prefix}_result.jpg"), result)

    if depth_m is not None:
        cv2.imwrite(str(output_dir / "depth_color.jpg"), _depth_colormap(depth_m))


def _recognize_one_for_test(station, output_dir: Path | None) -> np.ndarray:
    """读取一帧并执行正式接口同款算法；测试时保存成功或失败结果。"""

    color_bgr = None
    depth_m = None
    mask = None
    intrinsics = None
    point_camera = None
    direction_camera = None
    arrow_candidate = None
    try:
        color_rgb, depth_m, head_joints = read_rgbd_and_head(station)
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
        if output_dir is not None:
            _save_observation(
                output_dir,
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
        return result
    except (RuntimeError, ValueError) as exc:
        if output_dir is not None:
            _save_observation(
                output_dir,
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
        raise


def _direction_error_deg(direction: np.ndarray, reference: np.ndarray) -> float:
    direction = direction / np.linalg.norm(direction)
    reference = reference / np.linalg.norm(reference)
    cosine = float(np.clip(np.dot(direction, reference), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def get_consistent_lifted_arrow_axis(
    station,
    *,
    attempts: int = DEFAULT_ATTEMPTS,
    required: int = DEFAULT_REQUIRED,
    point_consistency_m: float = DEFAULT_POINT_CONSISTENCY_M,
    direction_consistency_deg: float = DEFAULT_DIRECTION_CONSISTENCY_DEG,
    interval_s: float = DEFAULT_INTERVAL_S,
    failure_output_dir: Path | None = None,
) -> np.ndarray:
    """多次调用正式接口，返回一致簇中的真实一帧；没有共识则抛 RuntimeError。"""

    if attempts < 1 or required < 1 or required > attempts:
        raise ValueError("必须满足 attempts >= required >= 1")

    accepted: list[np.ndarray] = []
    rejected: list[str] = []
    for index in range(attempts):
        if index:
            time.sleep(interval_s)
        try:
            frame_dir = (
                Path(failure_output_dir) / f"frame_{index + 1:02d}"
                if failure_output_dir is not None
                else None
            )
            arrow = np.asarray(
                _recognize_one_for_test(station, frame_dir), dtype=np.float64
            )
            accepted.append(arrow)
            print(
                f"第 {index + 1}/{attempts} 帧通过正式门限："
                f"{np.round(arrow, 6).tolist()}",
                flush=True,
            )
        except RuntimeError as exc:
            message = str(exc)
            rejected.append(f"第 {index + 1} 帧：{message}")
            print(f"第 {index + 1}/{attempts} 帧拒绝：{message}", flush=True)

    if len(accepted) < required:
        details = "；".join(rejected) if rejected else "通过门限的帧数不足"
        raise RuntimeError(
            f"安全识别失败：仅 {len(accepted)}/{attempts} 帧通过门限，"
            f"至少需要 {required} 帧。{details}"
        )

    samples = np.asarray(accepted, dtype=np.float64)
    point_center = np.median(samples[:, :3], axis=0)
    direction_center = np.mean(samples[:, 3:], axis=0)
    direction_norm = float(np.linalg.norm(direction_center))
    if direction_norm < 1e-9:
        raise RuntimeError("安全识别失败：多帧方向无法形成共识")
    direction_center /= direction_norm

    point_errors = np.linalg.norm(samples[:, :3] - point_center, axis=1)
    direction_errors = np.array(
        [_direction_error_deg(value, direction_center) for value in samples[:, 3:]],
        dtype=np.float64,
    )
    consistent = (
        (point_errors <= point_consistency_m)
        & (direction_errors <= direction_consistency_deg)
    )
    consistent_indices = np.flatnonzero(consistent)
    if consistent_indices.size < required:
        raise RuntimeError(
            "安全识别失败：通过单帧门限的结果没有形成多帧共识；"
            f"一致帧={consistent_indices.size}/{len(accepted)}，"
            f"位置误差={np.round(point_errors, 4).tolist()} m，"
            f"方向误差={np.round(direction_errors, 2).tolist()} deg"
        )

    # 返回最接近一致簇中心的一帧真实结果，避免平均产生一个从未观测到的几何量。
    normalized_error = (
        point_errors[consistent_indices] / point_consistency_m
        + direction_errors[consistent_indices] / direction_consistency_deg
    )
    selected_index = int(consistent_indices[int(np.argmin(normalized_error))])
    selected = samples[selected_index].copy()
    print(
        f"多帧共识：{consistent_indices.size}/{len(accepted)} 帧一致，"
        f"选择通过帧中的第 {selected_index + 1} 帧",
        flush=True,
    )
    return selected


def _create_station() -> TienYi2ProRos2Station:
    config = ConfigLoader(path_manager.config_toml_path).get_config()
    return TienYi2ProRos2Station(
        robot_dict=config.get("robot", {}),
        camera_dict=config.get("camera", {}),
        hand_dict=config.get("hand", {}),
        force_sensor_dict=config.get("force_sensor", {}),
        control_rate_hz=config.get("basic", {}).get("control_rate_hz", 100),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempts", type=int, default=DEFAULT_ATTEMPTS)
    parser.add_argument("--required", type=int, default=DEFAULT_REQUIRED)
    parser.add_argument(
        "--point-consistency-m", type=float, default=DEFAULT_POINT_CONSISTENCY_M
    )
    parser.add_argument(
        "--direction-consistency-deg",
        type=float,
        default=DEFAULT_DIRECTION_CONSISTENCY_DEG,
    )
    parser.add_argument("--interval-s", type=float, default=DEFAULT_INTERVAL_S)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="失败图保存目录；默认 ~/eai/lifted_arrow_safe_tests/时间戳",
    )
    args = parser.parse_args()

    output_dir = args.output_dir or (
        Path.home()
        / "eai"
        / "lifted_arrow_safe_tests"
        / datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    station = _create_station()
    try:
        arrow = get_consistent_lifted_arrow_axis(
            station,
            attempts=args.attempts,
            required=args.required,
            point_consistency_m=args.point_consistency_m,
            direction_consistency_deg=args.direction_consistency_deg,
            interval_s=args.interval_s,
            failure_output_dir=output_dir,
        )
        print(
            f"SAFE_ARROW_AXIS {OUTPUT_FRAME} [x,y,z,dx,dy,dz] = "
            f"{np.round(arrow, 6).tolist()}",
            flush=True,
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "summary_success.json").write_text(
            json.dumps(
                {
                    "status": "ok",
                    "frame": OUTPUT_FRAME,
                    "arrow": np.asarray(arrow, dtype=float).round(9).tolist(),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"成功与失败结果图：{output_dir}", flush=True)
        return 0
    except RuntimeError as exc:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "summary_failure.json").write_text(
            json.dumps(
                {"status": "rejected", "reason": str(exc)},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"SAFE_ARROW_REJECTED: {exc}", flush=True)
        print(f"失败结果：{output_dir}", flush=True)
        return 2
    finally:
        station.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
