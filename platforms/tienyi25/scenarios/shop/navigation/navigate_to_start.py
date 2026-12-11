#!/usr/bin/env python3
"""Validate the current SLAM map and optionally navigate to a recorded start."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping

from agent.navigation.data.motion_log import map_pose_from_response
from agent.navigation.knewbot_chassis_controller_http import (
    KnewbotChassisController,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_POINTS = ROOT / "scenes" /"shop" / "scene_shop.points.json"


def map_name(response: Mapping[str, Any]) -> str:
    """Return the map name from a chassis or recorded-map response."""
    for key in ("map_name", "name"):
        value = response.get(key)
        if value:
            return str(value)
    raise ValueError(f"地图响应中没有 map_name/name：{response!r}")


def load_target(points_file: Path, point_name: str) -> tuple[str, dict[str, float]]:
    """Load the recorded map name and one absolute SLAM pose."""
    document = json.loads(points_file.read_text(encoding="utf-8"))
    if not isinstance(document, Mapping):
        raise ValueError("points 文件根节点必须是对象")

    recorded_map = document.get("current_map_response")
    if not isinstance(recorded_map, Mapping):
        raise ValueError("points 文件没有有效的 current_map_response")

    points = document.get("points")
    if not isinstance(points, Mapping) or point_name not in points:
        raise ValueError(f"points 文件中没有点位 {point_name!r}")
    point = points[point_name]
    if not isinstance(point, Mapping) or not isinstance(
        point.get("slam_pose"), Mapping
    ):
        raise ValueError(f"点位 {point_name!r} 没有有效的 slam_pose")

    pose = point["slam_pose"]
    try:
        target = {
            "x_m": float(pose["x_m"]),
            "y_m": float(pose["y_m"]),
            "yaw_rad": float(pose["yaw_rad"]),
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"点位 {point_name!r} 的 slam_pose 不完整") from exc
    if not all(math.isfinite(value) for value in target.values()):
        raise ValueError(f"点位 {point_name!r} 的 slam_pose 包含无效数值")
    return map_name(recorded_map), target


def angle_error(actual: float, target: float) -> float:
    return abs((actual - target + math.pi) % (2 * math.pi) - math.pi)


def navigate(
    points_file: Path,
    point_name: str,
    *,
    host: str,
    port: int,
    nav_timeout: float,
) -> dict[str, float]:
    """Validate the live map, move to a recorded point, and return final errors."""
    recorded_map, target = load_target(points_file, point_name)
    controller = KnewbotChassisController(
        {
            "host": host,
            "rest_port": port,
            "nav_timeout": nav_timeout,
        }
    )
    try:
        if not controller.is_healthy():
            raise RuntimeError("底盘健康检查失败")
        if not controller.is_localized():
            raise RuntimeError("底盘尚未完成定位")

        current_map = map_name(controller.get_current_map())
        if current_map != recorded_map:
            raise RuntimeError(
                "当前 SLAM 地图与点位记录不一致：\n"
                f"  当前：{current_map}\n"
                f"  记录：{recorded_map}"
            )

        controller.move_to(
            target["x_m"],
            target["y_m"],
            target["yaw_rad"],
            flags=1,
            wait=True,
        )
        actual = map_pose_from_response(controller.get_pose())
        return {
            "position_error_m": math.hypot(
                actual["x_m"] - target["x_m"],
                actual["y_m"] - target["y_m"],
            ),
            "yaw_error_deg": math.degrees(
                angle_error(actual["yaw_rad"], target["yaw_rad"])
            ),
        }
    finally:
        controller.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "points_file",
        nargs="?",
        type=Path,
        default=DEFAULT_POINTS,
        help="包含原始 SLAM pose 的 *.points.json",
    )
    parser.add_argument("--point", default="start_point")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9090)
    parser.add_argument("--nav-timeout", type=float, default=300.0)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="校验当前地图并发送绝对 SLAM 导航命令",
    )
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port 必须处于 1～65535")
    if args.nav_timeout <= 0:
        parser.error("--nav-timeout 必须大于 0")
    return args


def main() -> int:
    args = parse_args()
    points_file = args.points_file.expanduser().resolve()
    try:
        recorded_map, target = load_target(points_file, args.point)
        print(f"points 文件：{points_file}")
        print(f"记录地图：{recorded_map}")
        print(f"目标点：{args.point}")
        print(
            "绝对 SLAM pose："
            f"x={target['x_m']:.6f} m, "
            f"y={target['y_m']:.6f} m, "
            f"yaw={math.degrees(target['yaw_rad']):.3f}°"
        )
        if not args.execute:
            print("dry-run only; add --execute to validate the live map and navigate")
            return 0

        errors = navigate(
            points_file,
            args.point,
            host=args.host,
            port=args.port,
            nav_timeout=args.nav_timeout,
        )
        print(f"已到达：{args.point}")
        print(f"位置误差：{errors['position_error_m']:.3f} m")
        print(f"角度误差：{errors['yaw_error_deg']:.2f}°")
        return 0
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"导航失败：{exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
