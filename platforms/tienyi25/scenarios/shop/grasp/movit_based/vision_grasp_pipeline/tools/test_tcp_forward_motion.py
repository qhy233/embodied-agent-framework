#!/usr/bin/env python3
"""左手 TCP 局部 -Z 物理前向的独立规划/运动验证入口。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BASE_USE_ROOT = ROOT.parent / "base_use"
for path in (ROOT, BASE_USE_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from agent.tcp_forward import build_linear_waypoints, forward_axis_in_waist  # noqa: E402
from grasp_pipeline import (  # noqa: E402
    get_moveit_tcp,
    plan_then_execute_waypoints,
)
from rule_based_moveit_station import RuleBasedStation  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("distance_cm", type=float, help="正数向前，负数后退")
    parser.add_argument("--execute", action="store_true", help="人工确认后真实执行")
    parser.add_argument("--speed", type=float, default=0.02)
    parser.add_argument("--acceleration", type=float, default=0.02)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--waypoint-step-m", type=float, default=0.005)
    args = parser.parse_args()
    if not 0.0 < args.speed <= 1.0 or not 0.0 < args.acceleration <= 1.0:
        parser.error("--speed和--acceleration必须在(0,1]范围内")
    if args.timeout <= 0.0 or args.waypoint_step_m <= 0.0:
        parser.error("--timeout和--waypoint-step-m必须大于0")
    if abs(args.distance_cm) > 10.0:
        parser.error("单次测试硬限制为±10cm")
    return args


def main() -> int:
    args = parse_args()
    if abs(args.distance_cm) < 1e-9:
        print("距离为0，无需规划。")
        return 0
    distance_m = args.distance_cm / 100.0

    with RuleBasedStation(
        "pose",
        speed=args.speed,
        acceleration=args.acceleration,
        timeout=args.timeout,
    ) as controller:
        current = get_moveit_tcp(controller, "left")
        forward = forward_axis_in_waist(current)
        if abs(float(forward[2])) > 0.30:
            raise RuntimeError(
                f"TCP前向在腰部Z轴分量{forward[2]:+.6f}超过0.30；拒绝规划"
            )
        displacement = forward * distance_m
        waypoints = build_linear_waypoints(
            current,
            displacement,
            args.waypoint_step_m,
        )
        print(f"current_tcp={current.tolist()}")
        print(f"tcp_local_minus_z_in_waist={forward.tolist()}")
        print(f"displacement_waist_m={displacement.tolist()}")
        print(f"waypoint_count={len(waypoints)}")

        if not args.execute:
            plan_then_execute_waypoints(
                controller,
                "left",
                waypoints,
                motion_id=101,
                label="左手TCP前向测试",
                execute=False,
            )
            print("[OK] 只规划完成；机械臂没有运动。")
            return 0

        confirm = input(
            "确认前方无障碍并核对方向后，输入全大写 EXECUTE: "
        ).strip()
        if confirm != "EXECUTE":
            print("[取消] 没有发送执行命令。")
            return 0
        _, final = plan_then_execute_waypoints(
            controller,
            "left",
            waypoints,
            motion_id=101,
            label="左手TCP前向测试",
            execute=True,
        )
        if final is None:
            raise RuntimeError("执行后没有读取到真实TCP")
        actual = final[:3] - current[:3]
        progress = float(actual @ forward)
        lateral = float(np.linalg.norm(actual - progress * forward))
        print(f"actual_displacement_m={actual.tolist()}")
        print(f"forward_progress_m={progress:+.6f}")
        print(f"lateral_error_m={lateral:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
