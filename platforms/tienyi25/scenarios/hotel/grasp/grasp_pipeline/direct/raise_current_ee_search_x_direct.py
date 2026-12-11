#!/usr/bin/env python3
"""Raise the current end-effector Z by 10 cm while searching a reachable X."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import sys
from typing import Sequence


VARIANT_ROOT = Path(__file__).resolve().parent
PIPELINE_ROOT = VARIANT_ROOT.parent
GRASP_ROOT = PIPELINE_ROOT.parent
AGENT_ROOT = GRASP_ROOT.parent
DIRECT_ROOT = GRASP_ROOT / "controllers" / "direct_based"
for path in (AGENT_ROOT, DIRECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from direct_station import DirectStation  # noqa: E402


DEFAULT_DIRECT_CONFIG = DIRECT_ROOT / "configuration.toml"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hand", choices=("left", "right"), required=True)
    parser.add_argument("--z-offset-m", type=float, default=0.10)
    parser.add_argument(
        "--x-min",
        type=float,
        help="search lower bound; default current TCP X minus --x-range-m",
    )
    parser.add_argument(
        "--x-max",
        type=float,
        help="search upper bound; default current TCP X plus --x-range-m",
    )
    parser.add_argument("--x-range-m", type=float, default=0.20)
    parser.add_argument("--x-step-m", type=float, default=0.02)
    parser.add_argument("--config", type=Path, default=DEFAULT_DIRECT_CONFIG)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if not math.isfinite(args.z_offset_m):
        parser.error("--z-offset-m must be finite")
    if args.x_min is not None and not math.isfinite(args.x_min):
        parser.error("--x-min must be finite")
    if args.x_max is not None and not math.isfinite(args.x_max):
        parser.error("--x-max must be finite")
    if not math.isfinite(args.x_step_m) or args.x_step_m <= 0.0:
        parser.error("--x-step-m must be positive and finite")
    if not math.isfinite(args.x_range_m) or args.x_range_m < 0.0:
        parser.error("--x-range-m must be non-negative and finite")
    if args.timeout <= 0.0:
        parser.error("--timeout must be positive")
    if args.x_min is not None and args.x_max is not None and args.x_min > args.x_max:
        parser.error("--x-min must not exceed --x-max")
    return args


def x_search_values(start_x: float, x_min: float, x_max: float, step_m: float) -> list[float]:
    """Return unique X values ordered from start X outward across the range."""
    if x_min > x_max or step_m <= 0.0:
        raise ValueError("invalid X search range or step")
    start = min(max(float(start_x), float(x_min)), float(x_max))
    values = [start]
    count = int(math.ceil((x_max - x_min) / step_m))
    for index in range(1, count + 1):
        for candidate in (start + index * step_m, start - index * step_m):
            if x_min - 1e-9 <= candidate <= x_max + 1e-9:
                values.append(min(max(candidate, x_min), x_max))
    values.extend((x_min, x_max))
    unique: list[float] = []
    for value in values:
        if not any(abs(value - old) < 1e-9 for old in unique):
            unique.append(float(value))
    return unique


def build_target(current_pose: Sequence[float], x: float, y: float, z: float) -> list[float]:
    """Build a waist-frame TCP pose using the current hand orientation."""
    pose = [float(value) for value in current_pose]
    if len(pose) != 7:
        raise ValueError("current_pose must contain xyz + quaternion")
    target = [float(x), float(y), float(z), *pose[3:]]
    if not all(math.isfinite(value) for value in target):
        raise ValueError("target pose must be finite")
    return target


def main(
    argv: list[str] | None = None,
    *,
    station: DirectStation | None = None,
) -> int:
    args = parse_args(argv)
    config = args.config.expanduser().resolve()
    context = (
        nullcontext(station)
        if station is not None
        else DirectStation(
            "pose",
            timeout=args.timeout,
            config_path=config,
        )
    )
    with context as controller:
        current_pose = [
            float(value) for value in controller.get_end_effector_poses()[args.hand]
        ]
        x_min = (
            float(args.x_min)
            if args.x_min is not None
            else current_pose[0] - args.x_range_m
        )
        x_max = (
            float(args.x_max)
            if args.x_max is not None
            else current_pose[0] + args.x_range_m
        )
        target_y = float(current_pose[1])
        target_z = float(current_pose[2] + args.z_offset_m)
        attempts: list[dict[str, object]] = []
        selected: list[float] | None = None
        for index, x in enumerate(
            x_search_values(current_pose[0], x_min, x_max, args.x_step_m), 1
        ):
            target = build_target(current_pose, x, target_y, target_z)
            reachable = controller.check_tcp_reachability(args.hand, target)
            attempts.append({"index": index, "x": x, "reachable": reachable})
            print(
                f"X candidate {index}: x={x:.4f}m reachable={reachable}",
                flush=True,
            )
            if reachable:
                selected = target
                break

        summary = {
            "status": "reachable" if selected is not None else "unreachable",
            "mode": "execute" if args.execute else "check_only",
            "hand": args.hand,
            "current_tcp_pose": current_pose,
            "z_offset_m": args.z_offset_m,
            "target_y": target_y,
            "target_z": target_z,
            "x_range": [x_min, x_max],
            "x_step_m": args.x_step_m,
            "attempts": attempts,
            "selected_target_pose": selected,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if selected is None:
            return 2
        if not args.execute:
            print("Reachable X found; no motion command was sent.")
            return 0
        if not controller.move_tcp(args.hand, selected, check_reachability=False):
            raise RuntimeError("Direct motion to searched target failed")
        print("Direct motion completed.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
