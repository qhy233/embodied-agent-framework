#!/usr/bin/env python3
"""Detect passage under a height bar using CyberDog side lidar returns."""

import argparse
import math
import statistics
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import LaserScan


DEFAULT_TOPIC = "/mi_desktop_48_b0_2d_7a_ff_fe/scan"


def valid_range(message, distance):
    return (math.isfinite(distance) and
            message.range_min <= distance <= message.range_max)


def angle_delta_degrees(angle, center):
    return math.degrees(math.atan2(
        math.sin(angle - math.radians(center)),
        math.cos(angle - math.radians(center))))


def side_result(message, center_deg, half_width_deg, threshold,
                min_close_points):
    """Find a consecutive close-return run in one side-angle window."""
    sample_count = 0
    valid_count = 0
    close_count = 0
    runs = []
    current_run = []

    for index, distance in enumerate(message.ranges):
        angle = message.angle_min + index * message.angle_increment
        if abs(angle_delta_degrees(angle, center_deg)) > half_width_deg:
            continue
        sample_count += 1
        if valid_range(message, distance):
            valid_count += 1
        if valid_range(message, distance) and distance <= threshold:
            close_count += 1
            current_run.append(distance)
        elif current_run:
            runs.append(current_run)
            current_run = []
    if current_run:
        runs.append(current_run)

    qualifying = [run for run in runs if len(run) >= min_close_points]
    best_run = min(qualifying, key=lambda run: statistics.median(run)) \
        if qualifying else None
    return {
        "detected": best_run is not None,
        "distance": statistics.median(best_run) if best_run else None,
        "run_points": len(best_run) if best_run else 0,
        "close_points": close_count,
        "valid_points": valid_count,
        "sample_points": sample_count,
    }


def format_side(name, result):
    distance = "no-target" if result["distance"] is None else \
        "%.3fm" % result["distance"]
    return "%s=%s run=%d close=%d valid=%d/%d" % (
        name, distance, result["run_points"], result["close_points"],
        result["valid_points"], result["sample_points"])


class SideLidarDetector(Node):
    def __init__(self, topic):
        super().__init__("side_lidar_height_bar_detector")
        self.latest = None
        self.scan_number = 0
        qos = QoSProfile(depth=10)
        qos.reliability = QoSReliabilityPolicy.RELIABLE
        qos.durability = QoSDurabilityPolicy.VOLATILE
        self.subscription = self.create_subscription(
            LaserScan, topic, self.on_scan, qos)

    def on_scan(self, message):
        self.latest = message
        self.scan_number += 1


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Detect a height-bar passage from left and right lidar")
    parser.add_argument("--topic", default=DEFAULT_TOPIC)
    parser.add_argument("--left-angle", type=float, default=90.0)
    parser.add_argument("--right-angle", type=float, default=-90.0)
    parser.add_argument("--half-width", type=float, default=5.0,
                        help="half-width of each side window in degrees")
    parser.add_argument("--distance", type=float, default=0.50,
                        help="maximum side distance in meters")
    parser.add_argument("--min-close-points", type=int, default=3,
                        help="required consecutive close samples per side")
    parser.add_argument("--confirm-scans", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=8.0)
    parser.add_argument("--report-rate", type=float, default=5.0)
    parser.add_argument("--exit-on-detect", action="store_true")
    return parser.parse_args(argv)


def validate_args(args):
    if not 0.0 < args.half_width <= 90.0:
        raise SystemExit("--half-width must be in (0, 90]")
    if args.distance <= 0.0:
        raise SystemExit("--distance must be positive")
    if args.min_close_points <= 0 or args.confirm_scans <= 0:
        raise SystemExit("point and scan counts must be positive")
    if args.timeout <= 0.0 or args.report_rate <= 0.0:
        raise SystemExit("timeout and report rate must be positive")


def run(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    validate_args(args)
    rclpy.init()
    node = SideLidarDetector(args.topic)
    consecutive = 0
    confirmed = False
    last_scan_number = -1
    last_report = 0.0
    try:
        print("[side-lidar] waiting for %s" % args.topic, flush=True)
        deadline = time.monotonic() + args.timeout
        while rclpy.ok() and node.latest is None:
            rclpy.spin_once(node, timeout_sec=0.1)
            if time.monotonic() >= deadline:
                raise RuntimeError("no LaserScan received")

        message = node.latest
        print("[side-lidar] connected angle=[%.1f, %.1f]deg points=%d" % (
            math.degrees(message.angle_min), math.degrees(message.angle_max),
            len(message.ranges)), flush=True)
        print("[side-lidar] left=%+.1fdeg right=%+.1fdeg window=+/-%.1fdeg "
              "distance<=%.2fm confirm=%d scans" % (
                  args.left_angle, args.right_angle, args.half_width,
                  args.distance, args.confirm_scans), flush=True)

        report_period = 1.0 / args.report_rate
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            if node.scan_number == last_scan_number:
                continue
            last_scan_number = node.scan_number
            message = node.latest
            left = side_result(
                message, args.left_angle, args.half_width, args.distance,
                args.min_close_points)
            right = side_result(
                message, args.right_angle, args.half_width, args.distance,
                args.min_close_points)
            both_close = left["detected"] and right["detected"]
            consecutive = consecutive + 1 if both_close else 0
            confirmed = consecutive >= args.confirm_scans

            now = time.monotonic()
            if confirmed or now - last_report >= report_period:
                print("[side-lidar] passing=%s consecutive=%d/%d %s %s" % (
                    confirmed, consecutive, args.confirm_scans,
                    format_side("left", left), format_side("right", right)),
                    flush=True)
                last_report = now

            if confirmed and args.exit_on_detect:
                print("[side-lidar] PASSING_HEIGHT_BAR", flush=True)
                return 0
    except KeyboardInterrupt:
        print("\n[side-lidar] interrupted", flush=True)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if confirmed else 1


if __name__ == "__main__":
    raise SystemExit(run())
