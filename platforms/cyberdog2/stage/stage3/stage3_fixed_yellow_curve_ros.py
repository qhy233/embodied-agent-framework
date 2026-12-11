#!/usr/bin/env python3
"""
Real-robot ROS2 runner for stage 3 yellow curve.

This version publishes Twist to the CyberDog namespace cmd_vel topic.  The
turning segments keep the geometric vx/wz ratio for a configurable center radius, but
stop by yaw angle instead of fixed time.
"""

import argparse
import math
import sys
import time


DEFAULT_NS = "/mi_desktop_48_b0_2d_7a_ff_fe"

CONFIG = {
    "center_radius_m": 1.00,
    "straight_length_m": 0.70,
    "default_speed_mps": 0.20,
    "rate_hz": 10.0,
    "stand_settle_s": 2.0,
    "stop_repeat": 6,
    "odom_wait_timeout_s": 4.0,
    "turn_target_deg": 86.0,
    "yaw_tolerance_deg": 3.0,
    "turn_timeout_margin_s": 2.0,
}


def wrap_to_pi(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def yaw_from_quaternion(q):
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class FixedYellowCurve:
    def __init__(self, args):
        import rclpy
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry
        from protocol.msg import MotionServoCmd
        from rclpy.node import Node

        self.rclpy = rclpy
        self.Twist = Twist
        self.MotionServoCmd = MotionServoCmd
        self.node = Node("stage3_fixed_yellow_curve_ros")
        self.ns = args.namespace.rstrip("/")
        self.cmd_pub = self.node.create_publisher(Twist, f"{self.ns}/cmd_vel", 10)
        self.servo_pub = self.node.create_publisher(MotionServoCmd, f"{self.ns}/motion_servo_cmd", 10)
        self.odom_sub = self.node.create_subscription(
            Odometry, f"{self.ns}/odom_out", self._on_odom, 10
        )
        self.rate_s = 1.0 / args.rate
        self.last_yaw = None
        self.last_odom_time = 0.0

    def _on_odom(self, msg):
        self.last_yaw = yaw_from_quaternion(msg.pose.pose.orientation)
        self.last_odom_time = time.monotonic()

    def get_logger(self):
        return self.node.get_logger()

    def destroy_node(self):
        self.node.destroy_node()

    def stand(self):
        msg = self.MotionServoCmd()
        msg.motion_id = 111
        msg.cmd_type = 0
        msg.cmd_source = 0
        msg.value = 0
        msg.vel_des = []
        msg.rpy_des = []
        msg.pos_des = []
        msg.acc_des = []
        msg.ctrl_point = []
        msg.foot_pose = []
        msg.step_height = []
        self.servo_pub.publish(msg)

    def publish_twist(self, vx, wz):
        msg = self.Twist()
        msg.linear.x = float(vx)
        msg.angular.z = float(wz)
        self.cmd_pub.publish(msg)

    def stop(self):
        for _ in range(CONFIG["stop_repeat"]):
            self.publish_twist(0.0, 0.0)
            self.rclpy.spin_once(self.node, timeout_sec=0.02)
            time.sleep(0.08)

    def wait_for_yaw(self, timeout_s):
        deadline = time.monotonic() + timeout_s
        while self.rclpy.ok() and time.monotonic() < deadline:
            self.rclpy.spin_once(self.node, timeout_sec=0.1)
            if self.last_yaw is not None and time.monotonic() - self.last_odom_time < 1.0:
                return self.last_yaw
        raise RuntimeError("no fresh yaw received from odom_out")

    def run_segment(self, name, vx, wz, duration):
        self.get_logger().info(
            "%s: vx=%.3f wz=%.3f duration=%.2fs" % (name, vx, wz, duration)
        )
        end_t = time.monotonic() + max(0.0, duration)
        while self.rclpy.ok() and time.monotonic() < end_t:
            self.publish_twist(vx, wz)
            self.rclpy.spin_once(self.node, timeout_sec=0.0)
            time.sleep(self.rate_s)

    def run_turn_to_yaw_delta(self, name, vx, wz, target_delta, tolerance, max_duration):
        start_yaw = self.wait_for_yaw(CONFIG["odom_wait_timeout_s"])
        self.get_logger().info(
            "%s: vx=%.3f wz=%.3f target_delta=%.1fdeg start_yaw=%.3f max=%.2fs"
            % (name, vx, wz, math.degrees(target_delta), start_yaw, max_duration)
        )
        started = time.monotonic()
        last_log = 0.0
        while self.rclpy.ok() and time.monotonic() - started < max_duration:
            self.publish_twist(vx, wz)
            self.rclpy.spin_once(self.node, timeout_sec=0.0)
            if self.last_yaw is not None:
                delta = wrap_to_pi(self.last_yaw - start_yaw)
                err = wrap_to_pi(target_delta - delta)
                now = time.monotonic()
                if now - last_log > 0.35:
                    self.get_logger().info(
                        "%s: delta=%.1fdeg target=%.1fdeg err=%.1fdeg"
                        % (name, math.degrees(delta), math.degrees(target_delta), math.degrees(err))
                    )
                    last_log = now
                if abs(err) <= tolerance:
                    self.get_logger().info(
                        "%s reached yaw delta %.1fdeg"
                        % (name, math.degrees(delta))
                    )
                    return True
            time.sleep(self.rate_s)
        self.get_logger().warn("%s timeout before yaw target, stopping turn" % name)
        return False


def sign_for(first_turn, segment_idx):
    first = 1.0 if first_turn == "left" else -1.0
    return first if segment_idx == 0 else -first


def build_plan(args):
    radius = args.center_radius
    arc_len = 0.5 * math.pi * radius
    arc_time = arc_len / args.speed * args.arc_scale
    straight_time = CONFIG["straight_length_m"] / args.speed * args.straight_scale
    wz_abs = args.speed / radius
    return radius, arc_time, straight_time, wz_abs, [
        ("arc1", args.speed, sign_for(args.first_turn, 0) * wz_abs, arc_time),
        ("straight", args.speed, 0.0, straight_time),
        ("arc2", args.speed, sign_for(args.first_turn, 1) * wz_abs, arc_time),
    ]


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Real CyberDog fixed stage3 yellow curve runner")
    parser.add_argument("--namespace", default=DEFAULT_NS)
    parser.add_argument("--speed", type=float, default=CONFIG["default_speed_mps"])
    parser.add_argument("--center-radius", type=float,
                        default=CONFIG["center_radius_m"],
                        help="center-line radius of both arcs in metres")
    parser.add_argument("--first-turn", choices=("left", "right"), default="right")
    parser.add_argument("--arc-scale", type=float, default=1.0)
    parser.add_argument("--straight-scale", type=float, default=1.0)
    parser.add_argument("--turn-target-deg", type=float, default=CONFIG["turn_target_deg"])
    parser.add_argument("--yaw-tolerance-deg", type=float, default=CONFIG["yaw_tolerance_deg"])
    parser.add_argument(
        "--fixed-time-turns",
        action="store_true",
        help="use old fixed-time turn segments instead of yaw-based turn stop",
    )
    parser.add_argument("--rate", type=float, default=CONFIG["rate_hz"])
    parser.add_argument("--no-stand", action="store_true", help="do not send recovery stand before moving")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.speed <= 0.02:
        raise SystemExit("--speed must be greater than 0.02")
    if not 0.60 <= args.center_radius <= 1.30:
        raise SystemExit("--center-radius must be in [0.60, 1.30]")
    if not 45.0 <= args.turn_target_deg <= 120.0:
        raise SystemExit("--turn-target-deg must be in [45, 120]")
    if args.rate <= 0:
        raise SystemExit("--rate must be positive")

    radius, arc_time, straight_time, wz_abs, plan = build_plan(args)
    print("[stage3-ros] center_radius={:.2f}m speed={:.2f}m/s".format(radius, args.speed))
    print("[stage3-ros] arc_time={:.2f}s straight_time={:.2f}s wz_abs={:.3f}rad/s".format(
        arc_time, straight_time, wz_abs
    ))
    print("[stage3-ros] turn_target={:.1f}deg yaw_tolerance={:.1f}deg mode={}".format(
        args.turn_target_deg,
        args.yaw_tolerance_deg,
        "fixed-time" if args.fixed_time_turns else "yaw-stop",
    ))
    for name, vx, wz, duration in plan:
        print("[stage3-ros] {}: vx={:.2f}, wz={:.3f}, duration={:.2f}s".format(
            name, vx, wz, duration
        ))
    if args.dry_run:
        return 0

    import rclpy

    rclpy.init()
    node = FixedYellowCurve(args)
    try:
        if not args.no_stand:
            node.get_logger().info("recovery stand")
            node.stand()
            rclpy.spin_once(node.node, timeout_sec=0.1)
            time.sleep(CONFIG["stand_settle_s"])

        tolerance = math.radians(args.yaw_tolerance_deg)
        for name, vx, wz, duration in plan:
            if name.startswith("arc") and not args.fixed_time_turns:
                direction = 1.0 if wz >= 0.0 else -1.0
                target_delta = direction * math.radians(args.turn_target_deg)
                max_duration = duration + CONFIG["turn_timeout_margin_s"]
                ok = node.run_turn_to_yaw_delta(name, vx, wz, target_delta, tolerance, max_duration)
                if not ok:
                    break
            else:
                node.run_segment(name, vx, wz, duration)

        node.get_logger().info("stop")
        node.stop()
        if not args.no_stand:
            node.stand()
            time.sleep(0.5)
        return 0
    except KeyboardInterrupt:
        node.get_logger().warn("interrupted, stopping")
        node.stop()
        return 130
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
