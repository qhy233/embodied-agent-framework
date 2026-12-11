#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第二关真机版控制脚本。

运行位置：机器狗 NX 板

  source /etc/mi/ros2_env.conf
  cd /home/mi/codex_work/stage2
  python3 second1_ros.py

这个版本把原 second1.py 的 LCM 仿真控制改为真机 ROS2 控制：
  - /motion_servo_cmd: recovery stand
  - /cmd_vel: 前进、转向、停止
  - /image: RGB 图像识别橙色目标
  - /scan: 雷达估计前方距离
  - /odom_out: 读取 yaw 回正
"""

import argparse
import math
import sys
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from protocol.msg import MotionServoCmd
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan


DEFAULT_NS = "/mi_desktop_48_b0_2d_7a_ff_fe"


def wrap_to_pi(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def yaw_from_quaternion(q):
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def find_contours(mask):
    result = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return result[0] if len(result) == 2 else result[1]


class Stage2RealRobot(Node):
    def __init__(self, args):
        super().__init__("stage2_second1_real_robot")
        self.args = args
        self.ns = args.namespace.rstrip("/")
        self.bridge = CvBridge()

        self.cmd_pub = self.create_publisher(Twist, f"{self.ns}/cmd_vel", 10)
        self.servo_pub = self.create_publisher(MotionServoCmd, f"{self.ns}/motion_servo_cmd", 10)
        self.create_subscription(Image, args.image_topic, self.image_callback, qos_profile_sensor_data)
        self.create_subscription(LaserScan, args.scan_topic, self.scan_callback, qos_profile_sensor_data)
        self.create_subscription(Odometry, args.odom_topic, self.odom_callback, 10)
        self.timer = self.create_timer(1.0 / args.rate, self.decision_loop)

        self.state = "WAIT_SENSORS"
        self.bump_count = 0
        self.front_distance = 10.0
        self.current_yaw = None
        self.last_image_time = 0.0
        self.last_scan_time = 0.0
        self.last_odom_time = 0.0
        self.action_start_time = 0.0
        self.charging_duration_s = 0.0
        self.turn_duration_s = math.radians(args.offset_turn_deg) / max(0.01, args.search_wz)
        self.is_finished = False

        self.get_logger().info("stage2 real robot ready")
        self.get_logger().info("image=%s scan=%s odom=%s" % (
            args.image_topic,
            args.scan_topic,
            args.odom_topic,
        ))

    def stand(self):
        msg = MotionServoCmd()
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

    def cmd_vel(self, vx=0.0, vy=0.0, wz=0.0):
        msg = Twist()
        msg.linear.x = float(vx)
        msg.linear.y = float(vy)
        msg.angular.z = float(wz)
        self.cmd_pub.publish(msg)

    def stop(self, repeats=4):
        for _ in range(repeats):
            self.cmd_vel()
            rclpy.spin_once(self, timeout_sec=0.02)
            time.sleep(0.06)

    def odom_callback(self, msg):
        self.current_yaw = yaw_from_quaternion(msg.pose.pose.orientation)
        self.last_odom_time = time.monotonic()

    def scan_callback(self, msg):
        now = time.monotonic()
        self.last_scan_time = now
        if not msg.ranges:
            return

        min_angle = math.radians(self.args.scan_min_deg)
        max_angle = math.radians(self.args.scan_max_deg)
        valid = []
        for i, r in enumerate(msg.ranges):
            if not (self.args.min_range_m < r < self.args.max_range_m and math.isfinite(r)):
                continue
            angle = msg.angle_min + i * msg.angle_increment
            if min_angle <= angle <= max_angle:
                valid.append(r)
        if valid:
            self.front_distance = min(valid)

    def image_callback(self, msg):
        self.last_image_time = time.monotonic()
        if self.state != "SEARCHING":
            return

        try:
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as exc:
            self.get_logger().warn("image convert failed: %s" % exc)
            return

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lower1 = np.array([0, self.args.orange_s_min, self.args.orange_v_min])
        upper1 = np.array([22, 255, 255])
        lower2 = np.array([170, self.args.orange_s_min, self.args.orange_v_min])
        upper2 = np.array([179, 255, 255])
        mask = cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)
        mask = cv2.medianBlur(mask, 5)

        contours = find_contours(mask)
        if not contours:
            return

        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        if area < self.args.min_orange_area:
            return

        (cx, _), _ = cv2.minEnclosingCircle(largest)
        width = image.shape[1]
        center_left = width * (0.5 - self.args.center_ratio / 2.0)
        center_right = width * (0.5 + self.args.center_ratio / 2.0)
        if not (center_left <= cx <= center_right):
            return

        if self.front_distance >= self.args.max_target_distance:
            return
        if self.front_distance < self.args.too_close_distance:
            self.get_logger().info("target too close %.2fm, keep searching" % self.front_distance)
            return

        # 四次目标使用同一规则：雷达距离加 0.20 m 穿过目标。
        target_dist = self.front_distance + self.args.charge_extra_m
        self.charging_duration_s = target_dist / max(0.01, self.args.charge_vx)
        self.action_start_time = time.monotonic()
        self.state = "OFFSET_TURN"
        self.stop()
        self.get_logger().info(
            "target locked: bump=%d range=%.2fm charge=%.2fm duration=%.2fs"
            % (self.bump_count + 1, self.front_distance, target_dist, self.charging_duration_s)
        )

    def search_turn_direction(self):
        return -1.0 if self.bump_count in (0, 2) else 1.0

    def sensors_ready(self):
        now = time.monotonic()
        image_ok = now - self.last_image_time < self.args.sensor_timeout_s
        scan_ok = now - self.last_scan_time < self.args.sensor_timeout_s
        odom_ok = self.current_yaw is not None and now - self.last_odom_time < self.args.sensor_timeout_s
        return image_ok and scan_ok and odom_ok

    def decision_loop(self):
        now = time.monotonic()

        if self.state == "WAIT_SENSORS":
            if self.sensors_ready():
                self.get_logger().info("sensors ready, start fixed route")
                if self.args.skip_fixed_route:
                    self.action_start_time = now
                    self.state = "SEARCHING"
                else:
                    self.action_start_time = now
                    self.state = "FIXED_STAND_1"
            else:
                self.cmd_vel()
            return

        if self.state == "FIXED_STAND_1":
            self.stand()
            if now - self.action_start_time >= self.args.initial_stand_s:
                self.action_start_time = now
                self.state = "FIXED_FORWARD_1"
                self.get_logger().info("fixed route: forward 1")
            return

        if self.state == "FIXED_FORWARD_1":
            if now - self.action_start_time <= self.args.fixed_forward1_s:
                self.cmd_vel(self.args.fixed_forward1_vx, 0.0, 0.0)
            else:
                self.stop()
                self.action_start_time = now
                self.state = "FIXED_SETTLE_1"
                self.get_logger().info("fixed route: settle 1")
            return

        if self.state == "FIXED_SETTLE_1":
            self.stand()
            if now - self.action_start_time >= self.args.fixed_settle1_s:
                self.action_start_time = now
                self.state = "FIXED_FORWARD_2"
                self.get_logger().info("fixed route: forward 2")
            return

        if self.state == "FIXED_FORWARD_2":
            if now - self.action_start_time <= self.args.fixed_forward2_s:
                self.cmd_vel(self.args.fixed_forward2_vx, 0.0, 0.0)
            else:
                self.stop()
                self.action_start_time = now
                self.state = "FIXED_SETTLE_2"
                self.get_logger().info("fixed route: settle 2")
            return

        if self.state == "FIXED_SETTLE_2":
            self.stand()
            if now - self.action_start_time >= self.args.fixed_settle2_s:
                self.action_start_time = now
                self.state = "SEARCHING"
                self.get_logger().info("fixed route done, start visual search")
            return

        if self.state == "SEARCHING":
            self.cmd_vel(0.0, 0.0, self.search_turn_direction() * self.args.search_wz)
            return

        if self.state == "OFFSET_TURN":
            if now - self.action_start_time <= self.turn_duration_s:
                self.cmd_vel(0.0, 0.0, self.search_turn_direction() * self.args.search_wz)
            else:
                self.stop()
                self.action_start_time = now
                self.state = "CHARGING"
                self.get_logger().info("offset turn done, charge")
            return

        if self.state == "CHARGING":
            if now - self.action_start_time <= self.charging_duration_s:
                self.cmd_vel(self.args.charge_vx, 0.0, 0.0)
            else:
                self.stop()
                self.bump_count += 1
                self.action_start_time = now
                if self.bump_count >= self.args.target_count:
                    self.state = "RETURN_HOME"
                    self.get_logger().info("targets done, return yaw")
                else:
                    self.state = "SEARCHING"
                    self.get_logger().info("target done, search next")
            return

        if self.state == "RETURN_HOME":
            if self.current_yaw is None:
                self.cmd_vel()
                return
            diff = wrap_to_pi(math.radians(self.args.return_yaw_deg) - self.current_yaw)
            if abs(diff) <= math.radians(self.args.return_yaw_tolerance_deg):
                self.stop()
                self.action_start_time = now
                self.state = "ADVANCE_TO_STAGE3"
                self.get_logger().info("return yaw done, advance to stage3")
            else:
                wz = max(min(diff * self.args.return_yaw_kp, self.args.return_wz_max), -self.args.return_wz_max)
                if abs(wz) < self.args.return_wz_min:
                    wz = self.args.return_wz_min if diff > 0.0 else -self.args.return_wz_min
                self.cmd_vel(0.0, 0.0, wz)
            return

        if self.state == "ADVANCE_TO_STAGE3":
            duration = self.args.stage3_advance_m / max(0.01, self.args.stage3_advance_vx)
            if now - self.action_start_time <= duration:
                self.cmd_vel(self.args.stage3_advance_vx, 0.0, 0.0)
            else:
                self.stop()
                self.stand()
                self.state = "DONE"
                self.is_finished = True
                self.get_logger().info("stage2 done")


def parse_args(argv):
    parser = argparse.ArgumentParser(description="CyberDog real-robot runner for stage2 second1")
    parser.add_argument("--namespace", default=DEFAULT_NS)
    parser.add_argument("--image-topic", default=DEFAULT_NS + "/image")
    parser.add_argument("--scan-topic", default=DEFAULT_NS + "/scan")
    parser.add_argument("--odom-topic", default=DEFAULT_NS + "/odom_out")
    parser.add_argument("--rate", type=float, default=10.0)
    parser.add_argument("--sensor-timeout-s", type=float, default=2.0)

    parser.add_argument("--skip-fixed-route", action="store_true")
    parser.add_argument("--initial-stand-s", type=float, default=1.5)
    parser.add_argument("--fixed-forward1-vx", type=float, default=0.30)
    parser.add_argument("--fixed-forward1-s", type=float, default=2.25)
    parser.add_argument("--fixed-settle1-s", type=float, default=3.5)
    parser.add_argument("--fixed-forward2-vx", type=float, default=0.35)
    parser.add_argument("--fixed-forward2-s", type=float, default=1.0)
    parser.add_argument("--fixed-settle2-s", type=float, default=4.5)

    parser.add_argument("--search-wz", type=float, default=0.15)
    parser.add_argument("--offset-turn-deg", type=float, default=3.0)
    parser.add_argument("--charge-vx", type=float, default=0.20)
    parser.add_argument("--target-count", type=int, default=4)
    parser.add_argument("--charge-extra-m", type=float, default=0.20)
    parser.add_argument("--stage3-advance-m", type=float, default=0.80)
    parser.add_argument("--stage3-advance-vx", type=float, default=0.20)

    parser.add_argument("--scan-min-deg", type=float, default=-30.0)
    parser.add_argument("--scan-max-deg", type=float, default=30.0)
    parser.add_argument("--min-range-m", type=float, default=0.15)
    parser.add_argument("--max-range-m", type=float, default=4.0)
    parser.add_argument("--max-target-distance", type=float, default=4.0)
    parser.add_argument("--too-close-distance", type=float, default=0.30)

    parser.add_argument("--center-ratio", type=float, default=0.125)
    parser.add_argument("--min-orange-area", type=float, default=100.0)
    parser.add_argument("--orange-s-min", type=int, default=100)
    parser.add_argument("--orange-v-min", type=int, default=100)

    parser.add_argument("--return-yaw-deg", type=float, default=90.0)
    parser.add_argument("--return-yaw-tolerance-deg", type=float, default=6.0)
    parser.add_argument("--return-yaw-kp", type=float, default=0.5)
    parser.add_argument("--return-wz-min", type=float, default=0.10)
    parser.add_argument("--return-wz-max", type=float, default=0.30)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def print_plan(args):
    print("[stage2-ros] namespace=%s" % args.namespace)
    print("[stage2-ros] image=%s scan=%s odom=%s" % (
        args.image_topic,
        args.scan_topic,
        args.odom_topic,
    ))
    print("[stage2-ros] fixed route: stand %.2fs, forward %.2fm/s %.2fs, settle %.2fs, "
          "forward %.2fm/s %.2fs, settle %.2fs" % (
              args.initial_stand_s,
              args.fixed_forward1_vx,
              args.fixed_forward1_s,
              args.fixed_settle1_s,
              args.fixed_forward2_vx,
              args.fixed_forward2_s,
              args.fixed_settle2_s,
          ))
    print("[stage2-ros] visual: search_wz=%.2f charge_vx=%.2f "
          "target_count=%d charge=lidar+%.2fm" % (
        args.search_wz,
        args.charge_vx,
        args.target_count,
        args.charge_extra_m,
    ))
    print("[stage2-ros] return_yaw=%.1fdeg, advance_to_stage3=%.2fm" % (
        args.return_yaw_deg,
        args.stage3_advance_m,
    ))


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.rate <= 0:
        raise SystemExit("--rate must be positive")
    if args.target_count <= 0:
        raise SystemExit("--target-count must be positive")
    if not 0.0 <= args.charge_extra_m <= 1.0:
        raise SystemExit("--charge-extra-m must be in [0, 1.0]")
    print_plan(args)
    if args.dry_run:
        return 0

    rclpy.init()
    node = Stage2RealRobot(args)
    try:
        while rclpy.ok() and not node.is_finished:
            rclpy.spin_once(node, timeout_sec=0.1)
        return 0
    except KeyboardInterrupt:
        node.get_logger().warn("interrupted, stopping")
        node.stop(repeats=8)
        node.stand()
        return 130
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
