#!/usr/bin/env python3
"""Stage 4 normal-gait and odometry motion interface."""

import math
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from protocol.msg import MotionServoCmd

from .robot_motion_common import RobotMotionNode


RECOVERY_STAND = 111
POST_WALK_STAND = 112
WALK_MEDIUM = 308
SERVO_RELEASE_SECONDS = 0.80


def wrap_to_pi(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def yaw_from_quaternion(q):
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class Stage4MotionNode(RobotMotionNode):
    """第四关基础运动接口，所有相对距离和角度均使用 odom_out。"""

    def __init__(self, namespace, rate=15.0):
        RobotMotionNode.__init__(self, "stage4_all_lanes", namespace)
        self.rate = float(rate)
        self.cmd_publisher = self.create_publisher(
            Twist, self.namespace + "/cmd_vel", 10)
        self.servo_publisher = self.create_publisher(
            MotionServoCmd, self.namespace + "/motion_servo_cmd", 10)
        self.odom = None
        self.odom_number = 0
        self.create_subscription(
            Odometry, self.namespace + "/odom_out", self._on_odom, 10)

    def _on_odom(self, message):
        self.odom = message
        self.odom_number += 1

    def publish_velocity(self, vx=0.0, wz=0.0, vy=0.0):
        """Publish legacy cmd_vel; retained for low-profile handoff/zeroing."""
        message = Twist()
        message.linear.x = float(vx)
        message.linear.y = float(vy)
        message.angular.z = float(wz)
        self.cmd_publisher.publish(message)

    def publish_normal_velocity(self, vx=0.0, wz=0.0, vy=0.0):
        """Publish a normal-posture velocity command using gait 308."""
        self.servo_publisher.publish(self.servo_message(
            MotionServoCmd.SERVO_START, vx=vx, vy=vy, wz=wz))

    def stop(self, repeats=8):
        for _ in range(repeats):
            self.publish_velocity()
            rclpy.spin_once(self, timeout_sec=0.02)
            time.sleep(0.05)

    def recover_stand(self):
        self.stop_servo()
        self.stop()
        # motion_result_cmd may answer before the preceding 308 SERVO_END has
        # fully released the gait controller.  A short bounded handoff avoids
        # transient 3011/3035 rejections without hiding a persistent fault.
        time.sleep(SERVO_RELEASE_SECONDS)
        response = self.send_motion(RECOVERY_STAND, 25.0)
        if response is None:
            raise RuntimeError("recovery stand response timed out")
        self.wait_motion_complete(RECOVERY_STAND, 10.0)

    def recover_post_walk_stand(self):
        """从低位姿 motion 400 退回普通行走站姿。

        新低位姿前进控制器使用官方动作 112 离开低位姿，
        必须在守护进程确认当前安全动作段结束后调用。
        """
        self.stop()
        time.sleep(SERVO_RELEASE_SECONDS)
        response = self.send_motion(POST_WALK_STAND, 25.0)
        if response is None:
            raise RuntimeError("post-walk stand response timed out")
        self.wait_motion_complete(POST_WALK_STAND, 12.0)

    def wait_odom(self, timeout=5.0):
        deadline = time.monotonic() + timeout
        while self.odom is None and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
        if self.odom is None:
            raise RuntimeError("odom_out is unavailable")

    def odom_xy_yaw(self):
        if self.odom is None:
            raise RuntimeError("odom_out is unavailable")
        pose = self.odom.pose.pose
        return (
            float(pose.position.x),
            float(pose.position.y),
            yaw_from_quaternion(pose.orientation),
        )

    def reference(self, label="reference"):
        self.wait_odom()
        result = self.odom_xy_yaw()
        print("[motion-api] %s x=%.3f y=%.3f yaw=%.1fdeg" % (
            label, result[0], result[1], math.degrees(result[2])),
              flush=True)
        return result

    def forward_offset(self, reference):
        x_now, y_now, _ = self.odom_xy_yaw()
        x_ref, y_ref, yaw_ref = reference
        dx = x_now - x_ref
        dy = y_now - y_ref
        return math.cos(yaw_ref) * dx + math.sin(yaw_ref) * dy

    def lateral_offset(self, reference):
        x_now, y_now, _ = self.odom_xy_yaw()
        x_ref, y_ref, yaw_ref = reference
        dx = x_now - x_ref
        dy = y_now - y_ref
        return -math.sin(yaw_ref) * dx + math.cos(yaw_ref) * dy

    def lane_errors(self, reference):
        """Return lateral displacement and yaw error from a lane reference."""
        lateral = self.lateral_offset(reference)
        _, _, yaw_now = self.odom_xy_yaw()
        yaw_error = wrap_to_pi(reference[2] - yaw_now)
        return lateral, yaw_error

    def lane_follow_wz(self, reference, lateral_gain=0.9, yaw_gain=1.4,
                       max_wz=0.20):
        """Bounded steering correction that holds the recorded lane axis."""
        lateral, yaw_error = self.lane_errors(reference)
        command = yaw_gain * yaw_error - lateral_gain * lateral
        return max(-max_wz, min(max_wz, command)), lateral, yaw_error

    def publish_lane_velocity(self, reference, vx, lateral_gain=0.9,
                              yaw_gain=1.4, max_wz=0.20):
        wz, lateral, yaw_error = self.lane_follow_wz(
            reference, lateral_gain=lateral_gain, yaw_gain=yaw_gain,
            max_wz=max_wz)
        self.publish_normal_velocity(vx=vx, wz=wz)
        return lateral, yaw_error, wz

    def move_forward_distance(self, distance, speed, label,
                              tolerance=0.03):
        """Use a fresh odometry origin for one normal-posture forward action."""
        if distance <= tolerance:
            print("[motion-api] %s skipped distance=%.3fm" % (
                label, distance), flush=True)
            return 0.0
        segment_reference = self.reference(label + " start")
        started = time.monotonic()
        timeout = max(5.0, distance / speed * 2.0 + 4.0)
        progress = 0.0
        last_log = 0.0
        try:
            while progress < distance - tolerance:
                if time.monotonic() - started > timeout:
                    raise RuntimeError(
                        "%s timeout at %.3f/%.3fm" % (
                            label, progress, distance))
                self.publish_lane_velocity(segment_reference, vx=speed)
                rclpy.spin_once(self, timeout_sec=1.0 / self.rate)
                progress = self.forward_offset(segment_reference)
                now = time.monotonic()
                if now - last_log >= 0.5:
                    print("[motion-api] %s relative %.3f/%.3fm "
                          "speed=%.2fm/s" % (
                              label, progress, distance, speed), flush=True)
                    last_log = now
                time.sleep(1.0 / self.rate)
        finally:
            self.stop_servo()
        print("[motion-api] %s complete relative=%.3fm" % (
            label, progress), flush=True)
        return progress

    def drive_to_forward_offset(self, reference, target, speed, label,
                                tolerance=0.03):
        """Compute remaining lane distance once, then use a fresh segment origin."""
        current = self.forward_offset(reference)
        if current >= target - tolerance:
            print("[motion-api] %s already reached %.3f/%.3fm" % (
                label, current, target), flush=True)
            return current
        remaining = target - current
        print("[motion-api] %s lane=%.3f/%.3fm; new relative segment=%.3fm" % (
            label, current, target, remaining), flush=True)
        travelled = self.move_forward_distance(
            remaining, speed, label, tolerance=tolerance)
        return current + travelled

    @staticmethod
    def servo_message(command_type, vx=0.0, vy=0.0, wz=0.0):
        message = MotionServoCmd()
        message.motion_id = WALK_MEDIUM
        message.cmd_type = command_type
        message.cmd_source = MotionServoCmd.APP
        message.vel_des = [float(vx), float(vy), float(wz)]
        message.step_height = [0.05, 0.05]
        return message

    def stop_servo(self):
        zero = self.servo_message(MotionServoCmd.SERVO_START)
        end = self.servo_message(MotionServoCmd.SERVO_END)
        for _ in range(12):
            self.servo_publisher.publish(zero)
            rclpy.spin_once(self, timeout_sec=0.01)
            time.sleep(0.03)
        for _ in range(3):
            self.servo_publisher.publish(end)
            time.sleep(0.03)

    def move_timed(self, duration, label, vx=0.0, vy=0.0, wz=0.0):
        """使用 308 正常步态执行定时横移或转向。"""
        deadline = time.monotonic() + duration
        last_log = 0.0
        try:
            while time.monotonic() < deadline:
                self.servo_publisher.publish(self.servo_message(
                    MotionServoCmd.SERVO_START, vx=vx, vy=vy, wz=wz))
                rclpy.spin_once(self, timeout_sec=0.01)
                now = time.monotonic()
                if now - last_log >= 0.5:
                    print("[motion-api] %s vx=%.2f vy=%.2f wz=%.2f "
                          "remaining=%.1fs" % (
                              label, vx, vy, wz,
                              max(0.0, deadline - now)), flush=True)
                    last_log = now
                time.sleep(0.04)
        finally:
            self.stop_servo()
        print("[motion-api] %s complete" % label, flush=True)

    def move_timed_lane(self, duration, label, reference, vx,
                        max_wz=0.20):
        """Run normal gait while holding the recorded lane center and yaw."""
        deadline = time.monotonic() + duration
        last_log = 0.0
        try:
            while time.monotonic() < deadline:
                wz, lateral, yaw_error = self.lane_follow_wz(
                    reference, max_wz=max_wz)
                self.servo_publisher.publish(self.servo_message(
                    MotionServoCmd.SERVO_START, vx=vx, wz=wz))
                rclpy.spin_once(self, timeout_sec=0.01)
                now = time.monotonic()
                if now - last_log >= 0.4:
                    print(
                        "[motion-api] %s vx=%.2f lateral=%+.3fm "
                        "yaw_error=%+.1fdeg wz=%+.3f remaining=%.1fs" % (
                            label, vx, lateral, math.degrees(yaw_error), wz,
                            max(0.0, deadline - now)),
                        flush=True,
                    )
                    last_log = now
                time.sleep(0.04)
        finally:
            self.stop_servo()
        print("[motion-api] %s complete" % label, flush=True)

    def fixed_turn(self, requested_speed=-0.50, duration=7.40):
        """使用与 simple_turn.py 完全相同的定时掉头。

        simple_turn 的用户参数约定为正数顺时针、负数逆时针，
        ROS 机体角速度符号相反，因此 wz=-requested_speed。
        """
        wz = -float(requested_speed)
        print("[motion-api] fixed turn input=%+.3frad/s ROS wz=%+.3f "
              "duration=%.2fs" % (
                  requested_speed, wz, duration), flush=True)
        self.move_timed(duration, "fixed timed turn", wz=wz)

    def return_lateral(self, reference, outward_offset, outward_vy, speed,
                       tolerance=0.03, timeout=18.0):
        """用第一次横移标定方向，闭环返回记录的轨迹中心。"""
        if abs(outward_offset) < max(0.05, tolerance * 2.0):
            raise RuntimeError("lateral offset is too small: %.3fm" %
                               outward_offset)
        command_to_odom_sign = math.copysign(1.0, outward_offset * outward_vy)
        started = time.monotonic()
        stable = 0
        last_log = 0.0
        try:
            while True:
                current = self.lateral_offset(reference)
                error = -current
                if abs(error) <= tolerance:
                    stable += 1
                    self.servo_publisher.publish(self.servo_message(
                        MotionServoCmd.SERVO_START))
                    if stable >= 2:
                        break
                else:
                    stable = 0
                    command_vy = math.copysign(
                        speed, error * command_to_odom_sign)
                    self.servo_publisher.publish(self.servo_message(
                        MotionServoCmd.SERVO_START, vy=command_vy))
                if time.monotonic() - started > timeout:
                    raise RuntimeError(
                        "lateral return timeout at offset=%+.3fm" % current)
                now = time.monotonic()
                if now - last_log >= 0.4:
                    print("[motion-api] lateral return offset=%+.3fm "
                          "error=%+.3fm stable=%d/2" % (
                              current, error, stable), flush=True)
                    last_log = now
                rclpy.spin_once(self, timeout_sec=1.0 / self.rate)
                time.sleep(1.0 / self.rate)
        finally:
            self.stop_servo()
        print("[motion-api] lateral return complete offset=%+.3fm" %
              self.lateral_offset(reference), flush=True)

    def correct_yaw(self, target_yaw, speed=0.25, tolerance_deg=3.0,
                    timeout=8.0, label="yaw correction"):
        """闭环恢复指定里程计航向。"""
        tolerance = math.radians(tolerance_deg)
        started = time.monotonic()
        stable = 0
        last_log = 0.0
        try:
            while True:
                _, _, yaw_now = self.odom_xy_yaw()
                error = wrap_to_pi(target_yaw - yaw_now)
                if abs(error) <= tolerance:
                    stable += 1
                    self.publish_normal_velocity()
                    if stable >= 2:
                        break
                else:
                    stable = 0
                    command = math.copysign(
                        min(speed, max(0.10, abs(error) * 0.8)), error)
                    self.publish_normal_velocity(wz=command)
                if time.monotonic() - started > timeout:
                    raise RuntimeError("%s timeout error=%.1fdeg" % (
                        label, math.degrees(error)))
                now = time.monotonic()
                if now - last_log >= 0.4:
                    print("[motion-api] %s error=%+.1fdeg stable=%d/2" % (
                        label, math.degrees(error), stable), flush=True)
                    last_log = now
                rclpy.spin_once(self, timeout_sec=1.0 / self.rate)
                time.sleep(1.0 / self.rate)
        finally:
            self.stop_servo()

    def turn_around(self, speed=0.35, tolerance_deg=4.0):
        """累加里程计角度旋转 180 度，再闭环对齐目标航向。"""
        self.wait_odom()
        _, _, start_yaw = self.odom_xy_yaw()
        target_yaw = wrap_to_pi(start_yaw + math.pi)
        previous_yaw = start_yaw
        accumulated = 0.0
        target = math.pi
        coarse_tolerance = math.radians(12.0)
        started = time.monotonic()
        timeout = target / speed * 2.0 + 4.0
        try:
            while target - accumulated > coarse_tolerance:
                if time.monotonic() - started > timeout:
                    raise RuntimeError("turn-around timeout at %.1fdeg" %
                                       math.degrees(accumulated))
                self.publish_normal_velocity(wz=speed)
                rclpy.spin_once(self, timeout_sec=1.0 / self.rate)
                _, _, yaw_now = self.odom_xy_yaw()
                delta = wrap_to_pi(yaw_now - previous_yaw)
                if delta > -0.15:
                    accumulated += max(0.0, delta)
                previous_yaw = yaw_now
                time.sleep(1.0 / self.rate)
        finally:
            self.stop_servo()
        self.correct_yaw(
            target_yaw, speed=min(speed, 0.25),
            tolerance_deg=tolerance_deg, timeout=8.0,
            label="turn-around final alignment")
        print("[motion-api] turn-around complete target=%.1fdeg" %
              math.degrees(target_yaw), flush=True)
