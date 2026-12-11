#!/usr/bin/env python3
"""Stage 4 lane state machine for height-bar and blue-obstacle branches."""

import argparse
import math
import os
import sys
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from protocol.msg import MotionServoCmd


STAGE4_DIR = os.path.dirname(os.path.abspath(__file__))
if STAGE4_DIR not in sys.path:
    sys.path.insert(0, STAGE4_DIR)

from action.action_api import (  # noqa: E402
    LowProfileForwardAction,
    validate_action_files,
)
from action.robot_motion_common import (  # noqa: E402
    DEFAULT_NS,
    RobotMotionNode,
    validate_bms,
)
from detect.detection_api import Stage4DetectionAPI  # noqa: E402


AUTHORIZATION = "RUN-STAGE4-LANE1-HEIGHT-BAR"
RECOVERY_STAND = 111
WALK_ADAPTIVELY = 304
# 分段停止点用于先逐段验证，最后再跑完整流程。
STOP_STAGES = (
    "first-detection",
    "obstacle-trigger",
    "obstacle-shift-out",
    "obstacle-forward",
    "obstacle-complete",
    "first-bar",
    "target-scan",
    "front-advance",
    "turn",
    "second-bar",
    "complete",
)


class LiftedProtectionError(RuntimeError):
    """低位姿控制器返回 3024，禁止总控紧接着发送 111。"""


def wrap_to_pi(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def yaw_from_quaternion(q):
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class Stage4LaneNode(RobotMotionNode):
    """只提供基础移动、里程计距离、掉头和恢复站立。"""
    def __init__(self, namespace, rate):
        RobotMotionNode.__init__(self, "stage4_lane1_height_bar", namespace)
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
        message = Twist()
        message.linear.x = float(vx)
        message.linear.y = float(vy)
        message.angular.z = float(wz)
        self.cmd_publisher.publish(message)

    def stop(self, repeats=8):
        for _ in range(repeats):
            self.publish_velocity()
            rclpy.spin_once(self, timeout_sec=0.02)
            time.sleep(0.05)

    def recover_stand(self):
        self.stop()
        response = self.send_motion(RECOVERY_STAND, 25.0)
        if response is None:
            raise RuntimeError("recovery stand response timed out")
        self.wait_motion_complete(RECOVERY_STAND, 10.0)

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

    def odom_reference(self):
        """记录当前里程计位置和航向，作为局部相对坐标系。"""
        self.wait_odom()
        reference = self.odom_xy_yaw()
        print("[stage4] odom reference x=%.3f y=%.3f yaw=%.1fdeg" % (
            reference[0], reference[1], math.degrees(reference[2])),
              flush=True)
        return reference

    def lateral_offset(self, reference):
        """将当前位移投影到记录时机身的横向轴。"""
        x_now, y_now, _ = self.odom_xy_yaw()
        x_ref, y_ref, yaw_ref = reference
        dx = x_now - x_ref
        dy = y_now - y_ref
        return -math.sin(yaw_ref) * dx + math.cos(yaw_ref) * dy

    def return_lateral_by_odom(self, reference, outward_offset, outward_vy,
                               speed, tolerance, timeout):
        """使用第一次横移标定的方向关系，闭环返回原横向位置。"""
        if abs(outward_offset) < max(0.05, tolerance * 2.0):
            raise RuntimeError(
                "recorded obstacle lateral offset is too small: %.3fm" %
                outward_offset)

        # odom 横向坐标的符号与 vel_des[1] 在第一次横移中实机标定。
        command_to_odom_sign = math.copysign(1.0, outward_offset * outward_vy)
        started = time.monotonic()
        stable = 0
        last_log = 0.0
        try:
            while True:
                if time.monotonic() - started > timeout:
                    current = self.lateral_offset(reference)
                    raise RuntimeError(
                        "obstacle odom return timeout at offset=%+.3fm" %
                        current)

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
                    command_direction = math.copysign(
                        1.0, error * command_to_odom_sign)
                    command_vy = command_direction * speed
                    self.servo_publisher.publish(self.servo_message(
                        MotionServoCmd.SERVO_START, vy=command_vy))

                now = time.monotonic()
                if now - last_log >= 0.4:
                    print(
                        "[stage4] obstacle odom return "
                        "offset=%+.3fm target=0.000m error=%+.3fm stable=%d/2" % (
                            current, error, stable),
                        flush=True,
                    )
                    last_log = now
                rclpy.spin_once(self, timeout_sec=1.0 / self.rate)
                time.sleep(1.0 / self.rate)
        finally:
            self.stop_servo()
        final_offset = self.lateral_offset(reference)
        print("[stage4] obstacle odom return complete: offset=%+.3fm" %
              final_offset, flush=True)

    def drive_distance(self, distance, speed, label):
        # 使用 odom_out 的实际轨迹长度停车，不直接用速度乘时间。
        if distance <= 0.0:
            print("[stage4] %s distance is zero; no movement" % label,
                  flush=True)
            return
        self.wait_odom()
        x_prev, y_prev, _ = self.odom_xy_yaw()
        travelled = 0.0
        started = time.monotonic()
        timeout = max(4.0, distance / speed * 2.0 + 3.0)
        last_log = 0.0
        try:
            while travelled < distance:
                if time.monotonic() - started > timeout:
                    raise RuntimeError(
                        "%s odometry timeout at %.3f/%.3fm" % (
                            label, travelled, distance))
                self.publish_velocity(speed, 0.0)
                previous_number = self.odom_number
                rclpy.spin_once(self, timeout_sec=1.0 / self.rate)
                if self.odom_number != previous_number:
                    x_now, y_now, _ = self.odom_xy_yaw()
                    travelled += math.hypot(x_now - x_prev, y_now - y_prev)
                    x_prev, y_prev = x_now, y_now
                now = time.monotonic()
                if now - last_log >= 0.5:
                    print("[stage4] %s %.3f/%.3fm speed=%.2fm/s" % (
                        label, travelled, distance, speed), flush=True)
                    last_log = now
                time.sleep(1.0 / self.rate)
        finally:
            self.stop()
        print("[stage4] %s complete: %.3fm" % (label, travelled), flush=True)

    @staticmethod
    def servo_message(command_type, vx=0.0, vy=0.0):
        message = MotionServoCmd()
        message.motion_id = WALK_ADAPTIVELY
        message.cmd_type = command_type
        message.cmd_source = MotionServoCmd.APP
        message.vel_des = [float(vx), float(vy), 0.0]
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

    def move_timed(self, duration, label, vx=0.0, vy=0.0):
        """Use verified motion 304 normal gait for a fixed duration."""
        deadline = time.monotonic() + duration
        last_log = 0.0
        try:
            while time.monotonic() < deadline:
                self.servo_publisher.publish(self.servo_message(
                    MotionServoCmd.SERVO_START, vx=vx, vy=vy))
                rclpy.spin_once(self, timeout_sec=0.01)
                now = time.monotonic()
                if now - last_log >= 0.5:
                    remaining = max(0.0, deadline - now)
                    print(
                        "[stage4] %s vx=%.2f vy=%.2f remaining=%.1fs" % (
                            label, vx, vy, remaining),
                        flush=True,
                    )
                    last_log = now
                time.sleep(0.04)
        finally:
            self.stop_servo()
        print("[stage4] %s complete" % label, flush=True)

    def turn_around(self, angular_speed, tolerance_deg=4.0):
        # 累加相邻航向角变化，可以正确处理 -pi/pi 跨界。
        self.wait_odom()
        _, _, previous_yaw = self.odom_xy_yaw()
        accumulated = 0.0
        target = math.pi
        tolerance = math.radians(tolerance_deg)
        started = time.monotonic()
        timeout = target / angular_speed * 1.8 + 3.0
        last_log = 0.0
        try:
            while target - accumulated > tolerance:
                if time.monotonic() - started > timeout:
                    raise RuntimeError(
                        "turn-around timeout at %.1fdeg" %
                        math.degrees(accumulated))
                self.publish_velocity(0.0, angular_speed)
                previous_number = self.odom_number
                rclpy.spin_once(self, timeout_sec=1.0 / self.rate)
                if self.odom_number != previous_number:
                    _, _, current_yaw = self.odom_xy_yaw()
                    delta = wrap_to_pi(current_yaw - previous_yaw)
                    if delta > -0.2:
                        accumulated += max(0.0, delta)
                    previous_yaw = current_yaw
                now = time.monotonic()
                if now - last_log >= 0.5:
                    print("[stage4] turn %.1f/180.0deg" %
                          math.degrees(accumulated), flush=True)
                    last_log = now
                time.sleep(1.0 / self.rate)
        finally:
            self.stop()
        print("[stage4] turn-around complete: %.1fdeg" %
              math.degrees(accumulated), flush=True)


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Run Stage 4 lane 1, height-bar branch")
    parser.add_argument("--namespace", default=DEFAULT_NS)
    parser.add_argument("--lane", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--minimum-soc", type=int, default=35)
    parser.add_argument("--rate", type=float, default=15.0)
    parser.add_argument("--confirm-frames", type=int, default=5)
    parser.add_argument("--obstacle-confirm-frames", type=int, default=1)
    parser.add_argument("--approach-speed", type=float, default=0.05)
    parser.add_argument("--hazard-timeout", type=float, default=25.0)
    parser.add_argument("--blue-top-timeout", type=float, default=25.0)
    parser.add_argument("--blue-trigger-gap-ratio", type=float, default=0.30)
    parser.add_argument("--blue-top-confirm-frames", type=int, default=1)
    parser.add_argument("--blue-approach-speed", type=float, default=0.05)
    parser.add_argument("--obstacle-side-speed", type=float, default=0.15)
    parser.add_argument("--obstacle-side-duration", type=float, default=6.0)
    parser.add_argument("--obstacle-return-tolerance", type=float, default=0.03)
    parser.add_argument("--obstacle-return-timeout", type=float, default=18.0)
    parser.add_argument("--obstacle-forward-speed", type=float, default=0.20)
    parser.add_argument("--obstacle-forward-duration", type=float, default=5.0)
    parser.add_argument("--low-cycles", type=int, default=32)
    parser.add_argument("--low-speed", type=float, default=0.15)
    parser.add_argument("--low-body-offset-z", type=float, default=-0.06)
    parser.add_argument("--bar-passage-timeout", type=float, default=42.0)
    parser.add_argument("--target-timeout", type=float, default=7.0)
    parser.add_argument("--front-half-angle", type=float, default=15.0)
    parser.add_argument("--front-scan-count", type=int, default=5)
    parser.add_argument("--front-clearance", type=float, default=1.0)
    parser.add_argument("--front-speed", type=float, default=0.50)
    parser.add_argument("--max-front-advance", type=float, default=5.0)
    parser.add_argument("--turn-speed", type=float, default=0.35)
    parser.add_argument("--final-speed", type=float, default=1.0)
    parser.add_argument("--final-distance", type=float, default=2.0)
    parser.add_argument("--no-voice", action="store_true")
    parser.add_argument("--stop-after", choices=STOP_STAGES, default="complete")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--authorization", default="")
    return parser.parse_args(argv)


def validate_args(args):
    if not 20 <= args.minimum_soc <= 100:
        raise ValueError("--minimum-soc must be in [20, 100]")
    if (args.rate <= 0.0 or args.confirm_frames <= 0 or
            args.obstacle_confirm_frames <= 0):
        raise ValueError("rate and confirmation count must be positive")
    for name in (
            "approach_speed", "blue_approach_speed", "obstacle_side_speed",
            "obstacle_forward_speed", "low_speed", "front_speed",
            "final_speed"):
        value = getattr(args, name)
        if value <= 0.0 or value > 1.0:
            raise ValueError("--%s must be in (0, 1.0]" % name.replace("_", "-"))
    if not 1 <= args.low_cycles <= 32:
        raise ValueError("--low-cycles must be in [1, 32]")
    if not -0.12 <= args.low_body_offset_z <= -0.02:
        raise ValueError("--low-body-offset-z must be in [-0.12, -0.02]")
    if not 0.0 < args.front_half_angle <= 30.0:
        raise ValueError("--front-half-angle must be in (0, 30]")
    if args.front_scan_count <= 0:
        raise ValueError("--front-scan-count must be positive")
    if args.front_clearance < 0.0 or args.max_front_advance <= 0.0:
        raise ValueError("front distances are invalid")
    if not 0.05 <= args.turn_speed <= 0.8:
        raise ValueError("--turn-speed must be in [0.05, 0.8]")
    if args.final_distance <= 0.0:
        raise ValueError("--final-distance must be positive")
    if not 0.0 < args.blue_trigger_gap_ratio < 1.0:
        raise ValueError("--blue-trigger-gap-ratio must be in (0, 1)")
    if args.blue_top_confirm_frames <= 0:
        raise ValueError("--blue-top-confirm-frames must be positive")
    if not 0.01 <= args.obstacle_return_tolerance <= 0.15:
        raise ValueError(
            "--obstacle-return-tolerance must be in [0.01, 0.15]")
    for name in (
            "hazard_timeout", "blue_top_timeout", "obstacle_side_duration",
            "obstacle_return_timeout", "obstacle_forward_duration",
            "bar_passage_timeout",
            "target_timeout"):
        if getattr(args, name) <= 0.0:
            raise ValueError("--%s must be positive" % name.replace("_", "-"))
    validate_action_files()


def print_plan(args):
    side = "left" if args.lane in (1, 2) else "right"
    print("[stage4] lane %d state machine" % args.lane, flush=True)
    print("[stage4] stand -> approach %.2fm/s with red+blue detection" %
          args.approach_speed, flush=True)
    print("[stage4] low profile %.2fm/s, side lidar enter->clear" %
          args.low_speed, flush=True)
    print(
        "[stage4] obstacle: RGB bottom-gap>=%.2f -> "
        "%s %.2fm/s %.1fs "
        "-> forward %.2fm/s %.1fs -> odom return (tol=%.2fm)" % (
            args.blue_trigger_gap_ratio, side, args.obstacle_side_speed,
            args.obstacle_side_duration, args.obstacle_forward_speed,
            args.obstacle_forward_duration, args.obstacle_return_tolerance),
        flush=True,
    )
    print("[stage4] recovery stand -> stationary football+cola+orange", flush=True)
    print("[stage4] front lidar +/-%.1fdeg; advance mean-%.2fm at %.2fm/s" % (
        args.front_half_angle, args.front_clearance, args.front_speed),
        flush=True)
    print("[stage4] turn 180deg -> second height bar -> %.2fm at %.2fm/s" % (
        args.final_distance, args.final_speed), flush=True)
    print("[stage4] stop-after=%s" % args.stop_after, flush=True)


def reached_stop_stage(args, stage):
    if args.stop_after != stage:
        return False
    print("[stage4] requested test stop after %s" % stage, flush=True)
    return True


def approach_first_hazard(node, detector, args):
    """正常站立前进，同时等待限高杆或障碍物确认。"""
    try:
        return detector.wait_lane_hazard(
            args.hazard_timeout,
            heartbeat=lambda: node.publish_velocity(args.approach_speed, 0.0),
        )
    finally:
        node.stop()


def approach_second_bar(node, detector, args):
    """掉头后正常前进，这一段只等待限高杆。"""
    try:
        detector.wait_visual_height_bar(
            args.hazard_timeout,
            heartbeat=lambda: node.publish_velocity(args.approach_speed, 0.0),
        )
    finally:
        node.stop()


def wait_obstacle_bypass_trigger(node, detector, args):
    """Slowly approach until RGB perspective reaches calibrated distance."""
    try:
        return detector.wait_blue_obstacle_bypass_distance(
            args.blue_top_timeout,
            min_bottom_gap_ratio=args.blue_trigger_gap_ratio,
            confirm_frames=args.blue_top_confirm_frames,
            heartbeat=lambda: node.publish_velocity(
                vx=args.blue_approach_speed),
        )
    finally:
        node.stop()


def run_obstacle_bypass(node, detector, args):
    """Bypass the blue obstacle with the lane-specific fixed sequence."""
    print("[stage4] STATE calibrated blue obstacle approach", flush=True)
    details = wait_obstacle_bypass_trigger(node, detector, args)
    print("[stage4] blue trigger left=%d right=%d top=%.3f gap=%.3f" % (
        details["left"]["top_y"], details["right"]["top_y"],
        details["top_ratio"], details["bottom_gap_ratio"]), flush=True)
    if reached_stop_stage(args, "obstacle-trigger"):
        node.recover_stand()
        return True

    # 第一次横移前记录原点，实际横移量由里程计测量。
    odom_reference = node.odom_reference()
    # ROS base coordinates: +Y is left and -Y is right.
    outward_vy = (
        args.obstacle_side_speed if args.lane in (1, 2)
        else -args.obstacle_side_speed)
    side_name = "left" if outward_vy > 0.0 else "right"
    print("[stage4] STATE obstacle shift %s" % side_name, flush=True)
    node.move_timed(
        args.obstacle_side_duration, "obstacle shift out", vy=outward_vy)
    rclpy.spin_once(node, timeout_sec=0.15)
    outward_offset = node.lateral_offset(odom_reference)
    print("[stage4] recorded obstacle lateral offset=%+.3fm" %
          outward_offset, flush=True)
    if reached_stop_stage(args, "obstacle-shift-out"):
        node.recover_stand()
        return True

    print("[stage4] STATE obstacle forward", flush=True)
    node.move_timed(
        args.obstacle_forward_duration, "obstacle forward",
        vx=args.obstacle_forward_speed)
    if reached_stop_stage(args, "obstacle-forward"):
        node.recover_stand()
        return True

    print("[stage4] STATE obstacle shift return", flush=True)
    # 不再用固定时间返回；闭环回到第一次横移前的横向轨迹。
    node.return_lateral_by_odom(
        odom_reference,
        outward_offset,
        outward_vy,
        args.obstacle_side_speed,
        args.obstacle_return_tolerance,
        args.obstacle_return_timeout,
    )
    node.recover_stand()
    print("[stage4] lane %d blue-obstacle branch complete" % args.lane,
          flush=True)
    return True


def traverse_height_bar(node, detector, args):
    """启动长周期低位姿，侧雷达确认离开后立即中断并站立。"""
    low_action = LowProfileForwardAction(
        cycles=args.low_cycles,
        speed=args.low_speed,
        body_offset_z=args.low_body_offset_z,
    ).start()
    action_code = None
    pending_error = None
    try:
        def ensure_action_running():
            return_code = low_action.poll()
            if return_code is not None:
                raise RuntimeError(
                    "low-profile action ended before bar exit, code=%d" %
                    return_code)

        detector.wait_height_bar_passage(
            args.bar_passage_timeout,
            heartbeat=ensure_action_running,
        )
    except BaseException as error:
        # 无论是识别超时还是 Ctrl+C，都先停低位姿再进行站立恢复。
        pending_error = error
    finally:
        action_code = low_action.interrupt()
        node.stop()
        if action_code == 24:
            raise LiftedProtectionError(
                "low-profile controller reported 3024; keep all four feet "
                "supported and recover manually")
    node.recover_stand()
    if pending_error is not None:
        raise pending_error


def run_standing_target_scan(node, detector, args):
    """恢复正常站立并保持静止，直接识别目标和读取前方雷达。"""
    node.recover_stand()
    node.stop()
    try:
        target = detector.detect_targets(
            args.target_timeout,
            heartbeat=lambda: node.publish_velocity(0.0, 0.0))
        front_distance = detector.front_average_distance(
            half_width_deg=args.front_half_angle,
            scan_count=args.front_scan_count,
        )
        node.stop()
        return target, front_distance
    except Exception:
        node.stop()
        raise


def run(args):
    rclpy.init()
    node = Stage4LaneNode(args.namespace, args.rate)
    detector = Stage4DetectionAPI(
        node, args.namespace, args.confirm_frames,
        obstacle_confirm_frames=args.obstacle_confirm_frames,
        voice=not args.no_voice)
    allow_final_recovery = True
    try:
        node.wait_core_services()
        validate_bms(node.read_bms(), args.minimum_soc)
        status = node.wait_first_status()
        node.validate_status(status, allow_transition=True)
        print("[preflight] " + node.status_line(status), flush=True)
        detector.start_camera()
        detector.wait_sensors()
        node.wait_odom()
        node.recover_stand()

        # 第 1 部分：第一道正常前进，判断限高杆/障碍物。
        print("[stage4] STATE first lane approach", flush=True)
        hazard = approach_first_hazard(node, detector, args)
        print("[stage4] first hazard=%s" % hazard, flush=True)
        if reached_stop_stage(args, "first-detection"):
            node.recover_stand()
            return 0
        if hazard == "obstacle":
            run_obstacle_bypass(node, detector, args)
            return 0
        if hazard != "height_bar":
            raise RuntimeError("unknown hazard type: %s" % hazard)

        # 第 2 部分：低位姿通过第一个限高杆。
        print("[stage4] STATE first height-bar traversal", flush=True)
        traverse_height_bar(node, detector, args)
        if reached_stop_stage(args, "first-bar"):
            return 0

        # 第 3 部分：正常站立静止时识别目标，并测量前方平均距离。
        print("[stage4] STATE standing target scan and front lidar", flush=True)
        target, front_distance = run_standing_target_scan(
            node, detector, args)
        advance_distance = max(0.0, front_distance - args.front_clearance)
        if advance_distance > args.max_front_advance:
            print("[stage4] front advance clamped %.3f -> %.3fm" % (
                advance_distance, args.max_front_advance), flush=True)
            advance_distance = args.max_front_advance
        print("[stage4] target=%s front=%.3fm advance=%.3fm" % (
            target, front_distance, advance_distance), flush=True)
        if reached_stop_stage(args, "target-scan"):
            return 0

        # 第 4 部分：按“雷达平均距离 - 1 m”前进。
        print("[stage4] STATE front advance", flush=True)
        node.drive_distance(advance_distance, args.front_speed, "front advance")
        node.recover_stand()
        if reached_stop_stage(args, "front-advance"):
            return 0

        # 第 5 部分：使用航向角闭环掉头 180 度。
        print("[stage4] STATE turn around", flush=True)
        node.turn_around(args.turn_speed)
        node.recover_stand()
        if reached_stop_stage(args, "turn"):
            return 0

        # 第 6 部分：再次检测限高杆并低位姿通过。
        print("[stage4] STATE second height-bar approach", flush=True)
        approach_second_bar(node, detector, args)
        traverse_height_bar(node, detector, args)
        if reached_stop_stage(args, "second-bar"):
            return 0

        # 第 7 部分：恢复站立后以 1 m/s 完成最后 2 m。
        print("[stage4] STATE final 2m advance", flush=True)
        node.drive_distance(args.final_distance, args.final_speed, "final advance")
        node.recover_stand()
        print("[stage4] lane 1 height-bar branch complete", flush=True)
        return 0
    except KeyboardInterrupt:
        print("\n[stage4] Ctrl+C received", file=sys.stderr, flush=True)
        return 130
    except LiftedProtectionError as error:
        allow_final_recovery = False
        print("[stage4] protected stop: %s" % error,
              file=sys.stderr, flush=True)
        print("[stage4] automatic recovery stand is suppressed",
              file=sys.stderr, flush=True)
        return 24
    except RuntimeError as error:
        print("[stage4] stopped: %s" % error, file=sys.stderr, flush=True)
        return 1
    finally:
        node.stop()
        if allow_final_recovery:
            try:
                node.send_motion(RECOVERY_STAND, 5.0)
            except Exception as error:
                print("[stage4] final recovery request failed: %s" % error,
                      file=sys.stderr, flush=True)
        detector.destroy()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        validate_args(args)
    except (ValueError, RuntimeError) as error:
        print("[stage4] invalid configuration: %s" % error,
              file=sys.stderr, flush=True)
        return 2
    print_plan(args)
    if not args.confirm:
        print("[stage4] validation only; no motion sent", flush=True)
        return 0
    if args.authorization != AUTHORIZATION:
        print("[stage4] physical execution requires --authorization %s" %
              AUTHORIZATION, file=sys.stderr, flush=True)
        return 2
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
