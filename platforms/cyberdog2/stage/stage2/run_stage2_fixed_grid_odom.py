#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 2 fixed-grid route with odometry-closed-loop segment distances."""

import argparse
import math
import sys
import time

import rclpy
from nav_msgs.msg import Odometry
from protocol.msg import MotionServoCmd
from protocol.srv import MotionResultCmd
from rclpy.node import Node
import run_stage2_fixed_grid as timed_grid

from run_stage2_fixed_grid import (
    DEFAULT_NS,
    RECOVERY_STAND,
)


AUTHORIZATION = "RUN-STAGE2-FIXED-GRID-ODOM"

# 里程计版恢复到第一版固定路线参数，不跟随定时版的现场调参。
DEFAULT_WALK_MOTION_ID = 308          # 默认正常行走步态（308：中速行走）
ODOM_FIRST_ROW_DISTANCE = 0.45       # 起点到第 1 排的纵向距离（米）
ODOM_ROW_SPACING = 0.70              # 相邻两排球之间的纵向距离（米）
ODOM_COLUMN_1_OFFSET = 0.50          # 第 1 列撞球及返回中线的单程横移距离（米）
ODOM_COLUMN_2_OFFSET = 0.55          # 第 2 列撞球及返回中线的单程横移距离（米）
ODOM_COLUMN_3_OFFSET = 0.55          # 第 3 列撞球及返回中线的单程横移距离（米）
ODOM_COLUMN_4_OFFSET = 0.55          # 第 4 列撞球及返回中线的单程横移距离（米）
ODOM_GROUP_SPACING = 2.50            # 1/2 列中线到 3/4 列中线的左移距离（米）
ODOM_FIRST_GROUP_EXIT_EXTRA = -0.10  # 完成第 1/2 列后额外倒退的距离（米）
ODOM_LAST_ROW = 4                    # 球阵最后一排的排号
ODOM_FINAL_EXIT_DISTANCE = 0.50      # 到达最后一排后继续前进的距离（米）
YAW_KP = 1.50                        # 行走和原地校正时的航向比例增益
YAW_MAX_WZ = 0.20                    # 航向校正允许的最大角速度（弧度/秒）
YAW_MIN_WZ = 0.06                    # 原地校正克服静止死区的最小角速度（弧度/秒）
YAW_TOLERANCE_DEG = 2.00             # 每段结束后允许的航向误差（度）
YAW_CONFIRM_SAMPLES = 3              # 原地校正达标所需的连续里程计帧数
YAW_CORRECTION_TIMEOUT = 6.00        # 每次原地航向校正的最长时间（秒）


def build_odom_route(rows, speed):
    """复用定时版的路线逻辑，但固定使用里程计第一版参数。"""
    names_and_values = {
        "FIRST_ROW_DISTANCE": ODOM_FIRST_ROW_DISTANCE,
        "ROW_SPACING": ODOM_ROW_SPACING,
        "COLUMN_OFFSETS": {
            1: ODOM_COLUMN_1_OFFSET,
            2: ODOM_COLUMN_2_OFFSET,
            3: ODOM_COLUMN_3_OFFSET,
            4: ODOM_COLUMN_4_OFFSET,
        },
        "GROUP_SPACING": ODOM_GROUP_SPACING,
        "FIRST_GROUP_EXIT_EXTRA": ODOM_FIRST_GROUP_EXIT_EXTRA,
        "LAST_ROW": ODOM_LAST_ROW,
        "FINAL_EXIT_DISTANCE": ODOM_FINAL_EXIT_DISTANCE,
    }
    saved_values = {}
    try:
        for name, value in names_and_values.items():
            saved_values[name] = getattr(timed_grid, name)
            setattr(timed_grid, name, value)
        return timed_grid.build_route(rows, speed)
    finally:
        for name, value in saved_values.items():
            setattr(timed_grid, name, value)


def yaw_from_quaternion(q):
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def wrap_to_pi(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class Stage2OdomGridNode(Node):
    def __init__(self, namespace, walk_motion_id, rate, odom_timeout,
                 distance_tolerance, timeout_scale, timeout_extra,
                 yaw_kp, yaw_max_wz, yaw_min_wz, yaw_tolerance_deg,
                 yaw_confirm_samples, yaw_correction_timeout):
        Node.__init__(self, "stage2_fixed_grid_odom")
        self.walk_motion_id = int(walk_motion_id)
        self.period = 1.0 / float(rate)
        self.odom_timeout = float(odom_timeout)
        self.distance_tolerance = float(distance_tolerance)
        self.timeout_scale = float(timeout_scale)
        self.timeout_extra = float(timeout_extra)
        self.yaw_kp = float(yaw_kp)
        self.yaw_max_wz = float(yaw_max_wz)
        self.yaw_min_wz = float(yaw_min_wz)
        self.yaw_tolerance = math.radians(float(yaw_tolerance_deg))
        self.yaw_confirm_samples = int(yaw_confirm_samples)
        self.yaw_correction_timeout = float(yaw_correction_timeout)
        namespace = namespace.rstrip("/")
        self.publisher = self.create_publisher(
            MotionServoCmd, namespace + "/motion_servo_cmd", 10)
        self.motion_client = self.create_client(
            MotionResultCmd, namespace + "/motion_result_cmd")
        self.create_subscription(
            Odometry, namespace + "/odom_out", self._on_odom, 10)
        self.odom_pose = None
        self.odom_time = 0.0
        self.odom_count = 0

    def _on_odom(self, message):
        pose = message.pose.pose
        self.odom_pose = (
            float(pose.position.x),
            float(pose.position.y),
            yaw_from_quaternion(pose.orientation),
        )
        self.odom_time = time.monotonic()
        self.odom_count += 1

    def wait_odom(self, require_new=False):
        initial_count = self.odom_count
        deadline = time.monotonic() + self.odom_timeout
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.odom_pose is None:
                continue
            if require_new and self.odom_count <= initial_count:
                continue
            if time.monotonic() - self.odom_time <= self.odom_timeout:
                return self.odom_pose
        raise RuntimeError("odom_out is unavailable or stale")

    def message(self, command_type, vx=0.0, vy=0.0, wz=0.0):
        command = MotionServoCmd()
        command.motion_id = self.walk_motion_id
        command.cmd_type = command_type
        command.cmd_source = MotionServoCmd.APP
        command.vel_des = [float(vx), float(vy), float(wz)]
        command.step_height = [0.05, 0.05]
        return command

    def recovery_stand(self):
        if not self.motion_client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError("motion_result_cmd service is unavailable")
        request = MotionResultCmd.Request()
        request.motion_id = RECOVERY_STAND
        request.cmd_source = MotionResultCmd.Request.APP
        request.duration = 0
        future = self.motion_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=8.0)
        if not future.done() or future.result() is None:
            raise RuntimeError("recovery stand timed out")
        response = future.result()
        if not response.result:
            raise RuntimeError(
                "recovery stand rejected: code=%d" % response.code)
        print("[stage2-odom] recovery stand accepted", flush=True)

    @staticmethod
    def _segment_progress(segment, reference, current):
        x_ref, y_ref, yaw_ref = reference
        x_now, y_now, _ = current
        dx = x_now - x_ref
        dy = y_now - y_ref
        if abs(segment.vx) > 1e-9:
            # 段起点机身前向在 odom 坐标系中的投影。
            projected = math.cos(yaw_ref) * dx + math.sin(yaw_ref) * dy
            return projected if segment.vx > 0.0 else -projected
        # 段起点机身左向在 odom 坐标系中的投影。
        projected = -math.sin(yaw_ref) * dx + math.cos(yaw_ref) * dy
        return projected if segment.vy > 0.0 else -projected

    def yaw_command(self, target_yaw, current_yaw, use_minimum=False):
        error = wrap_to_pi(target_yaw - current_yaw)
        command = max(-self.yaw_max_wz,
                      min(self.yaw_max_wz, self.yaw_kp * error))
        if use_minimum and abs(error) > self.yaw_tolerance:
            command = math.copysign(max(abs(command), self.yaw_min_wz), error)
        return command, error

    def correct_yaw(self, target_yaw, label):
        """每段之间检查并恢复整关初始航向。"""
        current = self.wait_odom(require_new=True)
        _, initial_error = self.yaw_command(target_yaw, current[2])
        if abs(initial_error) <= self.yaw_tolerance:
            print("[stage2-odom] %s yaw check pass error=%+.2fdeg" % (
                label, math.degrees(initial_error)), flush=True)
            return False

        deadline = time.monotonic() + self.yaw_correction_timeout
        confirmed = 0
        last_log = 0.0
        final_error = initial_error
        try:
            while rclpy.ok():
                rclpy.spin_once(self, timeout_sec=min(0.05, self.period))
                now = time.monotonic()
                if now - self.odom_time > self.odom_timeout:
                    raise RuntimeError(
                        "odom_out became stale during yaw correction")
                wz, final_error = self.yaw_command(
                    target_yaw, self.odom_pose[2], use_minimum=True)
                if abs(final_error) <= self.yaw_tolerance:
                    confirmed += 1
                    wz = 0.0
                else:
                    confirmed = 0
                if confirmed >= self.yaw_confirm_samples:
                    break
                if now >= deadline:
                    raise RuntimeError(
                        "%s yaw correction timeout at error=%+.2fdeg" % (
                            label, math.degrees(final_error)))
                self.publisher.publish(self.message(
                    MotionServoCmd.SERVO_START, wz=wz))
                if now - last_log >= 0.4:
                    print("[stage2-odom] %s yaw error=%+.2fdeg wz=%+.3f" % (
                        label, math.degrees(final_error), wz), flush=True)
                    last_log = now
                time.sleep(max(0.0, self.period - 0.01))
        finally:
            self.stop()
        print("[stage2-odom] %s yaw corrected error=%+.2fdeg" % (
            label, math.degrees(final_error)), flush=True)
        return True

    def move(self, segment, route_yaw):
        current = self.wait_odom(require_new=True)
        # 每段位移都投影到整关开始时的固定航向轴，
        # 不使用已经发生小量漂移的当前机身方向。
        reference = (current[0], current[1], route_yaw)
        estimated_duration = segment.distance / segment.speed
        safety_timeout = (
            estimated_duration * self.timeout_scale + self.timeout_extra)
        deadline = time.monotonic() + safety_timeout
        progress = 0.0
        last_log = 0.0

        print("[stage2-odom] reference x=%.3f y=%.3f fixed_yaw=%.1fdeg" % (
            reference[0], reference[1], math.degrees(reference[2])),
            flush=True)
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=min(0.05, self.period))
            now = time.monotonic()
            if now - self.odom_time > self.odom_timeout:
                raise RuntimeError("odom_out became stale during movement")
            progress = self._segment_progress(
                segment, reference, self.odom_pose)
            if progress >= segment.distance - self.distance_tolerance:
                break
            if now >= deadline:
                raise RuntimeError(
                    "%s odom timeout at %.3f/%.3fm" % (
                        segment.label, progress, segment.distance))
            wz, yaw_error = self.yaw_command(
                route_yaw, self.odom_pose[2])
            self.publisher.publish(self.message(
                MotionServoCmd.SERVO_START,
                vx=segment.vx, vy=segment.vy, wz=wz))
            if now - last_log >= 0.5:
                print("[stage2-odom] %s %.3f/%.3fm yaw_error=%+.2fdeg "
                      "wz=%+.3f" % (
                          segment.label, progress, segment.distance,
                          math.degrees(yaw_error), wz), flush=True)
                last_log = now
            time.sleep(max(0.0, self.period - 0.01))

        print("[stage2-odom] segment reached %.3f/%.3fm" % (
            progress, segment.distance), flush=True)

    def stop(self):
        zero = self.message(MotionServoCmd.SERVO_START)
        end = self.message(MotionServoCmd.SERVO_END)
        for _ in range(12):
            self.publisher.publish(zero)
            rclpy.spin_once(self, timeout_sec=0.01)
            time.sleep(0.03)
        for _ in range(3):
            self.publisher.publish(end)
            time.sleep(0.03)


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Stage 2 fixed 4x4 grid route using odom distances")
    parser.add_argument(
        "rows", type=int, nargs=4, metavar=("COL1", "COL2", "COL3", "COL4"),
        help="orange-ball row (1..4) for columns 1..4")
    parser.add_argument("--namespace", default=DEFAULT_NS)
    parser.add_argument("--speed", type=float, default=0.20,
                        help="command speed; odom decides when each segment ends")
    parser.add_argument("--walk-motion-id", type=int,
                        choices=(303, 304, 305, 308),
                        default=DEFAULT_WALK_MOTION_ID)
    parser.add_argument("--rate", type=float, default=20.0)
    parser.add_argument("--settle-time", type=float, default=2.00)
    parser.add_argument("--distance-tolerance", type=float, default=0.015)
    parser.add_argument("--odom-timeout", type=float, default=1.50)
    parser.add_argument("--timeout-scale", type=float, default=2.50)
    parser.add_argument("--timeout-extra", type=float, default=5.00)
    parser.add_argument("--yaw-kp", type=float, default=YAW_KP)
    parser.add_argument("--yaw-max-wz", type=float, default=YAW_MAX_WZ)
    parser.add_argument("--yaw-min-wz", type=float, default=YAW_MIN_WZ)
    parser.add_argument("--yaw-tolerance-deg", type=float,
                        default=YAW_TOLERANCE_DEG)
    parser.add_argument("--yaw-confirm-samples", type=int,
                        default=YAW_CONFIRM_SAMPLES)
    parser.add_argument("--yaw-correction-timeout", type=float,
                        default=YAW_CORRECTION_TIMEOUT)
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--authorization", default="")
    args = parser.parse_args(argv)

    if sorted(args.rows) != [1, 2, 3, 4]:
        parser.error("COL1..COL4 must be a permutation of 1,2,3,4")
    if args.rows[0] in (1, 2):
        parser.error("column 1 row 1/2 is a guaranteed blue-ball cell")
    if args.rows[1] == 1:
        parser.error("column 2 row 1 is a guaranteed blue-ball cell")
    if not 0.02 <= args.speed <= 0.30:
        parser.error("--speed must be in [0.02, 0.30] m/s")
    if not 5.0 <= args.rate <= 50.0:
        parser.error("--rate must be in [5, 50] Hz")
    if not 0.0 <= args.settle_time <= 3.0:
        parser.error("--settle-time must be in [0, 3] seconds")
    if not 0.005 <= args.distance_tolerance <= 0.10:
        parser.error("--distance-tolerance must be in [0.005, 0.10] m")
    if not 0.20 <= args.odom_timeout <= 5.0:
        parser.error("--odom-timeout must be in [0.20, 5.0] seconds")
    if not 1.0 <= args.timeout_scale <= 10.0:
        parser.error("--timeout-scale must be in [1.0, 10.0]")
    if not 1.0 <= args.timeout_extra <= 30.0:
        parser.error("--timeout-extra must be in [1.0, 30.0] seconds")
    if not 0.1 <= args.yaw_kp <= 5.0:
        parser.error("--yaw-kp must be in [0.1, 5.0]")
    if not 0.02 <= args.yaw_max_wz <= 0.30:
        parser.error("--yaw-max-wz must be in [0.02, 0.30] rad/s")
    if not 0.0 <= args.yaw_min_wz <= args.yaw_max_wz:
        parser.error("--yaw-min-wz must be in [0, yaw-max-wz]")
    if not 0.2 <= args.yaw_tolerance_deg <= 10.0:
        parser.error("--yaw-tolerance-deg must be in [0.2, 10.0]")
    if not 1 <= args.yaw_confirm_samples <= 20:
        parser.error("--yaw-confirm-samples must be in [1, 20]")
    if not 1.0 <= args.yaw_correction_timeout <= 30.0:
        parser.error("--yaw-correction-timeout must be in [1, 30] seconds")
    return args


def print_plan(args, route):
    print("[stage2-odom] rows by columns 1..4: %s" % (
        " ".join(str(value) for value in args.rows)), flush=True)
    print("[stage2-odom] motion=%d speed=%.2fm/s; distance endpoint=/odom_out; "
          "no camera/lidar; hold one fixed yaw for whole route" % (
              args.walk_motion_id, args.speed), flush=True)
    print("[stage2-odom] tolerance=%.3fm odom_timeout=%.2fs "
          "pause=%.2fs" % (
              args.distance_tolerance, args.odom_timeout,
              args.settle_time), flush=True)
    print("[stage2-odom] yaw: continuous kp=%.2f max_wz=%.2f; "
          "check after every segment tolerance=%.2fdeg" % (
              args.yaw_kp, args.yaw_max_wz, args.yaw_tolerance_deg),
          flush=True)
    for index, segment in enumerate(route, 1):
        print("[stage2-odom] %02d/%02d %-52s "
              "vx=%+.2f vy=%+.2f distance=%.2fm estimated=%.2fs" % (
                  index, len(route), segment.label, segment.vx, segment.vy,
                  segment.distance, segment.duration), flush=True)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    route = build_odom_route(args.rows, args.speed)
    print_plan(args, route)
    if not args.confirm:
        print("[stage2-odom] validation only; no motion sent", flush=True)
        return 0
    if args.authorization != AUTHORIZATION:
        print("[stage2-odom] physical execution requires --authorization %s" %
              AUTHORIZATION, file=sys.stderr, flush=True)
        return 2

    rclpy.init(args=None)
    node = Stage2OdomGridNode(
        args.namespace, args.walk_motion_id, args.rate,
        args.odom_timeout, args.distance_tolerance,
        args.timeout_scale, args.timeout_extra,
        args.yaw_kp, args.yaw_max_wz, args.yaw_min_wz,
        args.yaw_tolerance_deg, args.yaw_confirm_samples,
        args.yaw_correction_timeout)
    result = 0
    try:
        node.wait_odom(require_new=True)
        node.recovery_stand()
        time.sleep(0.8)
        route_yaw = node.wait_odom(require_new=True)[2]
        print("[stage2-odom] fixed route yaw=%.2fdeg" %
              math.degrees(route_yaw), flush=True)
        for index, segment in enumerate(route, 1):
            print("[stage2-odom] execute %02d/%02d: %s" % (
                index, len(route), segment.label), flush=True)
            node.move(segment, route_yaw)
            node.stop()
            # 每一段前进、后退或横移结束后都执行 111，
            # 确保四足恢复标准站立姿态后再进入下一段。
            node.recovery_stand()
            if args.settle_time:
                time.sleep(args.settle_time)
            corrected = node.correct_yaw(
                route_yaw, "after segment %02d" % index)
            # 若本次检查真正执行了原地旋转，校正也算一段运动，
            # 在下一段平移前再保持原设定的静止时间。
            if corrected:
                node.recovery_stand()
                if args.settle_time:
                    time.sleep(args.settle_time)
        print("[stage2-odom] route complete beyond columns 3/4 final row",
              flush=True)
    except KeyboardInterrupt:
        print("\n[stage2-odom] Ctrl+C received", file=sys.stderr, flush=True)
        result = 130
    except Exception as error:
        print("[stage2-odom] error: %s" % error,
              file=sys.stderr, flush=True)
        result = 1
    finally:
        node.stop()
        try:
            node.recovery_stand()
        except Exception as error:
            print("[stage2-odom] final recovery failed: %s" % error,
                  file=sys.stderr, flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return result


if __name__ == "__main__":
    raise SystemExit(main())
