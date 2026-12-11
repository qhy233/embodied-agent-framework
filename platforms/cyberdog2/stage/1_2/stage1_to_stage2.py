#!/usr/bin/env python3
"""Odometry-closed-loop transition from the Stage 1 exit to Stage 2."""

import argparse
import math
import sys
import time

import rclpy
from nav_msgs.msg import Odometry
from protocol.msg import MotionServoCmd
from protocol.srv import MotionResultCmd
from rclpy.node import Node


DEFAULT_NS = "/mi_desktop_48_b0_2d_7a_ff_fe"
AUTHORIZATION = "RUN-STAGE1-TO-STAGE2"
WALK_MEDIUM = 308
RECOVERY_STAND = 111

SPEED = 0.20
FORWARD_DISTANCE = 0.70
LEFT_DISTANCE = 0.40
RATE_HZ = 20.0
ODOM_WAIT_TIMEOUT = 5.0
ODOM_STALE_TIMEOUT = 1.0
DISTANCE_TOLERANCE = 0.015
TIMEOUT_SCALE = 3.0
TIMEOUT_EXTRA = 5.0
YAW_KP = 1.50
YAW_MAX_WZ = 0.20


def wrap_to_pi(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def yaw_from_quaternion(q):
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class TransitionNode(Node):
    def __init__(self, namespace, walk_motion_id):
        Node.__init__(self, "stage1_to_stage2")
        self.walk_motion_id = int(walk_motion_id)
        namespace = namespace.rstrip("/")
        self.publisher = self.create_publisher(
            MotionServoCmd, namespace + "/motion_servo_cmd", 10)
        self.motion_client = self.create_client(
            MotionResultCmd, namespace + "/motion_result_cmd")
        self.create_subscription(
            Odometry, namespace + "/odom_out", self.odom_callback, 10)
        self.odom_x = None
        self.odom_y = None
        self.odom_yaw = None
        self.odom_time = 0.0
        self.period = 1.0 / RATE_HZ

    def odom_callback(self, message):
        self.odom_x = float(message.pose.pose.position.x)
        self.odom_y = float(message.pose.pose.position.y)
        self.odom_yaw = yaw_from_quaternion(message.pose.pose.orientation)
        self.odom_time = time.monotonic()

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
        print("[stage1-to-stage2] recovery stand accepted", flush=True)

    def wait_for_odom(self):
        deadline = time.monotonic() + ODOM_WAIT_TIMEOUT
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
            if (self.odom_x is not None and
                    time.monotonic() - self.odom_time <= ODOM_STALE_TIMEOUT):
                return
        raise RuntimeError("no fresh odom_out received")

    def move_odom(self, name, distance, reference_yaw, vx=0.0, vy=0.0):
        self.wait_for_odom()
        start_x = self.odom_x
        start_y = self.odom_y
        max_duration = distance / SPEED * TIMEOUT_SCALE + TIMEOUT_EXTRA
        deadline = time.monotonic() + max_duration
        last_log = 0.0

        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.01)
            if time.monotonic() - self.odom_time > ODOM_STALE_TIMEOUT:
                raise RuntimeError("odom_out became stale during " + name)

            dx = self.odom_x - start_x
            dy = self.odom_y - start_y
            forward = dx * math.cos(reference_yaw) + dy * math.sin(reference_yaw)
            left = -dx * math.sin(reference_yaw) + dy * math.cos(reference_yaw)
            progress = forward if vx > 0.0 else left
            if progress >= distance - DISTANCE_TOLERANCE:
                print("[stage1-to-stage2] %s reached %.3fm" %
                      (name, progress), flush=True)
                return

            yaw_error = wrap_to_pi(reference_yaw - self.odom_yaw)
            wz = max(-YAW_MAX_WZ, min(YAW_MAX_WZ, YAW_KP * yaw_error))
            self.publisher.publish(self.message(
                MotionServoCmd.SERVO_START, vx=vx, vy=vy, wz=wz))
            now = time.monotonic()
            if now - last_log >= 0.5:
                print("[stage1-to-stage2] %s progress=%.3f/%.3fm "
                      "yaw_error=%+.1fdeg" % (
                          name, progress, distance,
                          math.degrees(yaw_error)), flush=True)
                last_log = now
            time.sleep(max(0.0, self.period - 0.01))

        raise RuntimeError("%s odometry timeout" % name)

    def stop(self):
        zero = self.message(MotionServoCmd.SERVO_START)
        end = self.message(MotionServoCmd.SERVO_END)
        for _ in range(12):
            self.publisher.publish(zero)
            time.sleep(0.03)
        for _ in range(3):
            self.publisher.publish(end)
            time.sleep(0.03)


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Odom move 0.70m forward, then 0.40m left")
    parser.add_argument("--namespace", default=DEFAULT_NS)
    parser.add_argument("--walk-motion-id", type=int,
                        choices=(308,), default=WALK_MEDIUM)
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--authorization", default="")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    print("[stage1-to-stage2] odom forward=%.2fm, then left=%.2fm, "
          "speed=%.2fm/s" % (
              FORWARD_DISTANCE, LEFT_DISTANCE, SPEED), flush=True)
    print("[stage1-to-stage2] walk motion=%d; odom yaw hold enabled" %
          args.walk_motion_id, flush=True)
    if not args.confirm:
        print("[stage1-to-stage2] validation only; no motion sent", flush=True)
        return 0
    if args.authorization != AUTHORIZATION:
        print("[stage1-to-stage2] physical execution requires "
              "--authorization %s" % AUTHORIZATION,
              file=sys.stderr, flush=True)
        return 2

    rclpy.init(args=None)
    node = TransitionNode(args.namespace, args.walk_motion_id)
    result = 0
    try:
        node.recovery_stand()
        time.sleep(0.8)
        node.wait_for_odom()
        reference_yaw = node.odom_yaw
        print("[stage1-to-stage2] move forward 0.70m", flush=True)
        node.move_odom(
            "forward", FORWARD_DISTANCE, reference_yaw, vx=SPEED)
        node.stop()
        time.sleep(0.5)
        print("[stage1-to-stage2] move left 0.40m", flush=True)
        # CyberDog body coordinates: positive vy moves left.
        node.move_odom("left", LEFT_DISTANCE, reference_yaw, vy=SPEED)
    except KeyboardInterrupt:
        print("\n[stage1-to-stage2] Ctrl+C received",
              file=sys.stderr, flush=True)
        result = 130
    except Exception as error:
        print("[stage1-to-stage2] error: %s" % error,
              file=sys.stderr, flush=True)
        result = 1
    finally:
        node.stop()
        try:
            node.recovery_stand()
        except Exception as error:
            print("[stage1-to-stage2] final recovery failed: %s" % error,
                  file=sys.stderr, flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return result


if __name__ == "__main__":
    raise SystemExit(main())
