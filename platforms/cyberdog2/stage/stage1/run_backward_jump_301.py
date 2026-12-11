#!/usr/bin/env python3
"""Conservative signed-speed test for vendor motion 301."""

import argparse
import sys
import time

import rclpy
from protocol.msg import MotionServoCmd
from protocol.srv import MotionResultCmd
from rclpy.node import Node


DEFAULT_NS = "/mi_desktop_48_b0_2d_7a_ff_fe"
AUTHORIZATION = "RUN-BACKWARD-JUMP-301"
JUMP_BACK_AND_FORTH = 301
RECOVERY_STAND = 111


class BackwardJumpNode(Node):
    def __init__(self, namespace):
        Node.__init__(self, "stage1_backward_jump_301")
        namespace = namespace.rstrip("/")
        self.publisher = self.create_publisher(
            MotionServoCmd, namespace + "/motion_servo_cmd", 10)
        self.motion_client = self.create_client(
            MotionResultCmd, namespace + "/motion_result_cmd")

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
            raise RuntimeError("recovery stand rejected: code=%d" % response.code)
        print("[jump301] recovery stand accepted", flush=True)

    @staticmethod
    def command(command_type, speed=0.0):
        message = MotionServoCmd()
        message.motion_id = JUMP_BACK_AND_FORTH
        message.cmd_type = command_type
        message.cmd_source = MotionServoCmd.APP
        message.vel_des = [float(speed), 0.0, 0.0]
        message.rpy_des = [0.0, 0.0, 0.0]
        # Keep the vertical and foot-height defaults from vendor preset 301.
        message.pos_des = [0.0, 0.0, 0.2]
        message.acc_des = [0.0] * 6
        message.ctrl_point = [0.0, 0.0, 0.0]
        message.foot_pose = [0.0] * 6
        message.step_height = [0.05, 0.05]
        return message

    def run_timed(self, speed, duration):
        deadline = time.monotonic() + duration
        while rclpy.ok() and time.monotonic() < deadline:
            self.publisher.publish(self.command(
                MotionServoCmd.SERVO_START, speed))
            time.sleep(0.05)

    def stop(self):
        for _ in range(10):
            self.publisher.publish(self.command(MotionServoCmd.SERVO_START))
            time.sleep(0.03)
        for _ in range(4):
            self.publisher.publish(self.command(MotionServoCmd.SERVO_END))
            time.sleep(0.03)
        print("[jump301] stopped", flush=True)


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Test vendor motion 301 with signed x velocity")
    parser.add_argument("--namespace", default=DEFAULT_NS)
    parser.add_argument("--speed", type=float, default=-0.10,
                        help="signed x speed: positive forward, negative backward")
    parser.add_argument("--duration", type=float, default=1.0)
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--authorization", default="")
    args = parser.parse_args(argv)
    if not 0.02 <= abs(args.speed) <= 0.15:
        parser.error("absolute --speed must be in [0.02, 0.15]")
    if not 0.2 <= args.duration <= 3.0:
        parser.error("--duration must be in [0.2, 3.0]")
    return args


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    direction = "forward" if args.speed > 0.0 else "backward"
    print("[jump301] motion=301 vx=%+.2fm/s direction=%s duration=%.2fs" % (
        args.speed, direction, args.duration), flush=True)
    print("[jump301] continuous hop test; not fixed 30/60cm jump", flush=True)
    if not args.confirm:
        print("[jump301] validation only; no motion sent", flush=True)
        return 0
    if args.authorization != AUTHORIZATION:
        print("[jump301] physical execution requires --authorization %s" %
              AUTHORIZATION, file=sys.stderr, flush=True)
        return 2

    rclpy.init(args=None)
    node = BackwardJumpNode(args.namespace)
    result = 0
    try:
        node.recovery_stand()
        time.sleep(1.0)
        print("[jump301] starting in 3 seconds; clear the area", flush=True)
        for count in (3, 2, 1):
            print("[jump301] %d" % count, flush=True)
            time.sleep(1.0)
        node.run_timed(args.speed, args.duration)
    except KeyboardInterrupt:
        print("\n[jump301] Ctrl+C received", flush=True)
        result = 130
    except Exception as error:
        print("[jump301] error: %s" % error, file=sys.stderr, flush=True)
        result = 1
    finally:
        node.stop()
        try:
            node.recovery_stand()
        except Exception as error:
            print("[jump301] final recovery failed: %s" % error,
                  file=sys.stderr, flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return result


if __name__ == "__main__":
    raise SystemExit(main())
