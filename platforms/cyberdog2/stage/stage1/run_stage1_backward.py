#!/usr/bin/env python3
"""Stage 1: turn 180 degrees, move backward 2.9 m, then turn right 90 degrees."""

import argparse
import sys
import time

import rclpy
from protocol.msg import MotionServoCmd
from protocol.srv import MotionResultCmd
from rclpy.node import Node


DEFAULT_NS = "/mi_desktop_48_b0_2d_7a_ff_fe"
AUTHORIZATION = "RUN-STAGE1-BACKWARD"
WALK_SLOW = 303                  # 可选步态：303 慢速行走
WALK_MEDIUM = 308                # 可选步态：308 中速行走
DEFAULT_WALK_MOTION_ID = 308     # 第一关默认步态
FIRST_TURN_DURATION = 7.40       # 第一次原地转 180 度的固定时间（秒）
FINAL_RIGHT_DURATION = 3.50      # 第二次原地右转 90 度的固定时间（秒）
WALK_NAMES = {
    WALK_SLOW: "slow",
    WALK_MEDIUM: "medium",
}
RECOVERY_STAND = 111
BACKWARD_DISTANCE = 2.9


class Stage1Node(Node):
    def __init__(self, namespace, walk_motion_id):
        Node.__init__(self, "stage1_turn_and_backward")
        self.walk_motion_id = int(walk_motion_id)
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
            raise RuntimeError(
                "recovery stand rejected: code=%d" % response.code)
        print("[stage1] recovery stand accepted", flush=True)

    def message(self, command_type, vx=0.0, wz=0.0):
        command = MotionServoCmd()
        command.motion_id = self.walk_motion_id
        command.cmd_type = command_type
        command.cmd_source = MotionServoCmd.APP
        command.vel_des = [float(vx), 0.0, float(wz)]
        command.step_height = [0.05, 0.05]
        return command

    def move_timed(self, duration, vx=0.0, wz=0.0):
        deadline = time.monotonic() + duration
        while rclpy.ok() and time.monotonic() < deadline:
            self.publisher.publish(self.message(
                MotionServoCmd.SERVO_START, vx=vx, wz=wz))
            time.sleep(0.05)

    def stop(self):
        zero = self.message(MotionServoCmd.SERVO_START)
        end = self.message(MotionServoCmd.SERVO_END)
        for _ in range(12):
            self.publisher.publish(zero)
            time.sleep(0.03)
        for _ in range(3):
            self.publisher.publish(end)
            time.sleep(0.03)
        print("[stage1] stopped", flush=True)


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Stage 1 fixed turn and backward run")
    parser.add_argument("--namespace", default=DEFAULT_NS)
    parser.add_argument("--turn-speed", type=float, default=-0.50,
                        help="simple_turn convention; negative is CCW")
    parser.add_argument("--final-right-speed", type=float, default=0.50,
                        help="positive simple_turn speed for the final right turn")
    parser.add_argument("--backward-speed", type=float, default=0.15,
                        help="positive speed magnitude in m/s; duration is 2.9m/speed")
    parser.add_argument("--walk-motion-id", type=int,
                        choices=(WALK_SLOW, WALK_MEDIUM),
                        default=DEFAULT_WALK_MOTION_ID,
                        help="303 slow or 308 medium (default)")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--authorization", default="")
    args = parser.parse_args(argv)
    args.turn_duration = FIRST_TURN_DURATION
    args.final_right_duration = FINAL_RIGHT_DURATION
    if not 0.10 <= abs(args.turn_speed) <= 0.50:
        parser.error("absolute --turn-speed must be in [0.10, 0.50]")
    if not 0.10 <= args.final_right_speed <= 0.50:
        parser.error("--final-right-speed must be in [0.10, 0.50]")
    if not 0.02 <= args.backward_speed <= 0.30:
        parser.error("--backward-speed must be in [0.02, 0.30]")
    return args


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    # 与 simple_turn.py 和第四关一致：用户转向参数与 ROS yaw 符号相反。
    turn_wz = -args.turn_speed
    final_right_wz = -args.final_right_speed
    backward_vx = -args.backward_speed
    backward_duration = BACKWARD_DISTANCE / args.backward_speed
    print("[stage1] turn input=%+.2frad/s ROS wz=%+.2f duration=%.2fs" % (
        args.turn_speed, turn_wz, args.turn_duration), flush=True)
    print("[stage1] backward distance=%.2fm speed=%.2fm/s duration=%.2fs" % (
        BACKWARD_DISTANCE, backward_vx, backward_duration), flush=True)
    print("[stage1] walk motion=%d (%s) step_height=0.05m" % (
        args.walk_motion_id, WALK_NAMES[args.walk_motion_id]),
        flush=True)
    print("[stage1] final right turn input=+%.2frad/s ROS wz=%+.2f duration=%.2fs" % (
        args.final_right_speed, final_right_wz, args.final_right_duration),
        flush=True)
    if not args.confirm:
        print("[stage1] validation only; no motion sent", flush=True)
        return 0
    if args.authorization != AUTHORIZATION:
        print("[stage1] physical execution requires --authorization %s" %
              AUTHORIZATION, file=sys.stderr, flush=True)
        return 2

    rclpy.init(args=None)
    node = Stage1Node(args.namespace, args.walk_motion_id)
    result = 0
    try:
        node.recovery_stand()
        time.sleep(0.8)
        print("[stage1] turning 180 degrees", flush=True)
        node.move_timed(args.turn_duration, wz=turn_wz)
        node.stop()
        time.sleep(0.5)
        print("[stage1] walking backward", flush=True)
        node.move_timed(backward_duration, vx=backward_vx)
        node.stop()
        time.sleep(0.5)
        print("[stage1] final right turn 90 degrees", flush=True)
        node.move_timed(args.final_right_duration, wz=final_right_wz)
    except KeyboardInterrupt:
        print("\n[stage1] Ctrl+C received", flush=True)
        result = 130
    except Exception as error:
        print("[stage1] error: %s" % error, file=sys.stderr, flush=True)
        result = 1
    finally:
        node.stop()
        try:
            node.recovery_stand()
        except Exception as error:
            print("[stage1] final recovery failed: %s" % error,
                  file=sys.stderr, flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return result


if __name__ == "__main__":
    raise SystemExit(main())
