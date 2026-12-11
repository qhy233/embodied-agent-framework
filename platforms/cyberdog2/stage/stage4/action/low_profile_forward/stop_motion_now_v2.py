#!/usr/bin/env python3
"""Stop velocity/servo commands; fixed-action interruption is explicit."""

import argparse
import time

import rclpy
from geometry_msgs.msg import Twist
from protocol.msg import MotionServoCmd
from protocol.srv import MotionResultCmd
from rclpy.node import Node


DEFAULT_NS = "/mi_desktop_48_b0_2d_7a_ff_fe"


class Stopper(Node):
    def __init__(self, namespace):
        Node.__init__(self, "competition_motion_stopper_v2")
        ns = namespace.rstrip("/")
        self.velocity_publisher = self.create_publisher(Twist, ns + "/cmd_vel", 10)
        self.servo_publisher = self.create_publisher(
            MotionServoCmd, ns + "/motion_servo_cmd", 10)
        self.motion_client = self.create_client(
            MotionResultCmd, ns + "/motion_result_cmd")

    def publish_soft_stop(self, repeats):
        zero = Twist()
        servo = MotionServoCmd()
        servo.motion_id = 303
        servo.cmd_type = MotionServoCmd.SERVO_END
        servo.cmd_source = MotionServoCmd.APP
        servo.vel_des = [0.0, 0.0, 0.0]
        servo.rpy_des = [0.0, 0.0, 0.0]
        servo.pos_des = [0.0, 0.0, 0.0]
        servo.step_height = [0.0, 0.0]
        for _ in range(repeats):
            self.velocity_publisher.publish(zero)
            self.servo_publisher.publish(servo)
            time.sleep(0.05)

    def dispatch_fixed_motion(self, motion_id, wait_seconds):
        if not self.motion_client.wait_for_service(timeout_sec=2.0):
            print("[stop] motion_result_cmd unavailable")
            return False
        request = MotionResultCmd.Request()
        request.motion_id = motion_id
        request.cmd_source = MotionResultCmd.Request.APP
        request.duration = 0
        future = self.motion_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=wait_seconds)
        if not future.done():
            print("[stop] motion %d dispatched; response still pending" % motion_id)
            return True
        response = future.result()
        print("[stop] motion=%d result=%s code=%d" % (
            motion_id, response.result, response.code))
        return bool(response.result)


def main():
    parser = argparse.ArgumentParser(description="Immediate CyberDog motion stop")
    parser.add_argument("--namespace", default=DEFAULT_NS)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument(
        "--recover-stand",
        action="store_true",
        help="also interrupt a fixed crawl/action with recovery stand 111",
    )
    parser.add_argument(
        "--hard-estop",
        action="store_true",
        help="send sticky emergency-stop motion 0; may make the robot collapse",
    )
    args = parser.parse_args()
    if args.repeats < 1 or args.repeats > 100:
        raise SystemExit("--repeats must be in [1, 100]")

    rclpy.init()
    node = Stopper(args.namespace)
    try:
        node.publish_soft_stop(args.repeats)
        if args.hard_estop:
            node.dispatch_fixed_motion(0, 2.0)
        elif args.recover_stand:
            node.dispatch_fixed_motion(111, 3.0)
        else:
            print("[stop] soft stop sent")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

