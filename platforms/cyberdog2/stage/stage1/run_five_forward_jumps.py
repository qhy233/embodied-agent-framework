#!/usr/bin/env python3
"""Run five vendor forward jumps without pre-jump pose adjustment."""

import argparse
import sys
import time

import rclpy
from protocol.srv import MotionResultCmd
from rclpy.node import Node


DEFAULT_NS = "/mi_desktop_48_b0_2d_7a_ff_fe"
AUTHORIZATION = "RUN-STAGE1-FIVE-JUMPS"
FORWARD_JUMP_60CM = 132
RECOVERY_STAND = 111


class FiveJumpNode(Node):
    def __init__(self, namespace):
        Node.__init__(self, "stage1_five_forward_jumps")
        namespace = namespace.rstrip("/")
        self.motion_client = self.create_client(
            MotionResultCmd, namespace + "/motion_result_cmd")

    def send_motion(self, motion_id, timeout):
        if not self.motion_client.wait_for_service(timeout_sec=5.0):
            raise RuntimeError("motion_result_cmd service is unavailable")
        request = MotionResultCmd.Request()
        request.motion_id = motion_id
        request.cmd_source = MotionResultCmd.Request.APP
        request.duration = 0
        future = self.motion_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout)
        if not future.done() or future.result() is None:
            raise RuntimeError("motion %d timed out" % motion_id)
        response = future.result()
        print("[five-jump] motion=%d result=%s code=%d returned=%d" % (
            motion_id, response.result, response.code, response.motion_id),
            flush=True)
        if not response.result:
            raise RuntimeError(
                "motion %d rejected: code=%d" % (motion_id, response.code))


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Five motion-132 jumps with no pre-jump adjustment")
    parser.add_argument("--namespace", default=DEFAULT_NS)
    parser.add_argument("--jumps", type=int, default=5)
    parser.add_argument("--settle-time", type=float, default=2.5,
                        help="stand stabilization time after each jump")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--authorization", default="")
    args = parser.parse_args(argv)
    if args.jumps != 5:
        parser.error("--jumps must be 5 for the stage-1 sequence")
    if not 1.0 <= args.settle_time <= 5.0:
        parser.error("--settle-time must be in [1.0, 5.0]")
    return args


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    print("[five-jump] sequence=132 -> 111, repeated 5 times", flush=True)
    print("[five-jump] no initial turn, backward adjustment or stand command",
          flush=True)
    print("[five-jump] settle-time=%.2fs" % args.settle_time, flush=True)
    if not args.confirm:
        print("[five-jump] validation only; no motion sent", flush=True)
        return 0
    if args.authorization != AUTHORIZATION:
        print("[five-jump] physical execution requires --authorization %s" %
              AUTHORIZATION, file=sys.stderr, flush=True)
        return 2

    rclpy.init(args=None)
    node = FiveJumpNode(args.namespace)
    result = 0
    try:
        for index in range(5):
            print("[five-jump] jump %d/5" % (index + 1), flush=True)
            node.send_motion(FORWARD_JUMP_60CM, timeout=8.0)
            print("[five-jump] stabilize after jump %d/5" % (index + 1),
                  flush=True)
            node.send_motion(RECOVERY_STAND, timeout=8.0)
            time.sleep(args.settle_time)
        print("[five-jump] sequence complete", flush=True)
    except KeyboardInterrupt:
        print("\n[five-jump] Ctrl+C received", flush=True)
        result = 130
    except Exception as error:
        print("[five-jump] error: %s" % error, file=sys.stderr, flush=True)
        result = 1
    finally:
        try:
            node.send_motion(RECOVERY_STAND, timeout=8.0)
        except Exception as error:
            print("[five-jump] final recovery failed: %s" % error,
                  file=sys.stderr, flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return result


if __name__ == "__main__":
    raise SystemExit(main())
