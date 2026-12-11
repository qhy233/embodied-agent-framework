#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 2 fixed route for the 4x4 ball grid (no perception or turning)."""

import argparse
import sys
import time

import rclpy
from protocol.msg import MotionServoCmd
from protocol.srv import MotionResultCmd
from rclpy.node import Node


DEFAULT_NS = "/mi_desktop_48_b0_2d_7a_ff_fe"
AUTHORIZATION = "RUN-STAGE2-FIXED-GRID"
RECOVERY_STAND = 111

DEFAULT_WALK_MOTION_ID = 308    # 默认正常行走步态（308：中速行走）
FIRST_ROW_DISTANCE = 0.45       # 起点到第 1 排的纵向距离（米）
ROW_SPACING = 0.64              # 相邻两排球之间的纵向距离（米）
COLUMN_1_OFFSET = 0.50          # 第 1 列撞球及返回中线的单程横移距离（米）
COLUMN_2_OFFSET = 0.65          # 第 2 列撞球及返回中线的单程横移距离（米）
COLUMN_3_OFFSET = 0.55          # 第 3 列撞球及返回中线的单程横移距离（米）
COLUMN_4_OFFSET = 0.60          # 第 4 列撞球及返回中线的单程横移距离（米）
GROUP_SPACING = 2.70            # 1/2 列中线到 3/4 列中线的左移距离（米）
FIRST_GROUP_EXIT_EXTRA = 0.50   # 完成第 1/2 列后多倒退的距离（米）
LAST_ROW = 4                    # 球阵最后一排的排号
FINAL_EXIT_DISTANCE = 0.50      # 到达最后一排后继续前进的距离（米）

COLUMN_OFFSETS = {              # 各列到球和返回中线的单程距离表
    1: COLUMN_1_OFFSET,
    2: COLUMN_2_OFFSET,
    3: COLUMN_3_OFFSET,
    4: COLUMN_4_OFFSET,
}


class RouteSegment(object):
    def __init__(self, label, vx=0.0, vy=0.0, distance=0.0):
        self.label = label
        self.vx = float(vx)
        self.vy = float(vy)
        self.distance = float(distance)

    @property
    def speed(self):
        return abs(self.vx) + abs(self.vy)

    @property
    def duration(self):
        return self.distance / self.speed


class Stage2FixedGridNode(Node):
    def __init__(self, namespace, walk_motion_id, rate):
        Node.__init__(self, "stage2_fixed_grid")
        self.walk_motion_id = int(walk_motion_id)
        self.period = 1.0 / float(rate)
        namespace = namespace.rstrip("/")
        self.publisher = self.create_publisher(
            MotionServoCmd, namespace + "/motion_servo_cmd", 10)
        self.motion_client = self.create_client(
            MotionResultCmd, namespace + "/motion_result_cmd")

    def message(self, command_type, vx=0.0, vy=0.0):
        command = MotionServoCmd()
        command.motion_id = self.walk_motion_id
        command.cmd_type = command_type
        command.cmd_source = MotionServoCmd.APP
        # 全程禁止转动：wz 始终为 0。
        command.vel_des = [float(vx), float(vy), 0.0]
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
        print("[stage2-grid] recovery stand accepted", flush=True)

    def move(self, segment):
        deadline = time.monotonic() + segment.duration
        command = self.message(
            MotionServoCmd.SERVO_START, vx=segment.vx, vy=segment.vy)
        while rclpy.ok() and time.monotonic() < deadline:
            self.publisher.publish(command)
            time.sleep(self.period)

    def stop(self):
        zero = self.message(MotionServoCmd.SERVO_START)
        end = self.message(MotionServoCmd.SERVO_END)
        for _ in range(12):
            self.publisher.publish(zero)
            time.sleep(0.03)
        for _ in range(3):
            self.publisher.publish(end)
            time.sleep(0.03)


def row_distance(row):
    return FIRST_ROW_DISTANCE + (int(row) - 1) * ROW_SPACING


def longitudinal_segment(label, delta, speed):
    if delta > 0.0:
        return RouteSegment(label + " (forward)", vx=speed, distance=delta)
    return RouteSegment(label + " (backward)", vx=-speed, distance=-delta)


def append_group(segments, columns, rows, speed, return_extra=0.0,
                 finish_forward=False):
    first_column, second_column = columns
    first_row, second_row = rows
    first_distance = row_distance(first_row)
    second_distance = row_distance(second_row)
    first_offset = COLUMN_OFFSETS[first_column]
    second_offset = COLUMN_OFFSETS[second_column]

    segments.append(RouteSegment(
        "column %d: centre -> row %d" % (first_column, first_row),
        vx=speed, distance=first_distance))
    segments.append(RouteSegment(
        "column %d: shift right to ball" % first_column,
        vy=-speed, distance=first_offset))
    segments.append(RouteSegment(
        "column %d: return left to centre" % first_column,
        vy=speed, distance=first_offset))
    segments.append(longitudinal_segment(
        "centre: row %d -> row %d" % (first_row, second_row),
        second_distance - first_distance, speed))
    segments.append(RouteSegment(
        "column %d: shift left to ball" % second_column,
        vy=speed, distance=second_offset))
    segments.append(RouteSegment(
        "column %d: return right to centre" % second_column,
        vy=-speed, distance=second_offset))
    if finish_forward:
        # 碰完第 4 列并回到 3/4 列中线后，不再倒退到起点。
        # 直接前进到第 4 排，并再向前走 0.50 m 离开球阵。
        final_distance = (
            row_distance(LAST_ROW) - second_distance +
            FINAL_EXIT_DISTANCE)
        segments.append(RouteSegment(
            "columns %d/%d centre: row %d -> beyond final row by %.2fm" % (
                columns[0], columns[1], second_row, FINAL_EXIT_DISTANCE),
            vx=speed, distance=final_distance))
    else:
        segments.append(RouteSegment(
            "columns %d/%d: return to longitudinal start%s" % (
                columns[0], columns[1],
                " + %.2fm" % return_extra if return_extra else ""),
            vx=-speed, distance=second_distance + return_extra))


def build_route(rows, speed):
    segments = []
    append_group(
        segments, (1, 2), rows[0:2], speed,
        return_extra=FIRST_GROUP_EXIT_EXTRA)
    segments.append(RouteSegment(
        "columns 1/2 centre -> columns 3/4 centre",
        vy=speed, distance=GROUP_SPACING))
    append_group(
        segments, (3, 4), rows[2:4], speed,
        finish_forward=True)
    return segments


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Stage 2 fixed 4x4 grid route without perception")
    parser.add_argument(
        "rows", type=int, nargs=4, metavar=("COL1", "COL2", "COL3", "COL4"),
        help="orange-ball row (1..4) for columns 1..4")
    parser.add_argument("--namespace", default=DEFAULT_NS)
    parser.add_argument("--speed", type=float, default=0.20,
                        help="forward/backward/lateral speed in m/s")
    parser.add_argument("--walk-motion-id", type=int,
                        choices=(303, 304, 305, 308),
                        default=DEFAULT_WALK_MOTION_ID)
    parser.add_argument("--rate", type=float, default=20.0)
    parser.add_argument("--settle-time", type=float, default=2.00,
                        help="stationary pause between route segments")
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
    return args


def print_plan(args, route):
    print("[stage2-grid] rows by columns 1..4: %s" % (
        " ".join(str(value) for value in args.rows)), flush=True)
    print("[stage2-grid] motion=%d speed=%.2fm/s; no camera/lidar/odom; "
          "wz=0 for every segment" % (
              args.walk_motion_id, args.speed), flush=True)
    print("[stage2-grid] stationary pause after every segment: %.2fs" %
          args.settle_time, flush=True)
    for index, segment in enumerate(route, 1):
        print("[stage2-grid] %02d/%02d %-52s "
              "vx=%+.2f vy=%+.2f distance=%.2fm duration=%.2fs" % (
                  index, len(route), segment.label, segment.vx, segment.vy,
                  segment.distance, segment.duration), flush=True)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    route = build_route(args.rows, args.speed)
    print_plan(args, route)
    if not args.confirm:
        print("[stage2-grid] validation only; no motion sent", flush=True)
        return 0
    if args.authorization != AUTHORIZATION:
        print("[stage2-grid] physical execution requires --authorization %s" %
              AUTHORIZATION, file=sys.stderr, flush=True)
        return 2

    rclpy.init(args=None)
    node = Stage2FixedGridNode(
        args.namespace, args.walk_motion_id, args.rate)
    result = 0
    try:
        node.recovery_stand()
        time.sleep(0.8)
        for index, segment in enumerate(route, 1):
            print("[stage2-grid] execute %02d/%02d: %s" % (
                index, len(route), segment.label), flush=True)
            node.move(segment)
            node.stop()
            if args.settle_time:
                time.sleep(args.settle_time)
        print("[stage2-grid] route complete beyond columns 3/4 final row",
              flush=True)
    except KeyboardInterrupt:
        print("\n[stage2-grid] Ctrl+C received", file=sys.stderr, flush=True)
        result = 130
    except Exception as error:
        print("[stage2-grid] error: %s" % error,
              file=sys.stderr, flush=True)
        result = 1
    finally:
        node.stop()
        try:
            node.recovery_stand()
        except Exception as error:
            print("[stage2-grid] final recovery failed: %s" % error,
                  file=sys.stderr, flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return result


if __name__ == "__main__":
    raise SystemExit(main())
