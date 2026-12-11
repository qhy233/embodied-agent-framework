#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按用户指定的障碍和物品类型，独立执行第四关的一条道。"""

import argparse
import os
import sys

import rclpy


STAGE4_DIR = os.path.dirname(os.path.abspath(__file__))
if STAGE4_DIR not in sys.path:
    sys.path.insert(0, STAGE4_DIR)

from action.lane_motion_api import (  # noqa: E402
    RECOVERY_STAND,
    Stage4MotionNode,
)
from action.robot_motion_common import validate_bms  # noqa: E402
from detect.detection_api import Stage4DetectionAPI  # noqa: E402
from run_stage4_state_machine import (  # noqa: E402
    parse_args as parse_all_lane_defaults,
    validate_args as validate_all_lane_defaults,
)
from stage4_module_api import (  # noqa: E402
    LiftedProtectionError,
    Stage4ModuleAPI,
)


AUTHORIZATION = "RUN-STAGE4-SINGLE-LANE"

BAR_POST_STAND_DISTANCE = 0.50  # 低位姿通过、恢复站立后继续前进的距离（米）

HAZARD_TYPES = {
    1: "height_bar",   # 参数 1：限高杆
    2: "obstacle",     # 参数 2：蓝色障碍物
}

TARGET_TYPES = {
    1: "football",     # 参数 1：足球
    2: "cola_bottle",  # 参数 2：可乐瓶
    3: "orange_ball",  # 参数 3：橙色小球
}


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Run exactly one Stage 4 lane with selected detectors")
    parser.add_argument(
        "hazard", type=int, choices=(1, 2),
        help="hazard: 1=height bar, 2=blue obstacle")
    parser.add_argument(
        "target", type=int, choices=(1, 2, 3),
        help="target: 1=football, 2=cola, 3=orange ball")
    parser.add_argument(
        "--lane", type=int, choices=(1, 2, 3), required=True,
        help="physical lane number; determines blue-obstacle bypass side")
    parser.add_argument("--namespace", default=None)
    parser.add_argument("--no-voice", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--authorization", default="")
    selected = parser.parse_args(argv)

    # 通过完整状态机的默认参数对象，继续复用已验证的
    # 限高杆、蓝障碍、目标通过距离和掉头参数。
    args = parse_all_lane_defaults([])
    if selected.namespace is not None:
        args.namespace = selected.namespace
    args.lane = selected.lane
    args.selected_hazard = HAZARD_TYPES[selected.hazard]
    args.selected_target = TARGET_TYPES[selected.target]
    args.hazard_number = selected.hazard
    args.target_number = selected.target
    args.bar_post_stand_distance = BAR_POST_STAND_DISTANCE
    args.no_voice = selected.no_voice
    args.confirm = selected.confirm
    args.authorization = selected.authorization
    return args


def validate_args(args):
    validate_all_lane_defaults(args)
    if args.selected_hazard not in tuple(HAZARD_TYPES.values()):
        raise ValueError("invalid selected hazard")
    if args.selected_target not in tuple(TARGET_TYPES.values()):
        raise ValueError("invalid selected target")


def print_plan(args):
    endpoint = args.lane_distance - args.endpoint_margin
    print("[stage4-one] lane=%d hazard=%d:%s target=%d:%s" % (
        args.lane, args.hazard_number, args.selected_hazard,
        args.target_number, args.selected_target), flush=True)
    print("[stage4-one] outbound: detect only %s -> run its passage; "
          "detect only %s -> run its target action" % (
              args.selected_hazard, args.selected_target), flush=True)
    if args.selected_hazard == "height_bar":
        print("[stage4-one] height-bar normal approach=%.2fm/s x %.2fs "
              "(~%.2fm); post-stand forward=%.2fm "
              "(BAR_POST_STAND_DISTANCE)" % (
                  args.bar_normal_approach_speed,
                  args.bar_normal_approach_duration,
                  args.bar_normal_approach_speed *
                  args.bar_normal_approach_duration,
                  args.bar_post_stand_distance), flush=True)
    if args.selected_target == "orange_ball":
        print("[stage4-one] orange endpoint=%.2fm then reach-high" % endpoint,
              flush=True)
    else:
        print("[stage4-one] football/cola fixed forward=%.2fm; no visual "
              "alignment" % args.target_forward_distance, flush=True)
    print("[stage4-one] one far-end turn: input=%+.2frad/s duration=%.2fs" % (
        args.turn_speed, args.turn_duration), flush=True)
    print("[stage4-one] return: detect only %s -> pass it -> reach lane "
          "entrance and stop" % args.selected_hazard, flush=True)
    print("[stage4-one] disabled: initial left shift, second turn at entrance, "
          "lane-change left shift, final right shift", flush=True)


def finish_direction(args, motion, modules, hazard, target,
                     lane_reference, direction):
    """执行障碍之后本方向的固定目标距离逻辑。"""
    endpoint = args.lane_distance - args.endpoint_margin
    if target in ("football", "cola_bottle"):
        # 限高杆模块在站直后已完成唯一一次 0.50m，
        # 蓝色障碍物分支则在这里执行这一次。
        if hazard == "height_bar":
            print("[stage4-one] %s height-bar post-stand %.2fm already "
                  "complete" % (
                      direction, args.bar_post_stand_distance), flush=True)
        else:
            motion.recover_stand()
            motion.move_timed_lane(
                args.target_forward_distance / args.target_forward_speed,
                "%s fixed selected-target forward" % direction,
                lane_reference,
                vx=args.target_forward_speed,
            )
    else:
        motion.drive_to_forward_offset(
            lane_reference, endpoint, args.approach_speed,
            "%s orange endpoint" % direction)
    motion.recover_stand()


def execute_single_lane(args, motion, modules):
    endpoint = args.lane_distance - args.endpoint_margin
    hazard = args.selected_hazard
    target = args.selected_target

    print("\n[stage4-one] ===== LANE %d OUTBOUND =====" % args.lane,
          flush=True)
    motion.recover_stand()
    outbound_reference = motion.reference("single lane outbound start")
    detected_hazard = modules.wait_hazard(
        outbound_reference, endpoint, "single lane outbound",
        expected_hazard=hazard)
    detected_target = modules.handle_hazard(
        detected_hazard, args.lane, "outbound", outbound_reference,
        expected_target=target)

    if detected_target is None:
        detected_target = modules.detect_target(expected_target=target)
    else:
        print("[stage4-one] selected target detected during low-profile "
              "passage: %s" % detected_target, flush=True)
    if detected_target != target:
        raise RuntimeError("expected target %s but got %s" % (
            target, detected_target))
    print("[stage4-one] selected target confirmed: %s" % target, flush=True)

    finish_direction(
        args, motion, modules, hazard, target,
        outbound_reference, "outbound")
    if target == "orange_ball":
        print("[stage4-one] orange ball -> reach high", flush=True)
        modules.reach_orange_ball()

    # 道内只需要这一次掉头，用于从远端返回入口。
    print("[stage4-one] turn 180deg for return", flush=True)
    motion.fixed_turn(args.turn_speed, args.turn_duration)
    motion.recover_stand()

    print("[stage4-one] ===== LANE %d RETURN =====" % args.lane, flush=True)
    return_reference = motion.reference("single lane return start")
    detected_hazard = modules.wait_hazard(
        return_reference, endpoint, "single lane return",
        expected_hazard=hazard)
    modules.handle_hazard(
        detected_hazard, args.lane, "return", return_reference,
        expected_target=target)
    finish_direction(
        args, motion, modules, hazard, target,
        return_reference, "return")

    # 已经回到本道入口：不再掉头，不横移到下一道。
    print("[stage4-one] lane %d exit reached; no second turn and no lane "
          "change" % args.lane, flush=True)


def run(args):
    rclpy.init()
    motion = Stage4MotionNode(args.namespace, args.rate)
    detector = Stage4DetectionAPI(
        motion,
        args.namespace,
        confirm_frames=args.confirm_frames,
        obstacle_confirm_frames=args.obstacle_confirm_frames,
        target_confirm_frames=args.target_confirm_frames,
        voice=not args.no_voice,
        enabled_target=args.selected_target,
    )
    modules = Stage4ModuleAPI(motion, detector, args)
    allow_final_recovery = False
    completed_normally = False
    try:
        motion.wait_core_services()
        validate_bms(motion.read_bms(), 0)
        status = motion.wait_first_status()
        motion.validate_status(status, allow_transition=True)
        print("[preflight] " + motion.status_line(status), flush=True)
        detector.start_camera()
        detector.wait_sensors()
        motion.wait_odom()
        # 只有限高杆需要预载低位姿守护进程。
        if args.selected_hazard == "height_bar":
            modules.start()
        allow_final_recovery = True

        execute_single_lane(args, motion, modules)
        completed_normally = True
        print("[stage4-one] selected lane complete", flush=True)
        return 0
    except KeyboardInterrupt:
        print("\n[stage4-one] Ctrl+C received", file=sys.stderr, flush=True)
        return 130
    except LiftedProtectionError as error:
        allow_final_recovery = False
        print("[stage4-one] protected stop: %s" % error,
              file=sys.stderr, flush=True)
        return 24
    except RuntimeError as error:
        print("[stage4-one] stopped: %s" % error,
              file=sys.stderr, flush=True)
        return 1
    finally:
        motion.stop()
        modules.close()
        if allow_final_recovery and not completed_normally:
            try:
                motion.send_motion(RECOVERY_STAND, 5.0)
            except Exception as error:
                print("[stage4-one] final recovery failed: %s" % error,
                      file=sys.stderr, flush=True)
        detector.destroy()
        motion.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        validate_args(args)
    except (ValueError, RuntimeError) as error:
        print("[stage4-one] invalid configuration: %s" % error,
              file=sys.stderr, flush=True)
        return 2
    print_plan(args)
    if not args.confirm:
        print("[stage4-one] validation only; no motion sent", flush=True)
        return 0
    if args.authorization != AUTHORIZATION:
        print("[stage4-one] physical execution requires --authorization %s" %
              AUTHORIZATION, file=sys.stderr, flush=True)
        return 2
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
