#!/usr/bin/env python3
"""Run the complete three-lane Stage 4 state machine."""

import argparse
import os
import sys

import rclpy


STAGE4_DIR = os.path.dirname(os.path.abspath(__file__))
if STAGE4_DIR not in sys.path:
    sys.path.insert(0, STAGE4_DIR)

from action.action_api import validate_action_files  # noqa: E402
from action.lane_motion_api import (  # noqa: E402
    RECOVERY_STAND,
    Stage4MotionNode,
)
from action.robot_motion_common import DEFAULT_NS, validate_bms  # noqa: E402
from detect.detection_api import Stage4DetectionAPI  # noqa: E402
from stage4_module_api import (  # noqa: E402
    LiftedProtectionError,
    Stage4ModuleAPI,
)


AUTHORIZATION = "RUN-STAGE4-ALL-LANES"
TARGETS = ("football", "cola_bottle", "orange_ball")

BAR_NORMAL_APPROACH_SPEED = 0.30     # 识别到限高杆后正常位姿前进速度（米/秒）
BAR_NORMAL_APPROACH_DISTANCE = 2.00  # 识别到限高杆后正常位姿前进距离（米）
TURN_DURATION = 7.40                 # 所有 180 度掉头的固定时间（秒）


def stage_name(lane, name):
    return "lane%d-%s" % (lane, name)


def valid_stop_stages():
    stages = ["complete"]
    for lane in (1, 2, 3):
        for name in (
                "outbound-hazard", "target", "end", "reach-high",
                "turn-return", "return-hazard", "return-end",
                "turn-next", "lane-change"):
            stages.append(stage_name(lane, name))
    return tuple(stages)


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Run all Stage 4 lanes using encapsulated modules")
    parser.add_argument("--namespace", default=DEFAULT_NS)
    parser.add_argument("--last-lane", type=int, choices=(1, 2, 3), default=3,
                        help="stop after this lane; default completes all lanes")
    parser.add_argument("--rate", type=float, default=15.0)
    parser.add_argument("--lane-distance", type=float, default=4.0)
    parser.add_argument("--endpoint-margin", type=float, default=0.30)
    parser.add_argument("--approach-speed", type=float, default=0.30)
    parser.add_argument("--hazard-timeout", type=float, default=20.0)
    parser.add_argument("--confirm-frames", type=int, default=2)
    parser.add_argument("--obstacle-confirm-frames", type=int, default=1)
    parser.add_argument("--target-confirm-frames", type=int, default=1)
    parser.add_argument("--target-timeout", type=float, default=8.0)

    # 第四关原有第一道流程开始前，先固定向左平移 0.80 m。
    parser.add_argument("--initial-left-speed", type=float, default=0.20)
    parser.add_argument("--initial-left-distance", type=float, default=0.80)

    # 蓝色障碍物：靠近、第一次横移、前进和里程计返回。
    parser.add_argument("--blue-approach-speed", type=float, default=0.05)
    parser.add_argument("--blue-top-timeout", type=float, default=25.0)
    parser.add_argument("--blue-trigger-gap-ratio", type=float, default=0.30)
    parser.add_argument("--blue-top-confirm-frames", type=int, default=1)
    parser.add_argument("--obstacle-side-speed", type=float, default=0.15)
    parser.add_argument("--obstacle-side-duration", type=float, default=6.0)
    parser.add_argument("--obstacle-forward-speed", type=float, default=0.20)
    parser.add_argument("--obstacle-forward-distance", type=float,
                        default=1.00)
    parser.add_argument("--obstacle-return-tolerance", type=float, default=0.03)
    parser.add_argument("--obstacle-return-timeout", type=float, default=18.0)

    # 限高杆：正常前进、固定低位姿距离，站直后再前进。
    parser.add_argument("--bar-normal-approach-speed", type=float,
                        default=BAR_NORMAL_APPROACH_SPEED)
    parser.add_argument("--bar-normal-approach-distance", type=float,
                        default=BAR_NORMAL_APPROACH_DISTANCE)
    parser.add_argument("--bar-low-distance", type=float, default=0.80)
    parser.add_argument("--bar-low-timeout", type=float, default=60.0)
    parser.add_argument("--bar-post-stand-speed", type=float, default=0.30)
    parser.add_argument("--bar-post-stand-distance", type=float, default=0.50)
    parser.add_argument("--low-cycles", type=int, default=32)
    parser.add_argument("--low-speed", type=float, default=0.15)
    parser.add_argument("--low-body-offset-z", type=float, default=-0.06)
    parser.add_argument("--low-startup-timeout", type=float, default=50.0)
    parser.add_argument("--low-stop-timeout", type=float, default=30.0)

    # 可乐/足球：识别并播报后不做视觉横移校准，直接固定直行。
    parser.add_argument("--target-forward-speed", type=float, default=0.30)
    parser.add_argument("--target-forward-distance", type=float, default=0.50)

    # 所有掉头统一使用固定 7.40 s 标定。
    parser.add_argument("--turn-speed", type=float, default=-0.50)
    parser.add_argument("--turn-duration", type=float, default=TURN_DURATION)

    # 每道返回后左移进入下一道。
    parser.add_argument("--lane-change-speed", type=float, default=0.20)
    parser.add_argument("--lane-change-duration", type=float, default=5.0)

    # 三道全部完成后的整关收尾动作。
    parser.add_argument("--final-right-speed", type=float, default=0.20)
    parser.add_argument("--final-right-distance", type=float, default=2.50)
    parser.add_argument("--reach-high-timeout", type=float, default=70.0)

    parser.add_argument("--no-voice", action="store_true")
    parser.add_argument("--stop-after", choices=valid_stop_stages(),
                        default="complete")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--authorization", default="")
    return parser.parse_args(argv)


def validate_args(args):
    positive = (
        "rate", "lane_distance", "approach_speed", "hazard_timeout",
        "target_timeout", "blue_approach_speed", "blue_top_timeout",
        "initial_left_speed", "initial_left_distance",
        "obstacle_side_speed", "obstacle_side_duration",
        "obstacle_forward_speed", "obstacle_forward_distance",
        "obstacle_return_tolerance", "obstacle_return_timeout",
        "bar_normal_approach_speed", "bar_normal_approach_distance",
        "bar_low_distance", "bar_low_timeout", "bar_post_stand_speed",
        "bar_post_stand_distance", "low_speed",
        "low_startup_timeout",
        "low_stop_timeout", "turn_duration", "lane_change_speed",
        "lane_change_duration", "reach_high_timeout",
        "target_forward_speed", "target_forward_distance",
        "final_right_speed", "final_right_distance",
    )
    for name in positive:
        if getattr(args, name) <= 0.0:
            raise ValueError("--%s must be positive" % name.replace("_", "-"))
    for name in (
            "approach_speed", "blue_approach_speed", "obstacle_side_speed",
            "obstacle_forward_speed", "low_speed", "lane_change_speed",
            "target_forward_speed", "bar_post_stand_speed",
            "initial_left_speed", "final_right_speed"):
        if getattr(args, name) > 1.0:
            raise ValueError("--%s must not exceed 1.0" %
                             name.replace("_", "-"))
    for name in (
            "confirm_frames", "obstacle_confirm_frames",
            "target_confirm_frames", "blue_top_confirm_frames",
            "low_cycles"):
        if getattr(args, name) <= 0:
            raise ValueError("--%s must be positive" % name.replace("_", "-"))
    if args.low_cycles > 32:
        raise ValueError("--low-cycles must not exceed 32")
    if not -0.12 <= args.low_body_offset_z <= -0.02:
        raise ValueError("--low-body-offset-z must be in [-0.12, -0.02]")
    if not 0.0 < args.blue_trigger_gap_ratio < 1.0:
        raise ValueError("--blue-trigger-gap-ratio must be in (0, 1)")
    if not 0.01 <= args.obstacle_return_tolerance <= 0.15:
        raise ValueError(
            "--obstacle-return-tolerance must be in [0.01, 0.15]")
    if not 0.10 <= abs(args.turn_speed) <= 0.50:
        raise ValueError("absolute --turn-speed must be in [0.10, 0.50]")
    if not 0.0 < args.endpoint_margin < args.lane_distance:
        raise ValueError("--endpoint-margin must be in (0, lane-distance)")
    validate_action_files()


def print_plan(args):
    print("[stage4-all] complete state machine lanes=1..%d" % args.last_lane,
          flush=True)
    print("[stage4-all] normal posture gait=308; every normal forward action "
          "uses a fresh relative odometry origin; low-profile motion is "
          "unchanged", flush=True)
    print("[stage4-all] initial move: left %.2fm at %.2fm/s (%.2fs), "
          "then start the previous lane logic" % (
              args.initial_left_distance,
              args.initial_left_speed,
              args.initial_left_distance / args.initial_left_speed),
          flush=True)
    endpoint_distance = args.lane_distance - args.endpoint_margin
    print("[stage4-all] each direction: detect at %.2fm/s -> handle hazard; "
          "orange computes %.2fm lane remainder, then executes it as a fresh "
          "relative odom segment (%.2fm - %.2fm margin)" % (
              args.approach_speed, endpoint_distance, args.lane_distance,
              args.endpoint_margin), flush=True)
    print("[stage4-all] every turn: fixed input=%+.2frad/s duration=%.2fs; "
          "odometry yaw correction disabled" % (
              args.turn_speed, args.turn_duration), flush=True)
    print("[stage4-all] height bar: %.2fm relative-odom normal approach at "
          "%.2fm/s; ONE %.2fm low trajectory; stand then %.2fm "
          "relative-odom at %.2fm/s; "
          "side lidar is not used" % (
              args.bar_normal_approach_distance,
              args.bar_normal_approach_speed,
              args.bar_low_distance,
              args.bar_post_stand_distance,
              args.bar_post_stand_speed), flush=True)
    print("[stage4-all] cola/football: no visual alignment; after detection "
          "stand then %.2fm forward at %.2fm/s" % (
              args.target_forward_distance,
              args.target_forward_speed,
          ), flush=True)
    print("[stage4-all] blue obstacle normal forward: %.2fm relative odom "
          "at %.2fm/s" % (
              args.obstacle_forward_distance,
              args.obstacle_forward_speed), flush=True)
    print("[stage4-all] outbound obstacle: lanes 1/2 left-right, "
          "lane 3 right-left", flush=True)
    print("[stage4-all] return obstacle uses the opposite lateral order",
          flush=True)
    print("[stage4-all] target: cola/football continue; orange continues then "
          "runs reach-high", flush=True)
    print("[stage4-all] lane change: left %.2fm/s for %.1fs" % (
        args.lane_change_speed, args.lane_change_duration), flush=True)
    print("[stage4-all] final move after lane 3: right %.2fm at %.2fm/s "
          "(%.2fs)" % (
              args.final_right_distance,
              args.final_right_speed,
              args.final_right_distance / args.final_right_speed),
          flush=True)
    print("[stage4-all] stop-after=%s" % args.stop_after, flush=True)


def should_stop(args, lane, name):
    requested = stage_name(lane, name)
    if args.stop_after != requested:
        return False
    print("[stage4-all] requested stop after %s" % requested, flush=True)
    return True


def execute_lane(lane, motion, modules, args):
    """执行一道完整的去程、目标动作和返程。"""
    endpoint_distance = args.lane_distance - args.endpoint_margin
    print("\n[stage4-all] ===== LANE %d OUTBOUND =====" % lane, flush=True)
    motion.recover_stand()
    outbound_reference = motion.reference("lane %d outbound start" % lane)

    hazard = modules.wait_hazard(
        outbound_reference, endpoint_distance,
        "lane %d outbound" % lane)
    target = modules.handle_hazard(
        hazard, lane, "outbound", outbound_reference)
    if should_stop(args, lane, "outbound-hazard"):
        return True

    if target is None:
        target = modules.detect_target()
    else:
        print("[stage4-all] lane %d using target detected during "
              "low-profile passage: %s" % (lane, target), flush=True)
    if target not in TARGETS:
        raise RuntimeError("unexpected target: %s" % target)
    print("[stage4-all] lane %d target=%s" % (lane, target), flush=True)
    if should_stop(args, lane, "target"):
        return True

    if target in ("football", "cola_bottle"):
        # 识别播报后不再横移校准，也不读取目标大小或
        # 盲区状态。限高杆模块在低位姿通过、恢复站立后已经
        # 前进 0.50 m，这里不得重复追加；蓝色障碍分支则在此
        # 恢复站立并完成唯一一次 0.50 m 前进。
        if hazard == "height_bar":
            print("[stage4-all] lane %d height-bar post-stand %.2fm "
                  "already complete; no second target forward" % (
                      lane, args.bar_post_stand_distance), flush=True)
        else:
            motion.recover_stand()
            motion.move_forward_distance(
                args.target_forward_distance,
                args.target_forward_speed,
                "lane %d outbound fixed target forward" % lane,
            )
    else:
        # 橙色球仍按赛道终点里程计执行。
        motion.drive_to_forward_offset(
            outbound_reference, endpoint_distance, args.approach_speed,
            "lane %d outbound endpoint" % lane)
    motion.recover_stand()
    if should_stop(args, lane, "end"):
        return True

    if target == "orange_ball":
        print("[stage4-all] lane %d orange ball -> reach high" % lane,
              flush=True)
        modules.reach_orange_ball()
        if should_stop(args, lane, "reach-high"):
            return True

    print("[stage4-all] lane %d turn 180deg for return" % lane, flush=True)
    motion.fixed_turn(args.turn_speed, args.turn_duration)
    motion.recover_stand()
    if should_stop(args, lane, "turn-return"):
        return True

    print("[stage4-all] ===== LANE %d RETURN =====" % lane, flush=True)
    return_reference = motion.reference("lane %d return start" % lane)
    hazard = modules.wait_hazard(
        return_reference, endpoint_distance,
        "lane %d return" % lane)
    modules.handle_hazard(
        hazard, lane, "return", return_reference)
    if should_stop(args, lane, "return-hazard"):
        return True

    if target in ("football", "cola_bottle"):
        # 返程通过障碍后不再做目标识别，恢复站立后同样
        # 只前进一次 0.50 m；限高杆模块已经完成该距离。
        if hazard == "height_bar":
            print("[stage4-all] lane %d return height-bar post-stand %.2fm "
                  "already complete; no second target forward" % (
                      lane, args.bar_post_stand_distance), flush=True)
        else:
            motion.recover_stand()
            motion.move_forward_distance(
                args.target_forward_distance,
                args.target_forward_speed,
                "lane %d return fixed target forward" % lane,
            )
    else:
        motion.drive_to_forward_offset(
            return_reference, endpoint_distance, args.approach_speed,
            "lane %d return endpoint" % lane)
    motion.recover_stand()
    if should_stop(args, lane, "return-end"):
        return True

    # 回到起点后恢复为去程朝向，再进入下一道。
    motion.fixed_turn(args.turn_speed, args.turn_duration)
    motion.recover_stand()
    if should_stop(args, lane, "turn-next"):
        return True
    return False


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
    )
    modules = Stage4ModuleAPI(motion, detector, args)
    # Failures during sensor/daemon startup happen before the state machine has
    # intentionally taken control of the robot posture.  In particular, the
    # operator may have placed the dog prone.  Do not send motion 111 from the
    # generic finally block until the low-profile controller has reached READY
    # and the motion sequence is allowed to begin.
    allow_final_recovery = False
    completed_normally = False
    try:
        motion.wait_core_services()
        # 不设电量百分比下限，仍保留充电、BMS 和硬件故障检查。
        validate_bms(motion.read_bms(), 0)
        status = motion.wait_first_status()
        motion.validate_status(status, allow_transition=True)
        print("[preflight] " + motion.status_line(status), flush=True)
        detector.start_camera()
        detector.wait_sensors()
        motion.wait_odom()
        modules.start()
        allow_final_recovery = True

        # 只在整个第四关开始时执行一次；各赛道之间的左移仍保持
        # 原有 lane-change 参数。横移结束后 execute_lane 会按原逻辑
        # 再恢复站立，然后开始第一道识别与前进。
        print("[stage4-all] initial shift left %.2fm at %.2fm/s" % (
            args.initial_left_distance, args.initial_left_speed), flush=True)
        motion.recover_stand()
        motion.move_timed(
            args.initial_left_distance / args.initial_left_speed,
            "initial shift left before lane 1",
            vy=args.initial_left_speed,
        )

        for lane in range(1, args.last_lane + 1):
            if execute_lane(lane, motion, modules, args):
                completed_normally = True
                return 0
            if lane < args.last_lane:
                print("[stage4-all] lane %d -> lane %d: shift left" % (
                    lane, lane + 1), flush=True)
                motion.move_timed(
                    args.lane_change_duration,
                    "lane %d to lane %d" % (lane, lane + 1),
                    vy=args.lane_change_speed,
                )
                motion.recover_stand()
                if should_stop(args, lane, "lane-change"):
                    completed_normally = True
                    return 0

        # --last-lane 1/2 专用于分段调试；只有完成全部三道后
        # 才执行整个第四关的最终右移。ROS 机体坐标中 -Y 为右。
        if args.last_lane == 3:
            print("[stage4-all] final shift right %.2fm at %.2fm/s" % (
                args.final_right_distance, args.final_right_speed),
                flush=True)
            motion.move_timed(
                args.final_right_distance / args.final_right_speed,
                "final shift right after lane 3",
                vy=-args.final_right_speed,
            )
            motion.recover_stand()

        print("[stage4-all] all requested lanes complete", flush=True)
        completed_normally = True
        return 0
    except KeyboardInterrupt:
        print("\n[stage4-all] Ctrl+C received", file=sys.stderr, flush=True)
        return 130
    except LiftedProtectionError as error:
        allow_final_recovery = False
        print("[stage4-all] protected stop: %s" % error,
              file=sys.stderr, flush=True)
        return 24
    except RuntimeError as error:
        print("[stage4-all] stopped: %s" % error,
              file=sys.stderr, flush=True)
        return 1
    finally:
        motion.stop()
        modules.close()
        # Every successful stop stage already ends with 111/112.  Only faults
        # and operator interruption need the bounded fallback recovery here.
        if allow_final_recovery and not completed_normally:
            try:
                motion.send_motion(RECOVERY_STAND, 5.0)
            except Exception as error:
                print("[stage4-all] final recovery failed: %s" % error,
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
        print("[stage4-all] invalid configuration: %s" % error,
              file=sys.stderr, flush=True)
        return 2
    print_plan(args)
    if not args.confirm:
        print("[stage4-all] validation only; no motion sent", flush=True)
        return 0
    if args.authorization != AUTHORIZATION:
        print("[stage4-all] physical execution requires --authorization %s" %
              AUTHORIZATION, file=sys.stderr, flush=True)
        return 2
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
