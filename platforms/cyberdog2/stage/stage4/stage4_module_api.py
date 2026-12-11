#!/usr/bin/env python3
"""Encapsulated Stage 4 perception and action operations."""

import rclpy

from action.action_api import (
    PersistentLowProfileController,
    ReachHighAction,
)


class LiftedProtectionError(RuntimeError):
    """低位姿未确认安全停止，禁止紧接着自动站立。"""


class Stage4ModuleAPI(object):
    """统一封装第四关识别、避障、低位姿和高位触达。"""

    def __init__(self, motion, detector, args):
        self.motion = motion
        self.detector = detector
        self.args = args
        self.low_controller = PersistentLowProfileController(
            motion.namespace, startup_timeout=args.low_startup_timeout)

    def start(self):
        """无运动预载常驻低位姿序列。"""
        self.low_controller.start()

    def close(self):
        self.low_controller.close()

    def wait_hazard(self, lane_reference, lane_distance, label,
                    expected_hazard=None):
        """正常站立前进，可同时检测或只检测指定障碍。"""
        def heartbeat():
            progress = self.motion.forward_offset(lane_reference)
            if progress >= lane_distance:
                raise RuntimeError(
                    "%s reached lane end without detecting a hazard" % label)
            self.motion.publish_lane_velocity(
                lane_reference, vx=self.args.approach_speed)

        try:
            if expected_hazard is None:
                hazard = self.detector.wait_lane_hazard(
                    self.args.hazard_timeout, heartbeat=heartbeat)
            else:
                hazard = self.detector.wait_selected_hazard(
                    expected_hazard, self.args.hazard_timeout,
                    heartbeat=heartbeat)
            print("[module-api] %s hazard=%s" % (label, hazard), flush=True)
            return hazard
        finally:
            self.motion.stop_servo()

    def _wait_obstacle_distance(self):
        """低速接近到已标定的蓝障碍绕行位置。"""
        approach_reference = self.motion.reference(
            "blue-obstacle close approach start")
        try:
            return self.detector.wait_blue_obstacle_bypass_distance(
                self.args.blue_top_timeout,
                min_bottom_gap_ratio=self.args.blue_trigger_gap_ratio,
                confirm_frames=self.args.blue_top_confirm_frames,
                heartbeat=lambda: self.motion.publish_lane_velocity(
                    approach_reference, vx=self.args.blue_approach_speed),
            )
        finally:
            self.motion.stop_servo()

    def bypass_obstacle(self, lane, direction):
        """按赛道和往返方向绕过蓝色障碍物，并恢复原航向。"""
        if direction not in ("outbound", "return"):
            raise ValueError("invalid travel direction: %s" % direction)
        details = self._wait_obstacle_distance()
        print("[module-api] obstacle trigger top=%.3f gap=%.3f" % (
            details["top_ratio"], details["bottom_gap_ratio"]), flush=True)

        lateral_reference = self.motion.reference("obstacle lateral origin")
        # 去程：1/2 道先左，3 道先右；返程全部取反。
        base_sign = 1.0 if lane in (1, 2) else -1.0
        if direction == "return":
            base_sign = -base_sign
        outward_vy = base_sign * self.args.obstacle_side_speed
        side_name = "left" if outward_vy > 0.0 else "right"
        print("[module-api] lane %d %s obstacle: shift %s first" % (
            lane, direction, side_name), flush=True)

        self.motion.move_timed(
            self.args.obstacle_side_duration,
            "lane %d obstacle shift out" % lane,
            vy=outward_vy,
        )
        rclpy.spin_once(self.motion, timeout_sec=0.15)
        outward_offset = self.motion.lateral_offset(lateral_reference)
        print("[module-api] recorded lateral offset=%+.3fm" %
              outward_offset, flush=True)

        self.motion.move_forward_distance(
            self.args.obstacle_forward_distance,
            self.args.obstacle_forward_speed,
            "lane %d obstacle forward" % lane,
        )
        self.motion.return_lateral(
            lateral_reference,
            outward_offset,
            outward_vy,
            self.args.obstacle_side_speed,
            tolerance=self.args.obstacle_return_tolerance,
            timeout=self.args.obstacle_return_timeout,
        )
        # 按赛道标定的固定动作执行，不再用里程计修正航向。
        self.motion.recover_stand()

    def traverse_height_bar(self, lane_reference, detect_target=False,
                            expected_target=None):
        """Calibrated approach followed by one non-repeating low passage."""
        # 识别后正常姿态继续 0.30m/s、4.0s（约 1.2m），再下低。
        # 不再使用红杆纵向像素漂移；这次实测证明该值会在远处误触发。
        self.motion.move_forward_distance(
            self.args.bar_normal_approach_distance,
            self.args.bar_normal_approach_speed,
            "height-bar calibrated normal approach",
        )
        self.motion.recover_stand()
        # 侧雷达仅保留在日志/独立诊断模块中，不再作为状态机硬门限。
        # precision 是一次 motion-400 事务，不会出现低-高-低续段。
        if detect_target and expected_target is not None:
            target_state = self.detector.start_selected_target_detection(
                expected_target)
        elif detect_target:
            target_state = self.detector.start_target_detection()
        else:
            target_state = None
        detected_target = [None]
        detection_failed = [False]

        def low_profile_heartbeat():
            if detected_target[0] is not None or detection_failed[0]:
                # 继续处理语音 Action 回调和相机守护进程状态。
                self.detector._loop_once(None)
                return
            try:
                if expected_target is None:
                    detected_target[0] = self.detector.poll_targets(
                        target_state)
                else:
                    detected_target[0] = self.detector.poll_selected_target(
                        target_state)
            except Exception as error:
                # 识别失败不得中断低位姿通过；站立后会重试。
                detection_failed[0] = True
                print("[module-api] low-profile target detection disabled: "
                      "%s" % error, flush=True)

        self.low_controller.move_forward_distance(
            self.args.bar_low_distance,
            timeout=self.args.bar_low_timeout,
            heartbeat=(low_profile_heartbeat if detect_target else None))
        self.motion.stop()
        self.motion.recover_post_walk_stand()
        # 低位姿结束并站直后，以新的里程计原点前进 0.5m。
        self.motion.move_forward_distance(
            self.args.bar_post_stand_distance,
            self.args.bar_post_stand_speed,
            "height-bar post-stand forward",
        )
        self.motion.recover_stand()
        return detected_target[0]

    def handle_hazard(self, hazard, lane, direction, lane_reference,
                      expected_target=None):
        """状态机只需调用此接口，不关心具体识别或动作脚本。"""
        if hazard == "obstacle":
            self.bypass_obstacle(lane, direction)
            return None
        if hazard == "height_bar":
            # 只在去程低位姿通过时提前识别本道物品。
            return self.traverse_height_bar(
                lane_reference, detect_target=(direction == "outbound"),
                expected_target=expected_target)
        raise RuntimeError("unknown hazard: %s" % hazard)

    def detect_target(self, expected_target=None):
        """站立静止识别全部物品或只识别指定物品。"""
        self.motion.recover_stand()
        self.motion.stop()
        try:
            if expected_target is None:
                target = self.detector.detect_targets(
                    self.args.target_timeout,
                    heartbeat=lambda: self.motion.publish_velocity())
            else:
                target = self.detector.detect_selected_target(
                    expected_target, self.args.target_timeout,
                    heartbeat=lambda: self.motion.publish_velocity())
        finally:
            self.motion.stop()
        return target

    def reach_orange_ball(self):
        """调用独立高位触达动作，不在状态机中展开底层参数。"""
        self.motion.stop()
        process = ReachHighAction().start()
        try:
            process.wait(timeout=self.args.reach_high_timeout)
        except BaseException:
            process.interrupt()
            raise
        self.motion.recover_stand()
