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

    def wait_hazard(self, lane_reference, lane_distance, label):
        """正常站立前进，同时识别蓝色障碍物和限高杆。"""
        def heartbeat():
            progress = self.motion.forward_offset(lane_reference)
            if progress >= lane_distance:
                raise RuntimeError(
                    "%s reached lane end without detecting a hazard" % label)
            self.motion.publish_lane_velocity(
                lane_reference, vx=self.args.approach_speed)

        try:
            hazard = self.detector.wait_lane_hazard(
                self.args.hazard_timeout, heartbeat=heartbeat)
            print("[module-api] %s hazard=%s" % (label, hazard), flush=True)
            return hazard
        finally:
            self.motion.stop()

    def _wait_obstacle_distance(self):
        """低速接近到已标定的蓝障碍绕行位置。"""
        try:
            return self.detector.wait_blue_obstacle_bypass_distance(
                self.args.blue_top_timeout,
                min_bottom_gap_ratio=self.args.blue_trigger_gap_ratio,
                confirm_frames=self.args.blue_top_confirm_frames,
                heartbeat=lambda: self.motion.publish_velocity(
                    vx=self.args.blue_approach_speed),
            )
        finally:
            self.motion.stop()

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

        self.motion.move_timed(
            self.args.obstacle_forward_duration,
            "lane %d obstacle forward" % lane,
            vx=self.args.obstacle_forward_speed,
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

    def traverse_height_bar(self, lane_reference):
        """Calibrated approach followed by one non-repeating low passage."""
        # 实机成功版本：识别后正常姿态继续 0.30m/s、2.0s，再下低。
        # 不再使用红杆纵向像素漂移；这次实测证明该值会在远处误触发。
        self.motion.move_timed_lane(
            self.args.bar_normal_approach_duration,
            "height-bar calibrated normal approach",
            lane_reference,
            vx=self.args.bar_normal_approach_speed,
        )
        self.motion.recover_stand()
        # 侧雷达仅保留在日志/独立诊断模块中，不再作为状态机硬门限。
        # precision 是一次 motion-400 事务，不会出现低-高-低续段。
        self.low_controller.move_forward_distance(
            self.args.bar_low_distance,
            timeout=self.args.bar_low_timeout)
        self.motion.stop()
        self.motion.recover_post_walk_stand()

    def contact_ground_target(self, target, lane_reference):
        """Centre a cola/football and require visual evidence of contact."""
        if target not in ("football", "cola_bottle"):
            return

        contact_origin = self.motion.reference(
            "%s visual-contact origin" % target)

        def heartbeat(observation):
            if observation is None:
                self.motion.publish_velocity()
                return
            error = observation["center_error"]
            target_wz = max(
                -self.args.target_contact_max_wz,
                min(self.args.target_contact_max_wz,
                    -self.args.target_contact_steer_gain * error))
            # 近场碰撞以目标中心为唯一转向约束；赛道航向会把左侧目标
            # 拉回原轴线，正是上次最终仍偏左约 0.19 的原因。
            wz = target_wz
            speed_scale = max(0.0, 1.0 - abs(error) / 0.45)
            self.motion.publish_velocity(
                vx=self.args.target_contact_speed * speed_scale, wz=wz)

        ready = False
        try:
            self.detector.wait_ground_target_contact_ready(
                target,
                timeout=self.args.target_contact_timeout,
                heartbeat=heartbeat,
                min_height_ratio=self.args.target_contact_height_ratio,
                center_tolerance=self.args.target_contact_center_tolerance,
                confirm_frames=self.args.target_contact_confirm_frames,
            )
            ready = True
        except RuntimeError as error:
            # 目标接近属于尽力动作，不再阻断到终点、掉头和换道主流程。
            print("[module-api] %s visual approach skipped: %s" % (
                target, error), flush=True)
        finally:
            self.motion.stop()

        if not ready:
            return

        push_origin = self.motion.reference("%s contact-push origin" % target)

        def push_heartbeat(observation):
            travelled = self.motion.forward_offset(push_origin)
            if observation is None:
                self.motion.publish_velocity()
                return travelled
            error = observation["center_error"]
            wz = max(
                -self.args.target_contact_max_wz,
                min(self.args.target_contact_max_wz,
                    -self.args.target_contact_steer_gain * error))
            speed_scale = max(0.0, 1.0 - abs(error) / 0.35)
            self.motion.publish_velocity(
                vx=self.args.target_contact_push_speed * speed_scale,
                wz=wz)
            return travelled

        try:
            evidence = self.detector.push_ground_target_until_contact(
                target,
                timeout=self.args.target_contact_push_timeout,
                heartbeat=push_heartbeat,
                near_height_ratio=self.args.target_contact_height_ratio,
                max_distance=self.args.target_contact_push_distance,
                lost_frames=self.args.target_contact_lost_frames,
            )
        except RuntimeError as error:
            print("[module-api] %s contact NOT confirmed; routing continues: %s" % (
                target, error), flush=True)
            return
        finally:
            self.motion.stop()
        print("[module-api] %s contact confirmed: %s" % (
            target, evidence), flush=True)

    def handle_hazard(self, hazard, lane, direction, lane_reference):
        """状态机只需调用此接口，不关心具体识别或动作脚本。"""
        if hazard == "obstacle":
            self.bypass_obstacle(lane, direction)
            return
        if hazard == "height_bar":
            self.traverse_height_bar(lane_reference)
            return
        raise RuntimeError("unknown hazard: %s" % hazard)

    def detect_target(self):
        """站立静止识别可乐、足球或橙色小球，识别模块自行播报。"""
        self.motion.recover_stand()
        self.motion.stop()
        try:
            target = self.detector.detect_targets(
                self.args.target_timeout,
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
