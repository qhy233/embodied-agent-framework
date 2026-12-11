#!/usr/bin/env python3
"""Align the robot laterally to the center of two parallel yellow lines."""

import argparse
import math
import os
import statistics
import sys
import time

import cv2
import numpy as np


HERE = os.path.dirname(os.path.abspath(__file__))
STAGE4_DIR = os.path.dirname(os.path.dirname(HERE))
if STAGE4_DIR not in sys.path:
    sys.path.insert(0, STAGE4_DIR)


AUTHORIZATION = "ALIGN-YELLOW-LANE"
WALK_ADAPTIVELY = 304
RECOVERY_STAND = 111
CALIBRATED_LEFT_RATIO = 0.241
CALIBRATED_RIGHT_RATIO = 0.687
MAX_BOUNDARY_DX_DY = 4.0


def find_contours(mask):
    result = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return result[0] if len(result) == 2 else result[1]


def fit_yellow_boundary(contour, reference_y, image_width):
    vx, vy, x0, y0 = [float(value) for value in cv2.fitLine(
        contour, cv2.DIST_L2, 0, 0.01, 0.01).reshape(-1)]
    if abs(vy) < 0.20:
        return None
    reference_x = x0 + (reference_y - y0) * vx / vy
    if reference_x < -0.20 * image_width or reference_x > 1.20 * image_width:
        return None
    x, y, width, height = cv2.boundingRect(contour)
    dx_dy = vx / vy
    # A lane boundary may be steep in perspective, but an almost-horizontal
    # yellow floor strip is not a left/right lane boundary.  The old detector
    # accepted those strips and could form a false pair.
    if abs(dx_dy) > MAX_BOUNDARY_DX_DY:
        return None
    return {
        "contour": contour,
        "reference_x": float(reference_x),
        "point": (x0, y0),
        "direction": (vx, vy),
        "dx_dy": dx_dy,
        "bbox": (x, y, width, height),
        "area": float(cv2.contourArea(contour)),
    }


def detect_yellow_lane(
        image, reference_y_ratio=0.52, roi_top_ratio=0.36,
        roi_bottom_ratio=0.82, yellow_h_min=12, yellow_h_max=38,
        min_saturation=35, min_value=75, min_component_area_ratio=0.001):
    """Return lane-center geometry from one BGR frame."""
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a BGR image")
    height, width = image.shape[:2]
    reference_y = int(round(height * reference_y_ratio))
    roi_top = int(round(height * roi_top_ratio))
    roi_bottom = int(round(height * roi_bottom_ratio))

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        hsv,
        np.array((yellow_h_min, min_saturation, min_value), dtype=np.uint8),
        np.array((yellow_h_max, 255, 255), dtype=np.uint8),
    )
    mask[:roi_top, :] = 0
    mask[roi_bottom:, :] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    minimum_area = float(width * height) * min_component_area_ratio
    candidates = []
    for contour in find_contours(mask):
        x, y, component_width, component_height = cv2.boundingRect(contour)
        if cv2.contourArea(contour) < minimum_area:
            continue
        # A strongly shifted lane clips one boundary at the image edge, so
        # keep short but still elongated yellow segments.
        if component_height < 0.06 * height:
            continue
        fitted = fit_yellow_boundary(contour, reference_y, width)
        if fitted is not None:
            candidates.append(fitted)

    # Perspective slope preserves physical left/right identity even when a
    # large offset puts both boundaries in the same image half.
    left_candidates = [
        item for item in candidates if item["dx_dy"] < -0.05]
    right_candidates = [
        item for item in candidates if item["dx_dy"] > 0.05]
    left = max(left_candidates, key=lambda item: item["area"], default=None)
    right = max(right_candidates, key=lambda item: item["area"], default=None)

    lane_center_x = None
    lane_center_ratio = None
    lane_width_ratio = None
    detected = left is not None and right is not None
    if detected:
        lane_center_x = 0.5 * (left["reference_x"] + right["reference_x"])
        lane_center_ratio = lane_center_x / float(width)
        lane_width_ratio = (
            right["reference_x"] - left["reference_x"]) / float(width)
        if not 0.20 <= lane_width_ratio <= 0.75:
            detected = False

    return detected, {
        "image_size": (width, height),
        "reference_y": reference_y,
        "roi": (0, roi_top, width, roi_bottom),
        "left": left,
        "right": right,
        "lane_center_x": lane_center_x,
        "lane_center_ratio": lane_center_ratio,
        "lane_width_ratio": lane_width_ratio,
        "candidate_count": len(candidates),
    }, mask


def draw_detection(image, detected, details, target_center_ratio, deadband):
    output = image.copy()
    width, height = details["image_size"]
    _, roi_top, _, roi_bottom = details["roi"]
    cv2.rectangle(output, (0, roi_top), (width - 1, roi_bottom - 1),
                  (255, 255, 0), 2)
    target_x = int(round(width * target_center_ratio))
    tolerance = int(round(width * deadband))
    cv2.rectangle(output, (target_x - tolerance, roi_top),
                  (target_x + tolerance, roi_bottom), (0, 255, 0), 2)
    cv2.line(output, (target_x, 0), (target_x, height - 1), (0, 255, 0), 2)

    for key, color in (("left", (0, 255, 255)), ("right", (0, 255, 255))):
        item = details[key]
        if item is None:
            continue
        vx, vy = item["direction"]
        x0, y0 = item["point"]
        y_a, y_b = roi_top, roi_bottom - 1
        x_a = int(round(x0 + (y_a - y0) * vx / vy))
        x_b = int(round(x0 + (y_b - y0) * vx / vy))
        cv2.line(output, (x_a, y_a), (x_b, y_b), color, 4)

    if detected:
        center_x = int(round(details["lane_center_x"]))
        reference_y = details["reference_y"]
        cv2.circle(output, (center_x, reference_y), 12, (0, 0, 255), -1)
        error = details["lane_center_ratio"] - target_center_ratio
        text = "center=%.3f error=%+.3f" % (
            details["lane_center_ratio"], error)
    else:
        text = "YELLOW LANE NOT FOUND candidates=%d" % details["candidate_count"]
    cv2.putText(output, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 0, 255), 2, cv2.LINE_AA)
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Laterally align CyberDog between two yellow lines")
    parser.add_argument("--namespace", default="/mi_desktop_48_b0_2d_7a_ff_fe")
    parser.add_argument("--image", help="offline image; never sends motion")
    parser.add_argument("--output", default="yellow_line_debug.jpg")
    parser.add_argument("--target-center-ratio", type=float, default=0.464)
    parser.add_argument("--deadband", type=float, default=0.010)
    parser.add_argument("--stable-frames", type=int, default=5)
    parser.add_argument("--settle-time", type=float, default=0.70)
    parser.add_argument("--startup-settle", type=float, default=1.20)
    parser.add_argument("--max-static-spread", type=float, default=0.012)
    parser.add_argument("--minimum-improvement", type=float, default=0.002)
    parser.add_argument("--worsening-margin", type=float, default=0.006)
    parser.add_argument("--pulse-speed", type=float, default=0.10)
    parser.add_argument("--min-pulse", type=float, default=0.16)
    parser.add_argument("--max-pulse", type=float, default=0.35)
    parser.add_argument("--pulse-gain", type=float, default=2.5)
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--authorization", default="")
    return parser.parse_args(argv)


def validate_args(args):
    if not 0.30 <= args.target_center_ratio <= 0.70:
        raise ValueError("--target-center-ratio must be in [0.30, 0.70]")
    if not 0.005 <= args.deadband <= 0.15:
        raise ValueError("--deadband must be in [0.005, 0.15]")
    if args.stable_frames <= 0 or args.timeout <= 0.0:
        raise ValueError("stable frames and timeout must be positive")
    if not 0.40 <= args.settle_time <= 2.0:
        raise ValueError("--settle-time must be in [0.40, 2.0]")
    if not 0.8 <= args.startup_settle <= 3.0:
        raise ValueError("--startup-settle must be in [0.8, 3.0]")
    if not 0.002 <= args.max_static_spread <= 0.05:
        raise ValueError("--max-static-spread must be in [0.002, 0.05]")
    if not 0.0 <= args.minimum_improvement <= 0.02:
        raise ValueError("--minimum-improvement must be in [0, 0.02]")
    if not 0.002 <= args.worsening_margin <= 0.05:
        raise ValueError("--worsening-margin must be in [0.002, 0.05]")
    if not 0.08 <= args.pulse_speed <= 0.14:
        raise ValueError("--pulse-speed must be in [0.08, 0.14]")
    if not 0.12 <= args.min_pulse <= args.max_pulse <= 0.60:
        raise ValueError("pulse durations must satisfy 0.12 <= min <= max <= 0.60")
    if args.pulse_gain <= 0.0 or args.max_steps <= 0:
        raise ValueError("pulse gain and max steps must be positive")


def run_offline(args):
    image = cv2.imread(args.image)
    if image is None:
        raise RuntimeError("cannot read image: %s" % args.image)
    detected, details, _ = detect_yellow_lane(image)
    output = draw_detection(
        image, detected, details, args.target_center_ratio, args.deadband)
    if not cv2.imwrite(args.output, output):
        raise RuntimeError("cannot write image: %s" % args.output)
    print("[yellow-align] image=%s detected=%s candidates=%d" % (
        args.image, detected, details["candidate_count"]), flush=True)
    print("[yellow-align] left=%s right=%s center=%s width=%s output=%s" % (
        "none" if details["left"] is None else
        "%.3f" % (details["left"]["reference_x"] /
                   details["image_size"][0]),
        "none" if details["right"] is None else
        "%.3f" % (details["right"]["reference_x"] /
                   details["image_size"][0]),
        "none" if details["lane_center_ratio"] is None else
        "%.3f" % details["lane_center_ratio"],
        "none" if details["lane_width_ratio"] is None else
        "%.3f" % details["lane_width_ratio"], args.output), flush=True)
    return 0 if detected else 2


def run_robot(args):
    import rclpy
    from cv_bridge import CvBridge
    from protocol.msg import MotionServoCmd
    from rclpy.qos import QoSProfile, QoSReliabilityPolicy
    from sensor_msgs.msg import Image

    from action.robot_motion_common import RobotMotionNode, validate_bms
    from detect.gc02m1_rgb_camera import Gc02m1RgbPublisher

    class YellowAlignNode(RobotMotionNode):
        def __init__(self):
            RobotMotionNode.__init__(
                self, "yellow_line_lateral_align", args.namespace)
            self.bridge = CvBridge()
            self.frame = None
            self.frame_number = 0
            self.camera = Gc02m1RgbPublisher(self, self.namespace)
            qos = QoSProfile(
                depth=1, reliability=QoSReliabilityPolicy.BEST_EFFORT)
            self.create_subscription(
                Image, self.camera.topic, self._on_image, qos)
            self.publisher = self.create_publisher(
                MotionServoCmd, self.namespace + "/motion_servo_cmd", 10)
            self.servo_active = False

        def _on_image(self, message):
            self.frame = self.bridge.imgmsg_to_cv2(
                message, desired_encoding="bgr8")
            self.frame_number += 1

        @staticmethod
        def servo_message(command_type, lateral_speed=0.0):
            message = MotionServoCmd()
            message.motion_id = WALK_ADAPTIVELY
            message.cmd_type = command_type
            message.cmd_source = MotionServoCmd.APP
            message.vel_des = [0.0, float(lateral_speed), 0.0]
            message.step_height = [0.05, 0.05]
            return message

        def send_lateral(self, speed):
            self.publisher.publish(self.servo_message(
                MotionServoCmd.SERVO_START, speed))

        def hold_command(self, speed, duration):
            """Keep one 304 session alive using the official repeated START pattern."""
            self.servo_active = True
            deadline = time.monotonic() + float(duration)
            while time.monotonic() < deadline:
                self.send_lateral(speed)
                rclpy.spin_once(self, timeout_sec=0.01)
                time.sleep(0.04)

        def begin_adaptive_idle(self, duration):
            # Consume the fixed gait-entry transient before the first camera
            # baseline.  Do not repeatedly END/START between visual pulses.
            self.hold_command(0.0, duration)

        def hold_zero(self, duration):
            if not self.servo_active:
                raise RuntimeError("adaptive gait is not active")
            self.hold_command(0.0, duration)

        def end_servo(self):
            if not self.servo_active:
                return
            for _ in range(10):
                self.send_lateral(0.0)
                rclpy.spin_once(self, timeout_sec=0.01)
                time.sleep(0.03)
            end = self.servo_message(MotionServoCmd.SERVO_END)
            for _ in range(8):
                self.publisher.publish(end)
                rclpy.spin_once(self, timeout_sec=0.01)
                time.sleep(0.03)
            self.servo_active = False

        def move_pulse(self, lateral_speed, duration):
            if not self.servo_active:
                raise RuntimeError("adaptive gait is not active")
            self.hold_command(lateral_speed, duration)
            # Decelerate inside the same 304 session.  The longer stationary
            # hold used for vision follows in measure_while_still().
            self.hold_command(0.0, 0.15)

    rclpy.init()
    node = YellowAlignNode()
    try:
        node.camera.start()
        deadline = time.monotonic() + 8.0
        while node.frame is None and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            node.camera.check()
        if node.frame is None:
            raise RuntimeError("RGB frame timeout")

        if not args.confirm or args.authorization != AUTHORIZATION:
            detected, details, _ = detect_yellow_lane(node.frame.copy())
            debug = draw_detection(
                node.frame, detected, details,
                args.target_center_ratio, args.deadband)
            if not cv2.imwrite(args.output, debug):
                raise RuntimeError("cannot write debug image: %s" % args.output)
            print("[yellow-align] dry-run detected=%s center=%s output=%s" % (
                detected,
                "none" if details["lane_center_ratio"] is None else
                "%.3f" % details["lane_center_ratio"], args.output), flush=True)
            print("[yellow-align] add --confirm --authorization %s to move" %
                  AUTHORIZATION, flush=True)
            return 0

        # Hardware checks are required only after explicit motion approval.
        node.wait_core_services()
        # Keep charging/fault checks, but do not impose an SOC percentage floor.
        validate_bms(node.read_bms(), 0)
        node.validate_status(node.wait_first_status(), allow_transition=True)
        response = node.send_motion(RECOVERY_STAND, 20.0)
        if response is None:
            raise RuntimeError("recovery stand timed out")
        node.wait_motion_complete(RECOVERY_STAND, 10.0)

        print("[yellow-align] starting one persistent 304 session at zero speed; "
              "consuming gait-entry transient", flush=True)
        node.begin_adaptive_idle(args.startup_settle)

        started = time.monotonic()

        def measure_while_still():
            """Measure one boundary mode from stationary camera frames."""
            node.hold_zero(args.settle_time)
            node.camera.check()

            mode = None
            values = []
            last_measurement_frame = node.frame_number
            deadline = time.monotonic() + 2.5
            spread = float("inf")
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.08)
                node.camera.check()
                if (node.frame is None or
                        node.frame_number == last_measurement_frame):
                    continue
                last_measurement_frame = node.frame_number
                _, details, _ = detect_yellow_lane(node.frame.copy())
                width = float(details["image_size"][0])
                if details["left"] is not None and details["right"] is not None:
                    current_mode = "both"
                    value = 0.5 * (
                        details["left"]["reference_x"] +
                        details["right"]["reference_x"]) / width
                elif details["right"] is not None:
                    current_mode = "right"
                    value = details["right"]["reference_x"] / width
                elif details["left"] is not None:
                    current_mode = "left"
                    value = details["left"]["reference_x"] / width
                else:
                    continue
                if current_mode != mode:
                    mode = current_mode
                    values = []
                values.append(float(value))
                if len(values) > args.stable_frames:
                    values.pop(0)
                if len(values) == args.stable_frames:
                    spread = max(values) - min(values)
                    if spread <= args.max_static_spread:
                        break

            if len(values) < args.stable_frames:
                raise RuntimeError("yellow boundary unavailable while stationary")
            if spread > args.max_static_spread:
                raise RuntimeError(
                    "yellow boundary unstable while stationary: spread=%.3f" % spread)
            value = float(statistics.median(values))
            target = {
                "both": args.target_center_ratio,
                "left": CALIBRATED_LEFT_RATIO,
                "right": CALIBRATED_RIGHT_RATIO,
            }[mode]
            return mode, value, target, value - target, spread

        previous = None
        no_improvement_count = 0
        # Official body-frame convention predicts this initial polarity:
        # negative image error (robot right of lane) requires positive vy.
        # The first effective in-session pulse verifies it once; unlike the
        # old END/START pulses, this measurement is not polluted by gait entry.
        polarity = -1.0
        polarity_locked = False
        polarity_flipped = False
        for step in range(1, args.max_steps + 1):
            if time.monotonic() - started >= args.timeout:
                break
            mode, value, target, error, spread = measure_while_still()
            print(
                "[yellow-align] still step=%d mode=%s value=%.3f "
                "target=%.3f error=%+.3f spread=%.3f" % (
                    step, mode, value, target, error, spread), flush=True)

            detected, details, _ = detect_yellow_lane(node.frame.copy())
            debug = draw_detection(
                node.frame, detected, details,
                args.target_center_ratio, args.deadband)
            cv2.imwrite(os.path.join(HERE, "alignment_latest.jpg"), debug)

            if previous is not None:
                if previous["mode"] == "both" and mode != "both":
                    raise RuntimeError(
                        "both yellow boundaries degraded to %s after pulse; "
                        "stopped before leaving lane" % mode)
                if mode == previous["mode"]:
                    improvement = abs(previous["error"]) - abs(error)
                    print("[yellow-align] pulse result improvement=%+.3f" %
                          improvement, flush=True)
                    if improvement < -args.worsening_margin:
                        if not polarity_locked and not polarity_flipped:
                            polarity *= -1.0
                            polarity_flipped = True
                            no_improvement_count = 0
                            print(
                                "[yellow-align] first effective pulse moved "
                                "away by %.3f; reversing camera-to-vy polarity "
                                "once inside the same 304 session" %
                                (-improvement), flush=True)
                        else:
                            raise RuntimeError(
                                "last pulse increased alignment error by %.3f; "
                                "stopped as wrong-direction protection" %
                                (-improvement))
                    elif improvement >= args.minimum_improvement:
                        polarity_locked = True
                        no_improvement_count = 0
                        print("[yellow-align] camera-to-vy polarity locked=%+.0f" %
                              polarity, flush=True)
                    else:
                        no_improvement_count += 1
                    if no_improvement_count >= 2:
                        raise RuntimeError(
                            "two lateral pulses did not improve alignment; stopped")
                else:
                    # A single boundary becoming a valid pair is useful, but
                    # the two calibration targets are not directly comparable.
                    no_improvement_count = 0
            if mode == "both" and abs(error) <= args.deadband:
                node.end_servo()
                node.send_motion(RECOVERY_STAND, 20.0)
                print("[yellow-align] alignment complete", flush=True)
                return 0

            duration = min(
                args.max_pulse,
                max(args.min_pulse, args.pulse_gain * abs(error)))
            lateral_speed = polarity * math.copysign(
                args.pulse_speed, error)
            print("[yellow-align] pulse vy=%+.3f duration=%.2fs" % (
                lateral_speed, duration), flush=True)
            previous = {"mode": mode, "error": error,
                        "vy": lateral_speed, "duration": duration}
            node.move_pulse(lateral_speed, duration)

        raise RuntimeError(
            "alignment did not converge in %d steps / %.1fs" % (
                args.max_steps, args.timeout))
    finally:
        try:
            node.end_servo()
        except Exception:
            pass
        node.destroy_node()
        rclpy.shutdown()


def main(argv=None):
    args = parse_args(argv)
    validate_args(args)
    if args.image:
        return run_offline(args)
    return run_robot(args)


if __name__ == "__main__":
    raise SystemExit(main())
