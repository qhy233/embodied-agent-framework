#!/usr/bin/env python3
"""Detect a complete or top-edge-clipped orange ball in the RGB image."""

import argparse
import os
import sys
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import Image


STAGE4_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if STAGE4_DIR not in sys.path:
    sys.path.insert(0, STAGE4_DIR)

from voice import CompetitionVoice
try:
    from .gc02m1_rgb_camera import Gc02m1RgbPublisher
except ImportError:
    from gc02m1_rgb_camera import Gc02m1RgbPublisher


DEFAULT_NS = "/mi_desktop_48_b0_2d_7a_ff_fe"


def find_contours(mask):
    result = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return result[0] if len(result) == 2 else result[1]


def detect_orange_ball(image, center_width=240, top_height=360,
                       min_block_width=24, min_block_height=8,
                       min_area=300, min_fill_ratio=0.35, orange_h_min=5,
                       orange_h_max=22, min_saturation=100,
                       min_value=150):
    """Return one-frame detection for a complete or clipped orange ball.

    Only the center 240x360 ROI is inspected. A component may touch the image
    top edge, so a full circular contour and a 30-pixel visible height are not
    required. Width, visible area and orange fill still reject tiny noise.
    """
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a BGR image")
    if (center_width <= 0 or top_height <= 0 or min_block_width <= 0 or
            min_block_height <= 0 or min_area <= 0):
        raise ValueError("dimensions must be positive")
    if not 0.0 <= min_fill_ratio <= 1.0:
        raise ValueError("min_fill_ratio must be between 0 and 1")
    if not 0 <= orange_h_min <= orange_h_max <= 179:
        raise ValueError("orange hue range must be within 0..179")

    image_height, image_width = image.shape[:2]
    roi_width = min(int(center_width), image_width)
    roi_height = min(int(top_height), image_height)
    x0 = (image_width - roi_width) // 2
    x1 = x0 + roi_width
    y0 = 0
    y1 = roi_height
    roi = image[y0:y1, x0:x1]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    orange_mask = cv2.inRange(
        hsv,
        np.array((orange_h_min, min_saturation, min_value), dtype=np.uint8),
        np.array((orange_h_max, 255, 255), dtype=np.uint8),
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    clean_mask = cv2.morphologyEx(orange_mask, cv2.MORPH_CLOSE, kernel)
    clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_OPEN, kernel)

    candidates = []
    for contour in find_contours(clean_mask):
        x, y, width, height = cv2.boundingRect(contour)
        if width < min_block_width or height < min_block_height:
            continue
        orange_pixels = int(cv2.countNonZero(
            clean_mask[y:y + height, x:x + width]))
        if orange_pixels < min_area:
            continue
        fill_ratio = float(orange_pixels) / float(width * height)
        if fill_ratio < min_fill_ratio:
            continue
        candidates.append({
            "x": x,
            "y": y,
            "width": width,
            "height": height,
            "orange_pixels": orange_pixels,
            "fill_ratio": fill_ratio,
            "touches_top": y <= 2,
        })

    # The requested scan order is top to bottom. Prefer the first valid area.
    candidates.sort(key=lambda item: (item["y"], -item["orange_pixels"]))
    full_mask = np.zeros((image_height, image_width), dtype=np.uint8)
    full_mask[y0:y1, x0:x1] = clean_mask
    details = {
        "roi": (x0, y0, x1, y1),
        "candidates": candidates,
        "best": candidates[0] if candidates else None,
    }
    return bool(candidates), details, full_mask


class OrangeBallNode(Node):
    def __init__(self, args):
        super().__init__("orange_ball_detector")
        self.args = args
        self.namespace = args.namespace.rstrip("/")
        self.bridge = CvBridge()
        self.latest_frame = None
        self.frame_number = 0
        self.camera_backend = Gc02m1RgbPublisher(self, self.namespace)
        self.topic = self.camera_backend.topic
        self.voice = None if args.no_voice else CompetitionVoice(
            self, self.namespace)
        qos = QoSProfile(
            depth=1,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
        )
        self.subscription = self.create_subscription(
            Image, self.topic, self.on_image, qos)

    def on_image(self, message):
        try:
            self.latest_frame = self.bridge.imgmsg_to_cv2(
                message, desired_encoding="bgr8")
            self.frame_number += 1
        except Exception as error:
            self.get_logger().error("image conversion failed: %s" % error)

    def start_camera(self):
        self.camera_backend.start()


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Detect a complete or clipped orange ball in center RGB ROI")
    parser.add_argument("--namespace", default=DEFAULT_NS)
    parser.add_argument("--center-width", type=int, default=240)
    parser.add_argument("--top-height", type=int, default=360)
    parser.add_argument("--min-block-width", type=int, default=24)
    parser.add_argument("--min-block-height", type=int, default=8)
    parser.add_argument("--min-area", type=int, default=300)
    parser.add_argument("--min-fill-ratio", type=float, default=0.35)
    parser.add_argument("--orange-h-min", type=int, default=5)
    parser.add_argument("--orange-h-max", type=int, default=22)
    parser.add_argument("--min-saturation", type=int, default=100)
    parser.add_argument("--min-value", type=int, default=150)
    parser.add_argument("--confirm-frames", type=int, default=2)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--frame-timeout", type=float, default=8.0)
    parser.add_argument("--service-timeout", type=float, default=5.0)
    parser.add_argument("--no-start-camera", action="store_true")
    parser.add_argument("--exit-on-detect", action="store_true")
    parser.add_argument("--no-voice", action="store_true")
    parser.add_argument("--voice-timeout", type=float, default=12.0)
    parser.add_argument("--show", action="store_true")
    return parser.parse_args(argv)


def validate_args(args):
    if args.center_width <= 0 or args.top_height <= 0:
        raise SystemExit("ROI dimensions must be positive")
    if args.min_block_width <= 0 or args.min_block_height <= 0:
        raise SystemExit("block dimensions must be positive")
    if args.min_area <= 0:
        raise SystemExit("--min-area must be positive")
    if not 0.0 <= args.min_fill_ratio <= 1.0:
        raise SystemExit("--min-fill-ratio must be between 0 and 1")
    if not 0 <= args.orange_h_min <= args.orange_h_max <= 179:
        raise SystemExit("orange hue range must satisfy 0 <= min <= max <= 179")
    if not 0 <= args.min_saturation <= 255 or not 0 <= args.min_value <= 255:
        raise SystemExit("HSV thresholds must be within 0..255")
    if args.confirm_frames <= 0 or args.voice_timeout <= 0:
        raise SystemExit("frame and voice thresholds must be positive")
    if args.show and not os.environ.get("DISPLAY"):
        raise SystemExit("--show requires DISPLAY; reconnect with ssh -Y")


def detect_frame(frame, args):
    return detect_orange_ball(
        frame,
        center_width=args.center_width,
        top_height=args.top_height,
        min_block_width=args.min_block_width,
        min_block_height=args.min_block_height,
        min_area=args.min_area,
        min_fill_ratio=args.min_fill_ratio,
        orange_h_min=args.orange_h_min,
        orange_h_max=args.orange_h_max,
        min_saturation=args.min_saturation,
        min_value=args.min_value,
    )


def candidate_description(details):
    best = details["best"]
    if best is None:
        return "none"
    return "(%d,%d,%dx%d area=%d fill=%.3f clipped=%s)" % (
        best["x"], best["y"], best["width"], best["height"],
        best["orange_pixels"], best["fill_ratio"], best["touches_top"])


def draw_result(frame, confirmed, details):
    x0, y0, x1, y1 = details["roi"]
    cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), (255, 180, 0), 1)
    for item in details["candidates"]:
        color = (0, 255, 0) if item is details["best"] else (0, 180, 255)
        bx0 = x0 + item["x"]
        by0 = y0 + item["y"]
        cv2.rectangle(
            frame, (bx0, by0),
            (bx0 + item["width"] - 1, by0 + item["height"] - 1),
            color, 2)
    label = "ORANGE BALL %s" % ("YES" if confirmed else "NO")
    color = (0, 255, 0) if confirmed else (0, 255, 255)
    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, color, 2, cv2.LINE_AA)


def run(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    validate_args(args)
    rclpy.init()
    node = OrangeBallNode(args)
    consecutive = 0
    last_frame_number = -1
    last_report = 0.0
    confirmed = False
    voice_attempted = False
    try:
        if not args.no_start_camera:
            node.start_camera()
        print("[orange-ball] waiting for %s" % node.topic)
        deadline = time.monotonic() + args.frame_timeout
        while rclpy.ok() and node.latest_frame is None:
            rclpy.spin_once(node, timeout_sec=0.1)
            node.camera_backend.check()
            if time.monotonic() >= deadline:
                raise RuntimeError("no RGB frame received")

        print("[orange-ball] upper ROI=%dx%d min=%dx%d area>=%d fill>=%.2f "
              "HSV H=%d..%d S>=%d V>=%d" % (
                  args.center_width, args.top_height, args.min_block_width,
                  args.min_block_height, args.min_area, args.min_fill_ratio,
                  args.orange_h_min, args.orange_h_max,
                  args.min_saturation, args.min_value))
        if args.show:
            cv2.namedWindow("Orange ball detector", cv2.WINDOW_NORMAL)

        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.03)
            node.camera_backend.check()
            if node.frame_number == last_frame_number:
                continue
            last_frame_number = node.frame_number
            frame = node.latest_frame.copy()
            detected, details, _ = detect_frame(frame, args)
            consecutive = consecutive + 1 if detected else 0
            confirmed = consecutive >= args.confirm_frames

            now = time.monotonic()
            if confirmed or now - last_report >= 0.5:
                print("[orange-ball] detected=%s consecutive=%d "
                      "candidates=%d best=%s" % (
                          confirmed, consecutive, len(details["candidates"]),
                          candidate_description(details)))
                last_report = now

            if confirmed and not voice_attempted and node.voice:
                voice_attempted = True
                node.voice.announce_orange_ball()

            if args.show:
                draw_result(frame, confirmed, details)
                cv2.imshow("Orange ball detector", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

            if confirmed and args.exit_on_detect:
                print("[orange-ball] HAS_ORANGE_BALL")
                if node.voice and node.voice.pending:
                    node.voice.wait(args.voice_timeout)
                return 0
    except KeyboardInterrupt:
        print("\n[orange-ball] interrupted")
    finally:
        cv2.destroyAllWindows()
        node.camera_backend.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if confirmed else 1


if __name__ == "__main__":
    raise SystemExit(run())
