#!/usr/bin/env python3
"""Detect a thick red height-limit bar in the head RGB image."""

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
def detect_red_height_bar(image, center_width=180, band_height=30,
                          min_red_ratio=0.45, min_saturation=60,
                          min_value=90):
    """Return (detected, details, mask) for one BGR image.

    The detector takes a center_width-wide vertical ROI and scans every
    band_height-high horizontal band from top to bottom. A bar is present
    when the reddest band's red-pixel ratio reaches min_red_ratio.
    """
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a BGR image")
    if center_width <= 0 or band_height <= 0:
        raise ValueError("ROI dimensions must be positive")
    if not 0.0 <= min_red_ratio <= 1.0:
        raise ValueError("min_red_ratio must be between 0 and 1")

    height, width = image.shape[:2]
    roi_width = min(int(center_width), width)
    scan_height = min(int(band_height), height)
    x0 = (width - roi_width) // 2
    x1 = x0 + roi_width

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    red_low = cv2.inRange(
        hsv,
        np.array((0, min_saturation, min_value), dtype=np.uint8),
        np.array((8, 255, 255), dtype=np.uint8),
    )
    red_high = cv2.inRange(
        hsv,
        np.array((175, min_saturation, min_value), dtype=np.uint8),
        np.array((179, 255, 255), dtype=np.uint8),
    )
    red_mask = cv2.bitwise_or(red_low, red_high)

    # Count red pixels in every possible horizontal band using row sums.
    roi_red = (red_mask[:, x0:x1] > 0).astype(np.uint8)
    red_per_row = roi_red.sum(axis=1, dtype=np.int32)
    cumulative = np.concatenate((np.array([0], dtype=np.int64),
                                 np.cumsum(red_per_row, dtype=np.int64)))
    band_counts = cumulative[scan_height:] - cumulative[:-scan_height]
    best_y = int(np.argmax(band_counts))
    best_count = int(band_counts[best_y])
    pixel_count = roi_width * scan_height
    best_ratio = float(best_count) / float(pixel_count)

    details = {
        "x0": x0,
        "x1": x1,
        "y0": best_y,
        "y1": best_y + scan_height,
        "red_pixels": best_count,
        "total_pixels": pixel_count,
        "red_ratio": best_ratio,
    }
    return best_ratio >= min_red_ratio, details, red_mask


class HeightBarDetector(Node):
    def __init__(self, args):
        super().__init__("red_height_bar_detector")
        self.args = args
        self.namespace = args.namespace.rstrip("/")
        self.topic = self.namespace + "/image_rgb"
        self.bridge = CvBridge()
        self.latest_frame = None
        self.frame_number = 0
        self.camera_backend = Gc02m1RgbPublisher(self, self.namespace)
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
        description="Detect a red height-limit bar in the head RGB stream")
    parser.add_argument("--namespace", default=DEFAULT_NS)
    parser.add_argument("--center-width", type=int, default=180)
    parser.add_argument("--band-height", type=int, default=30)
    parser.add_argument("--min-red-ratio", type=float, default=0.45)
    parser.add_argument("--min-saturation", type=int, default=60)
    parser.add_argument("--min-value", type=int, default=90)
    parser.add_argument("--confirm-frames", type=int, default=5)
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
    if args.center_width <= 0 or args.band_height <= 0:
        raise SystemExit("ROI dimensions must be positive")
    if not 0.0 <= args.min_red_ratio <= 1.0:
        raise SystemExit("--min-red-ratio must be between 0 and 1")
    if not 0 <= args.min_saturation <= 255 or not 0 <= args.min_value <= 255:
        raise SystemExit("HSV thresholds must be between 0 and 255")
    if args.confirm_frames <= 0:
        raise SystemExit("--confirm-frames must be positive")
    if args.voice_timeout <= 0:
        raise SystemExit("--voice-timeout must be positive")
    if args.show and not os.environ.get("DISPLAY"):
        raise SystemExit("--show requires DISPLAY; reconnect with ssh -Y")


def draw_result(frame, detected, details):
    color = (0, 255, 0) if detected else (0, 255, 255)
    cv2.rectangle(frame, (details["x0"], 0),
                  (details["x1"] - 1, frame.shape[0] - 1),
                  (255, 180, 0), 1)
    cv2.rectangle(frame, (details["x0"], details["y0"]),
                  (details["x1"] - 1, details["y1"] - 1), color, 2)
    label = "HEIGHT BAR %s  red=%.1f%%" % (
        "YES" if detected else "NO", details["red_ratio"] * 100.0)
    cv2.putText(frame, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, color, 2, cv2.LINE_AA)


def run(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    validate_args(args)
    rclpy.init()
    node = HeightBarDetector(args)
    consecutive = 0
    last_frame_number = -1
    last_report = 0.0
    detected_confirmed = False
    voice_attempted = False
    try:
        if not args.no_start_camera:
            node.start_camera()
        print("[height-bar] waiting for %s" % node.topic)
        deadline = time.monotonic() + args.frame_timeout
        while rclpy.ok() and node.latest_frame is None:
            rclpy.spin_once(node, timeout_sec=0.1)
            node.camera_backend.check()
            if time.monotonic() >= deadline:
                raise RuntimeError("no RGB frame received")

        print("[height-bar] scanning center %dx%d; Ctrl+C to quit" % (
            args.center_width, args.band_height))
        if args.show:
            cv2.namedWindow("Red height bar", cv2.WINDOW_NORMAL)

        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.03)
            node.camera_backend.check()
            if node.frame_number == last_frame_number:
                continue
            last_frame_number = node.frame_number
            frame = node.latest_frame.copy()
            detected, details, _ = detect_red_height_bar(
                frame,
                center_width=args.center_width,
                band_height=args.band_height,
                min_red_ratio=args.min_red_ratio,
                min_saturation=args.min_saturation,
                min_value=args.min_value,
            )
            consecutive = consecutive + 1 if detected else 0
            detected_confirmed = consecutive >= args.confirm_frames

            now = time.monotonic()
            if detected_confirmed or now - last_report >= 0.5:
                print("[height-bar] detected=%s consecutive=%d "
                      "best_y=%d:%d red_ratio=%.3f" % (
                          detected_confirmed, consecutive,
                          details["y0"], details["y1"],
                          details["red_ratio"]))
                last_report = now

            if detected_confirmed and not voice_attempted and node.voice:
                voice_attempted = True
                node.voice.announce_height_bar()

            if args.show:
                draw_result(frame, detected_confirmed, details)
                cv2.imshow("Red height bar", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

            if detected_confirmed and args.exit_on_detect:
                print("[height-bar] HAS_HEIGHT_BAR")
                if node.voice and node.voice.pending:
                    node.voice.wait(args.voice_timeout)
                return 0
    except KeyboardInterrupt:
        print("\n[height-bar] interrupted")
    finally:
        cv2.destroyAllWindows()
        node.camera_backend.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if detected_confirmed else 1


if __name__ == "__main__":
    raise SystemExit(run())
