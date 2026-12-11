#!/usr/bin/env python3
"""Detect two separated blue blocks in the bottom-center RGB ROI."""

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


def detect_blue_double_obstacle(image, roi_width=400, roi_height=60,
                                min_block_width=30, min_block_height=20,
                                min_fill_ratio=0.60, min_gap=5,
                                bottom_margin=10, blue_h_min=90,
                                blue_h_max=112, min_saturation=30,
                                min_value=80):
    """Return (detected, details, full_mask) for one BGR image.

    Only the bottom-center ROI is inspected. The 400-pixel width tolerates
    moderate left/right displacement of the obstacle pair. Blue is an HSV
    range. A valid
    result needs two disconnected blue components, each at least the requested
    block size and close to the bottom edge, with a horizontal gap between
    their bounding boxes.
    """
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a BGR image")
    if roi_width <= 0 or roi_height <= 0:
        raise ValueError("ROI dimensions must be positive")
    if min_block_width <= 0 or min_block_height <= 0:
        raise ValueError("block dimensions must be positive")
    if not 0.0 <= min_fill_ratio <= 1.0:
        raise ValueError("min_fill_ratio must be between 0 and 1")
    if not 0 <= blue_h_min <= blue_h_max <= 179:
        raise ValueError("blue hue range must be within 0..179")

    image_height, image_width = image.shape[:2]
    actual_roi_width = min(int(roi_width), image_width)
    actual_roi_height = min(int(roi_height), image_height)
    x0 = (image_width - actual_roi_width) // 2
    x1 = x0 + actual_roi_width
    y0 = image_height - actual_roi_height
    y1 = image_height
    roi = image[y0:y1, x0:x1]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    blue_mask = cv2.inRange(
        hsv,
        np.array((blue_h_min, min_saturation, min_value), dtype=np.uint8),
        np.array((blue_h_max, 255, 255), dtype=np.uint8),
    )

    # Remove isolated pixels without joining the two physical blocks.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    clean_mask = cv2.morphologyEx(
        blue_mask, cv2.MORPH_OPEN, kernel)

    candidates = []
    for contour in find_contours(clean_mask):
        x, y, width, height = cv2.boundingRect(contour)
        if width < min_block_width or height < min_block_height:
            continue
        if actual_roi_height - (y + height) > bottom_margin:
            continue

        blue_pixels = int(cv2.countNonZero(
            clean_mask[y:y + height, x:x + width]))
        fill_ratio = float(blue_pixels) / float(width * height)
        if fill_ratio < min_fill_ratio:
            continue

        candidates.append({
            "x": x,
            "y": y,
            "width": width,
            "height": height,
            "blue_pixels": blue_pixels,
            "fill_ratio": fill_ratio,
        })

    candidates.sort(key=lambda item: item["x"])
    best_pair = None
    best_score = -1
    for left_index in range(len(candidates)):
        for right_index in range(left_index + 1, len(candidates)):
            left = candidates[left_index]
            right = candidates[right_index]
            gap = right["x"] - (left["x"] + left["width"])
            if gap < min_gap:
                continue
            score = left["blue_pixels"] + right["blue_pixels"]
            if score > best_score:
                best_score = score
                best_pair = (left, right, gap)

    full_mask = np.zeros((image_height, image_width), dtype=np.uint8)
    full_mask[y0:y1, x0:x1] = clean_mask
    details = {
        "roi": (x0, y0, x1, y1),
        "candidates": candidates,
        "pair": best_pair,
    }
    return best_pair is not None, details, full_mask


def detect_bottom_blue_block_tops(
        image, blue_h_min=90, blue_h_max=112,
        min_saturation=30, min_value=80, min_area=5000,
        bottom_contact_rows=10, gap_band_ratio=0.10):
    """Measure the perspective geometry of two bottom blue blocks.

    This detector is deliberately separate from the initial two-obstacle
    detector. It searches the full image for two large, bottom-connected
    components. As the downward-facing camera approaches the obstacles, their
    top edges move down and their inner edges move apart. Both measurements
    are normalized so the trigger is independent of image resolution.
    """
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a BGR image")
    if not 0 <= blue_h_min <= blue_h_max <= 179:
        raise ValueError("blue hue range must be within 0..179")
    if min_area <= 0 or bottom_contact_rows <= 0:
        raise ValueError("area and bottom-contact rows must be positive")
    if not 0.0 < gap_band_ratio <= 0.5:
        raise ValueError("gap_band_ratio must be in (0, 0.5]")

    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        hsv,
        np.array((blue_h_min, min_saturation, min_value), dtype=np.uint8),
        np.array((blue_h_max, 255, 255), dtype=np.uint8),
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    sides = {"left": [], "right": []}
    contact_y = max(0, height - int(bottom_contact_rows))
    for component in range(1, count):
        x, y, component_width, component_height, area = [
            int(value) for value in stats[component]
        ]
        if area < int(min_area):
            continue
        if not np.any(labels[contact_y:height, :] == component):
            continue
        center_x = x + component_width * 0.5
        side = "left" if center_x < width * 0.5 else "right"
        sides[side].append({
            "x": x,
            "y": y,
            "width": component_width,
            "height": component_height,
            "area": area,
            "top_y": y,
            "label": component,
        })

    selected = {}
    for side in ("left", "right"):
        if sides[side]:
            selected[side] = max(sides[side], key=lambda item: item["area"])

    detected = "left" in selected and "right" in selected
    top_y = None
    top_ratio = None
    bottom_gap_ratio = None
    if detected:
        top_y = min(selected["left"]["top_y"], selected["right"]["top_y"])
        top_ratio = float(top_y) / float(height)

        # Use the median over the bottom band, rather than one scan row, so
        # reflections and small mask holes cannot move the trigger abruptly.
        gap_values = []
        first_gap_row = max(0, height - int(round(height * gap_band_ratio)))
        left_label = selected["left"]["label"]
        right_label = selected["right"]["label"]
        for row in range(first_gap_row, height):
            left_pixels = np.flatnonzero(labels[row, :] == left_label)
            right_pixels = np.flatnonzero(labels[row, :] == right_label)
            if left_pixels.size == 0 or right_pixels.size == 0:
                continue
            gap = int(right_pixels.min()) - int(left_pixels.max()) - 1
            if gap >= 0:
                gap_values.append(float(gap) / float(width))
        if gap_values:
            bottom_gap_ratio = float(np.median(np.asarray(gap_values)))

    public_selected = {}
    for side, item in selected.items():
        public_selected[side] = dict(item)
        public_selected[side].pop("label", None)
    return detected, {
        "image_size": (width, height),
        "left": public_selected.get("left"),
        "right": public_selected.get("right"),
        "top_y": top_y,
        "top_ratio": top_ratio,
        "bottom_gap_ratio": bottom_gap_ratio,
    }, mask


class BlueObstacleNode(Node):
    def __init__(self, args):
        super().__init__("blue_double_obstacle_detector")
        self.args = args
        self.namespace = args.namespace.rstrip("/")
        self.camera_backend = Gc02m1RgbPublisher(self, self.namespace)
        self.topic = self.camera_backend.topic
        self.bridge = CvBridge()
        self.latest_frame = None
        self.frame_number = 0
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
        description="Detect two separated blue blocks in the RGB image")
    parser.add_argument("--namespace", default=DEFAULT_NS)
    parser.add_argument("--roi-width", type=int, default=400)
    parser.add_argument("--roi-height", type=int, default=60)
    parser.add_argument("--min-block-width", type=int, default=30)
    parser.add_argument("--min-block-height", type=int, default=20)
    parser.add_argument("--min-fill-ratio", type=float, default=0.60)
    parser.add_argument("--min-gap", type=int, default=5)
    parser.add_argument("--bottom-margin", type=int, default=10)
    parser.add_argument("--blue-h-min", type=int, default=90)
    parser.add_argument("--blue-h-max", type=int, default=112)
    parser.add_argument("--min-saturation", type=int, default=30)
    parser.add_argument("--min-value", type=int, default=80)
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
    if args.roi_width <= 0 or args.roi_height <= 0:
        raise SystemExit("ROI dimensions must be positive")
    if args.min_block_width <= 0 or args.min_block_height <= 0:
        raise SystemExit("block dimensions must be positive")
    if not 0.0 <= args.min_fill_ratio <= 1.0:
        raise SystemExit("--min-fill-ratio must be between 0 and 1")
    if args.min_gap < 0 or args.bottom_margin < 0:
        raise SystemExit("gap and bottom margin must be non-negative")
    if not 0 <= args.blue_h_min <= args.blue_h_max <= 179:
        raise SystemExit("blue hue range must satisfy 0 <= min <= max <= 179")
    if not 0 <= args.min_saturation <= 255 or not 0 <= args.min_value <= 255:
        raise SystemExit("HSV thresholds must be between 0 and 255")
    if args.confirm_frames <= 0:
        raise SystemExit("--confirm-frames must be positive")
    if args.voice_timeout <= 0:
        raise SystemExit("--voice-timeout must be positive")
    if args.show and not os.environ.get("DISPLAY"):
        raise SystemExit("--show requires DISPLAY; reconnect with ssh -Y")


def detect_frame(frame, args):
    return detect_blue_double_obstacle(
        frame,
        roi_width=args.roi_width,
        roi_height=args.roi_height,
        min_block_width=args.min_block_width,
        min_block_height=args.min_block_height,
        min_fill_ratio=args.min_fill_ratio,
        min_gap=args.min_gap,
        bottom_margin=args.bottom_margin,
        blue_h_min=args.blue_h_min,
        blue_h_max=args.blue_h_max,
        min_saturation=args.min_saturation,
        min_value=args.min_value,
    )


def draw_result(frame, confirmed, details):
    roi_x0, roi_y0, roi_x1, roi_y1 = details["roi"]
    cv2.rectangle(frame, (roi_x0, roi_y0),
                  (roi_x1 - 1, roi_y1 - 1), (0, 255, 255), 2)
    pair_items = set()
    if details["pair"] is not None:
        pair_items = {id(details["pair"][0]), id(details["pair"][1])}

    for item in details["candidates"]:
        color = (0, 255, 0) if id(item) in pair_items else (255, 180, 0)
        x0 = roi_x0 + item["x"]
        y0 = roi_y0 + item["y"]
        x1 = x0 + item["width"] - 1
        y1 = y0 + item["height"] - 1
        cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)

    label = "BLUE OBSTACLE %s  candidates=%d" % (
        "YES" if confirmed else "NO", len(details["candidates"]))
    color = (0, 255, 0) if confirmed else (0, 255, 255)
    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, color, 2, cv2.LINE_AA)


def pair_description(details):
    if details["pair"] is None:
        return "none"
    left, right, gap = details["pair"]
    return "left=(%d,%d,%dx%d) right=(%d,%d,%dx%d) gap=%d" % (
        left["x"], left["y"], left["width"], left["height"],
        right["x"], right["y"], right["width"], right["height"],
        gap,
    )


def run(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    validate_args(args)
    rclpy.init()
    node = BlueObstacleNode(args)
    consecutive = 0
    last_frame_number = -1
    last_report = 0.0
    confirmed = False
    voice_attempted = False
    try:
        if not args.no_start_camera:
            node.start_camera()
        print("[blue-obstacle] waiting for %s" % node.topic)
        deadline = time.monotonic() + args.frame_timeout
        while rclpy.ok() and node.latest_frame is None:
            rclpy.spin_once(node, timeout_sec=0.1)
            node.camera_backend.check()
            if time.monotonic() >= deadline:
                raise RuntimeError("no RGB frame received")

        print("[blue-obstacle] ROI=center-bottom %dx%d, blue HSV "
              "H=%d..%d S>=%d V>=%d" % (
                  args.roi_width, args.roi_height,
                  args.blue_h_min, args.blue_h_max,
                  args.min_saturation, args.min_value))
        if args.show:
            cv2.namedWindow("Blue double obstacle", cv2.WINDOW_NORMAL)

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
            if now - last_report >= 0.5:
                print("[blue-obstacle] detected=%s consecutive=%d "
                      "candidates=%d pair=%s" % (
                          confirmed, consecutive,
                          len(details["candidates"]),
                          pair_description(details)))
                last_report = now

            if confirmed and not voice_attempted and node.voice:
                voice_attempted = True
                node.voice.announce_blocked_obstacle()

            if args.show:
                draw_result(frame, confirmed, details)
                cv2.imshow("Blue double obstacle", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

            if confirmed and args.exit_on_detect:
                print("[blue-obstacle] HAS_BLUE_DOUBLE_OBSTACLE")
                if node.voice and node.voice.pending:
                    node.voice.wait(args.voice_timeout)
                return 0
    except KeyboardInterrupt:
        print("\n[blue-obstacle] interrupted")
    finally:
        cv2.destroyAllWindows()
        node.camera_backend.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if confirmed else 1


if __name__ == "__main__":
    raise SystemExit(run())
