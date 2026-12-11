#!/usr/bin/env python3
"""Measure/save the RGB appearance of a successful orange-ball reach pose.

This tool never publishes a motion command.  First place the dog manually at a
pose that has been verified with a soft ball, then save the stable image-space
reference.  A later alignment controller can use centre_error and width_px
without pretending that uncalibrated pixels are metric distance.
"""

import argparse
import json
import os
import statistics
import sys
import time

import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import Image


STAGE4_DIR = os.path.dirname(os.path.abspath(__file__))
if STAGE4_DIR not in sys.path:
    sys.path.insert(0, STAGE4_DIR)

from detect.gc02m1_rgb_camera import Gc02m1RgbPublisher  # noqa: E402
from detect.orange_ball_detector import detect_orange_ball  # noqa: E402


DEFAULT_NS = "/mi_desktop_48_b0_2d_7a_ff_fe"
DEFAULT_REFERENCE = os.path.join(STAGE4_DIR, "orange_reach_position.json")


class MeasureNode(Node):
    def __init__(self, namespace):
        Node.__init__(self, "measure_orange_reach_pose")
        self.namespace = namespace.rstrip("/")
        self.bridge = CvBridge()
        self.frame = None
        self.frame_number = 0
        self.camera = Gc02m1RgbPublisher(self, self.namespace)
        qos = QoSProfile(
            depth=1, reliability=QoSReliabilityPolicy.BEST_EFFORT)
        self.subscription = self.create_subscription(
            Image, self.camera.topic, self._on_image, qos)

    def _on_image(self, message):
        try:
            self.frame = self.bridge.imgmsg_to_cv2(
                message, desired_encoding="bgr8")
            self.frame_number += 1
        except Exception as error:
            self.get_logger().error("image conversion failed: %s" % error)


def median(values):
    return float(statistics.median(values))


def mad(values):
    centre = median(values)
    return median([abs(float(value) - centre) for value in values])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--namespace", default=DEFAULT_NS)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--save-reference", action="store_true")
    parser.add_argument("--reference", default=DEFAULT_REFERENCE)
    parser.add_argument("--compare", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.samples < 5 or args.timeout <= 0.0:
        raise SystemExit("--samples must be >=5 and --timeout must be positive")
    rclpy.init()
    node = MeasureNode(args.namespace)
    observations = []
    try:
        node.camera.start()
        print("[orange-pose] RECORD ONLY; no motion command is created",
              flush=True)
        print("[orange-pose] topic=%s samples=%d" % (
            node.camera.topic, args.samples), flush=True)
        deadline = time.monotonic() + args.timeout
        last_frame = -1
        while len(observations) < args.samples and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.10)
            node.camera.check()
            if node.frame is None or node.frame_number == last_frame:
                continue
            last_frame = node.frame_number
            frame = node.frame.copy()
            detected, details, _ = detect_orange_ball(frame)
            if not detected or details["best"] is None:
                continue
            best = details["best"]
            roi_x0, roi_y0, _, _ = details["roi"]
            height, width = frame.shape[:2]
            centre_x = roi_x0 + best["x"] + 0.5 * best["width"]
            centre_y = roi_y0 + best["y"] + 0.5 * best["height"]
            observations.append({
                "center_error": (centre_x - 0.5 * width) /
                                max(1.0, 0.5 * width),
                "center_x_px": centre_x,
                "center_y_px": centre_y,
                "width_px": float(best["width"]),
                "visible_height_px": float(best["height"]),
                "fill_ratio": float(best["fill_ratio"]),
                "touches_top": bool(best["touches_top"]),
                "image_width": int(width),
                "image_height": int(height),
            })
            if len(observations) == 1 or len(observations) % 5 == 0:
                print("[orange-pose] valid=%d/%d center=%+.3f width=%.1fpx "
                      "visible_h=%.1fpx clipped=%s" % (
                          len(observations), args.samples,
                          observations[-1]["center_error"],
                          observations[-1]["width_px"],
                          observations[-1]["visible_height_px"],
                          observations[-1]["touches_top"]), flush=True)
        if len(observations) < args.samples:
            raise RuntimeError("only %d/%d valid orange-ball frames" % (
                len(observations), args.samples))

        fields = ("center_error", "center_x_px", "center_y_px", "width_px",
                  "visible_height_px", "fill_ratio")
        metrics = {}
        stability = {}
        for field in fields:
            values = [item[field] for item in observations]
            metrics[field] = median(values)
            stability[field + "_mad"] = mad(values)
        result = {
            "schema": "stage4-orange-reach-image-reference-v1",
            "created_unix": time.time(),
            "topic": node.camera.topic,
            "known_ball_diameter_m": 0.20,
            "samples": len(observations),
            "image_width": observations[0]["image_width"],
            "image_height": observations[0]["image_height"],
            "metrics": metrics,
            "stability": stability,
            "touches_top_fraction": sum(
                1 for item in observations if item["touches_top"]) /
                float(len(observations)),
        }
        print("[orange-pose] RESULT center_error=%+.4f width=%.1fpx "
              "center_y=%.1fpx MAD(center)=%.4f MAD(width)=%.2fpx" % (
                  metrics["center_error"], metrics["width_px"],
                  metrics["center_y_px"],
                  stability["center_error_mad"],
                  stability["width_px_mad"]), flush=True)

        if args.compare:
            with open(args.reference, "r") as stream:
                reference = json.load(stream)
            ref = reference["metrics"]
            print("[orange-pose] DELTA center=%+.4f width=%+.1fpx "
                  "center_y=%+.1fpx" % (
                      metrics["center_error"] - ref["center_error"],
                      metrics["width_px"] - ref["width_px"],
                      metrics["center_y_px"] - ref["center_y_px"]),
                  flush=True)

        if args.save_reference:
            temporary = args.reference + ".tmp"
            with open(temporary, "w") as stream:
                json.dump(result, stream, ensure_ascii=False,
                          indent=2, sort_keys=True)
                stream.write("\n")
            os.rename(temporary, args.reference)
            print("[orange-pose] saved reference: %s" % args.reference,
                  flush=True)
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        print("[orange-pose] stopped: %s" % error, file=sys.stderr, flush=True)
        return 1
    finally:
        node.camera.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
