#!/usr/bin/env python3
import argparse
import threading
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import Image

from cyberdog_api import CyberDogAPI


DEFAULT_IMAGE_TOPICS = [
    "/mi_desktop_48_b0_2d_7a_ff_fe/image",
    "/rgb_camera/image_raw",
    "/camera/image_raw",
]


class CameraNode(Node):
    def __init__(self, topics):
        super().__init__("orange_spin_stop_camera")
        qos = QoSProfile(depth=5, reliability=QoSReliabilityPolicy.BEST_EFFORT)
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.image = None
        self.topic = None
        self.last_update = 0.0
        for topic in topics:
            self.create_subscription(Image, topic, self._on_image, qos)

    def _on_image(self, msg):
        try:
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception:
            return
        with self.lock:
            self.image = image
            self.topic = msg.header.frame_id
            self.last_update = time.time()

    def latest_image(self):
        with self.lock:
            if self.image is None:
                return None, 0.0
            return self.image.copy(), self.last_update


class CameraListener:
    def __init__(self, topics):
        self.owns_rclpy = False
        if not rclpy.ok():
            rclpy.init(args=None)
            self.owns_rclpy = True
        self.node = CameraNode(topics)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.running = True
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()

    def _spin(self):
        while self.running:
            try:
                self.executor.spin_once(timeout_sec=0.1)
            except Exception:
                time.sleep(0.02)

    def wait_for_image(self, timeout):
        deadline = time.time() + timeout
        while time.time() < deadline:
            image, stamp = self.node.latest_image()
            if image is not None and time.time() - stamp < 1.0:
                return True
            time.sleep(0.05)
        return False

    def latest_image(self):
        return self.node.latest_image()

    def close(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.executor.remove_node(self.node)
        self.node.destroy_node()
        if self.owns_rclpy and rclpy.ok():
            rclpy.shutdown()


def detect_orange_center(image, center_ratio, min_area_ratio):
    height, width = image.shape[:2]
    roi_w = int(width * center_ratio)
    roi_h = int(height * center_ratio)
    x0 = max(0, (width - roi_w) // 2)
    y0 = max(0, (height - roi_h) // 2)
    x1 = min(width, x0 + roi_w)
    y1 = min(height, y0 + roi_h)
    roi = image[y0:y1, x0:x1]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lower = np.array([5, 80, 80], dtype=np.uint8)
    upper = np.array([28, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    found = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = found[0] if len(found) == 2 else found[1]
    max_area = 0.0
    best_center = None
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area > max_area:
            moments = cv2.moments(contour)
            if moments["m00"] > 1e-6:
                cx = x0 + moments["m10"] / moments["m00"]
                cy = y0 + moments["m01"] / moments["m00"]
                best_center = (cx, cy)
            max_area = area

    area_ratio = max_area / float(max(1, roi.shape[0] * roi.shape[1]))
    detected = area_ratio >= min_area_ratio
    return detected, area_ratio, max_area, best_center, (x0, y0, x1, y1)


def run():
    parser = argparse.ArgumentParser(description="Spin in place and stop when orange appears in image center.")
    parser.add_argument("--image-topic", action="append", default=[], help="ROS2 image topic. Can be used multiple times.")
    parser.add_argument("--turn-rate", type=float, default=0.22, help="Yaw rate in rad/s.")
    parser.add_argument("--max-duration", type=float, default=30.0, help="Safety timeout in seconds.")
    parser.add_argument("--wait-image-timeout", type=float, default=6.0)
    parser.add_argument("--center-ratio", type=float, default=0.45, help="Center ROI size ratio of image width/height.")
    parser.add_argument("--min-area-ratio", type=float, default=0.025, help="Orange area ratio in center ROI required to stop.")
    parser.add_argument("--confirm-frames", type=int, default=3, help="Consecutive detected frames before stopping.")
    parser.add_argument("--gait-id", type=int, default=26)
    parser.add_argument("--body-height", type=float, default=0.255)
    parser.add_argument("--step-height", type=float, default=0.08)
    args = parser.parse_args()

    topics = args.image_topic or DEFAULT_IMAGE_TOPICS
    print("[vision] subscribing image topics: {}".format(", ".join(topics)))
    camera = CameraListener(topics)
    dog = None

    try:
        if not camera.wait_for_image(args.wait_image_timeout):
            print("[vision] no image received, not moving")
            return 2

        print("[vision] image received, starting low-speed spin")
        dog = CyberDogAPI()
        dog.start()
        dog.recovery_stand(body_height=args.body_height, settle_s=1.0)

        consecutive = 0
        started = time.time()
        last_log = 0.0

        while time.time() - started < args.max_duration:
            image, stamp = camera.latest_image()
            if image is None or time.time() - stamp > 1.0:
                print("[vision] image stream stale, stopping")
                return 3

            detected, area_ratio, area, center, roi = detect_orange_center(
                image, args.center_ratio, args.min_area_ratio
            )
            consecutive = consecutive + 1 if detected else 0

            now = time.time()
            if now - last_log > 0.25:
                print(
                    "[vision] orange={} consecutive={} area_ratio={:.4f} area={:.1f} center={} roi={}".format(
                        detected, consecutive, area_ratio, area, center, roi
                    )
                )
                last_log = now

            if consecutive >= args.confirm_frames:
                print("[vision] orange confirmed in center, stopping")
                return 0

            dog.locomotion_command(
                vx=0.0,
                vy=0.0,
                wz=args.turn_rate,
                gait_id=args.gait_id,
                body_height=args.body_height,
                step_height=(args.step_height, args.step_height),
            )
            time.sleep(0.05)

        print("[vision] max duration reached, stopping")
        return 1
    except KeyboardInterrupt:
        print("[vision] interrupted, stopping")
        return 130
    finally:
        if dog is not None:
            try:
                dog.locomotion_command(vx=0.0, vy=0.0, wz=0.0)
                time.sleep(0.4)
                dog.recovery_stand(body_height=args.body_height, settle_s=0.8)
                dog.shutdown()
            except Exception as exc:
                print("[vision] stop failed: {}".format(exc))
        camera.close()


if __name__ == "__main__":
    raise SystemExit(run())
