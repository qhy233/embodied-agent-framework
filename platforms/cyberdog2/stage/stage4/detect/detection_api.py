#!/usr/bin/env python3
"""Unified blocking API over the existing Stage 4 detector modules."""

import math
import os
import statistics
import time

import rclpy
from cv_bridge import CvBridge
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import Image, LaserScan

from . import blue_double_obstacle_detector as blue_detector
from . import orange_ball_detector
from . import red_height_bar_detector as bar_detector
from .yolo_target_detector import TensorRTTargetDetector
from .gc02m1_rgb_camera import Gc02m1RgbPublisher
from .side_lidar_height_bar_detector import (
    angle_delta_degrees,
    format_side,
    side_result,
    valid_range,
)
from voice import CompetitionVoice


class Stage4DetectionAPI(object):
    """Run existing detectors on one shared RGB and LaserScan subscription."""

    def __init__(self, node, namespace, confirm_frames=5,
                 obstacle_confirm_frames=1, target_confirm_frames=1,
                 voice=True, enabled_target=None):
        self.node = node
        self.namespace = namespace.rstrip("/")
        self.confirm_frames = int(confirm_frames)
        self.obstacle_confirm_frames = int(obstacle_confirm_frames)
        self.target_confirm_frames = int(target_confirm_frames)
        if enabled_target not in (
                None, "football", "cola_bottle", "orange_ball"):
            raise ValueError("invalid enabled target: %s" % enabled_target)
        self.enabled_target = enabled_target
        self.bridge = CvBridge()
        self.frame = None
        self.frame_number = 0
        self.scan = None
        self.scan_number = 0
        self.voice = CompetitionVoice(node, self.namespace) if voice else None

        image_qos = QoSProfile(
            depth=1, reliability=QoSReliabilityPolicy.BEST_EFFORT)
        scan_qos = QoSProfile(depth=10)
        scan_qos.reliability = QoSReliabilityPolicy.RELIABLE
        scan_qos.durability = QoSDurabilityPolicy.VOLATILE
        self.camera = Gc02m1RgbPublisher(node, self.namespace)
        self.image_subscription = node.create_subscription(
            Image, self.camera.topic, self._on_image, image_qos)
        self.scan_subscription = node.create_subscription(
            LaserScan, self.namespace + "/scan", self._on_scan, scan_qos)
        # 可乐和足球共用一个 TensorRT engine。单道橙球模式
        # 不需要 YOLO，因此不加载它；完整状态机 enabled_target=None
        # 保持原有的常驻引擎逻辑。
        self.yolo = None
        if enabled_target in (None, "football", "cola_bottle"):
            engine_path = os.path.join(
                os.path.dirname(__file__), "best_fp16.engine")
            self.yolo = TensorRTTargetDetector(engine_path=engine_path)
        self.orange_args = None
        if enabled_target in (None, "orange_ball"):
            self.orange_args = orange_ball_detector.parse_args([])

    def _on_image(self, message):
        try:
            self.frame = self.bridge.imgmsg_to_cv2(
                message, desired_encoding="bgr8")
            self.frame_number += 1
        except Exception as error:
            self.node.get_logger().error(
                "Stage 4 image conversion failed: %s" % error)

    def _on_scan(self, message):
        self.scan = message
        self.scan_number += 1

    def start_camera(self, fps=15, timeout=5.0):
        """只启动一次 GC02M1，所有第四关视觉模块共用同一帧。"""
        self.camera.start()

    def wait_sensors(self, timeout=8.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.camera.check()
            rclpy.spin_once(self.node, timeout_sec=0.1)
            if self.frame is not None and self.scan is not None:
                print("[detect-api] RGB and lidar are ready", flush=True)
                return
        raise RuntimeError("RGB/lidar sensor timeout")

    def _loop_once(self, heartbeat):
        if heartbeat is not None:
            heartbeat()
        rclpy.spin_once(self.node, timeout_sec=0.03)
        self.camera.check()

    def wait_lane_hazard(self, timeout, heartbeat=None):
        """Return the first independently confirmed lane hazard."""
        # 第一段行走时同时运行限高杆和蓝色双障碍检测。
        counts = {"height_bar": 0, "obstacle": 0}
        last_frame = self.frame_number
        last_report = 0.0
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._loop_once(heartbeat)
            if self.frame_number == last_frame or self.frame is None:
                continue
            last_frame = self.frame_number
            frame = self.frame.copy()
            has_bar, bar_details, _ = bar_detector.detect_red_height_bar(frame)
            has_obstacle, obstacle_details, _ = \
                blue_detector.detect_blue_double_obstacle(frame)
            counts["height_bar"] = counts["height_bar"] + 1 if has_bar else 0
            counts["obstacle"] = counts["obstacle"] + 1 if has_obstacle else 0

            now = time.monotonic()
            if now - last_report >= 0.5:
                print(
                    "[detect-api] lane bar=%d/%d red=%.3f obstacle=%d/%d pairs=%s" % (
                        counts["height_bar"], self.confirm_frames,
                        bar_details["red_ratio"], counts["obstacle"],
                        self.obstacle_confirm_frames,
                        "yes" if obstacle_details["pair"] else "no"),
                    flush=True,
                )
                last_report = now

            # An obstacle takes priority if both rules happen to trigger.
            if counts["obstacle"] >= self.obstacle_confirm_frames:
                if self.voice:
                    self.voice.announce_blocked_obstacle()
                return "obstacle"
            if counts["height_bar"] >= self.confirm_frames:
                if self.voice:
                    self.voice.announce_height_bar()
                return "height_bar"
        raise RuntimeError("lane hazard detection timed out")

    def wait_selected_hazard(self, hazard, timeout, heartbeat=None):
        """前进时只运行用户指定的一种障碍检测模块。"""
        if hazard not in ("height_bar", "obstacle"):
            raise ValueError("invalid selected hazard: %s" % hazard)
        needed = (self.confirm_frames if hazard == "height_bar" else
                  self.obstacle_confirm_frames)
        consecutive = 0
        last_frame = self.frame_number
        last_report = 0.0
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._loop_once(heartbeat)
            if self.frame_number == last_frame or self.frame is None:
                continue
            last_frame = self.frame_number
            frame = self.frame.copy()
            if hazard == "height_bar":
                detected, details, _ = bar_detector.detect_red_height_bar(
                    frame)
                diagnostic = "red=%.3f" % details["red_ratio"]
            else:
                detected, details, _ = \
                    blue_detector.detect_blue_double_obstacle(frame)
                diagnostic = "pairs=%s" % (
                    "yes" if details["pair"] else "no")
            consecutive = consecutive + 1 if detected else 0
            now = time.monotonic()
            if now - last_report >= 0.5:
                print("[detect-api] selected hazard=%s confirm=%d/%d %s" % (
                    hazard, consecutive, needed, diagnostic), flush=True)
                last_report = now
            if consecutive >= needed:
                if self.voice:
                    if hazard == "height_bar":
                        self.voice.announce_height_bar()
                    else:
                        self.voice.announce_blocked_obstacle()
                return hazard
        raise RuntimeError("selected %s detection timed out" % hazard)

    def wait_visual_height_bar(self, timeout, heartbeat=None):
        """Wait for only the red height-bar module to confirm five frames."""
        # 掉头后的第二段只需要红色限高杆检测。
        consecutive = 0
        last_frame = self.frame_number
        last_report = 0.0
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._loop_once(heartbeat)
            if self.frame_number == last_frame or self.frame is None:
                continue
            last_frame = self.frame_number
            detected, details, _ = bar_detector.detect_red_height_bar(
                self.frame.copy())
            consecutive = consecutive + 1 if detected else 0
            now = time.monotonic()
            if now - last_report >= 0.5:
                print("[detect-api] height bar=%d/%d red=%.3f" % (
                    consecutive, self.confirm_frames, details["red_ratio"]),
                    flush=True)
                last_report = now
            if consecutive >= self.confirm_frames:
                if self.voice:
                    self.voice.announce_height_bar(once=False)
                return
        raise RuntimeError("visual height-bar detection timed out")

    def wait_height_bar_near(
            self, timeout, heartbeat=None, pixel_shift=45.0,
            confirm_frames=3):
        """Approach until the red bar has moved substantially in the image.

        The first confirmed red-band centre is the per-run reference.  Using
        image displacement instead of a fixed number of seconds makes the
        crouch point follow the actual starting distance.
        """
        if pixel_shift <= 0.0 or confirm_frames <= 0:
            raise ValueError("invalid near-height-bar confirmation settings")
        reference_y = None
        consecutive = 0
        last_frame = self.frame_number
        last_report = 0.0
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._loop_once(heartbeat)
            if self.frame_number == last_frame or self.frame is None:
                continue
            last_frame = self.frame_number
            detected, details, _ = bar_detector.detect_red_height_bar(
                self.frame.copy())
            center_y = 0.5 * (details["y0"] + details["y1"])
            if detected and reference_y is None:
                reference_y = center_y
            shift = 0.0 if reference_y is None else abs(center_y - reference_y)
            consecutive = consecutive + 1 if (
                detected and shift >= pixel_shift) else 0
            now = time.monotonic()
            if now - last_report >= 0.4:
                print(
                    "[detect-api] height-bar near y=%.1f ref=%s "
                    "shift=%.1f/%.1f confirm=%d/%d red=%.3f" % (
                        center_y,
                        "none" if reference_y is None else "%.1f" % reference_y,
                        shift, pixel_shift, consecutive, confirm_frames,
                        details["red_ratio"]),
                    flush=True,
                )
                last_report = now
            if consecutive >= confirm_frames:
                print(
                    "[detect-api] height bar is near; image shift %.1fpx" %
                    shift, flush=True)
                return details
        raise RuntimeError("near-height-bar visual approach timed out")

    def wait_blue_obstacle_bypass_distance(
            self, timeout, min_bottom_gap_ratio=0.30,
            confirm_frames=1, heartbeat=None):
        """Wait until RGB perspective matches the calibrated bypass distance.

        The downward-facing camera makes obstacle top edges move downward as
        distance decreases. Position is determined by the bottom inner-gap
        ratio. The
        top-edge position is logged for diagnostics but does not gate motion.
        Once confirmed, blue position processing stops.
        """
        if not 0.0 < min_bottom_gap_ratio < 1.0:
            raise ValueError("blue gap ratio must be in (0, 1)")
        if confirm_frames <= 0:
            raise ValueError("blue confirmation count must be positive")
        consecutive = 0
        last_frame = self.frame_number
        last_report = 0.0
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._loop_once(heartbeat)
            if self.frame_number == last_frame or self.frame is None:
                continue
            last_frame = self.frame_number
            detected, details, _ = blue_detector.detect_bottom_blue_block_tops(
                self.frame.copy())
            reached = bool(
                detected and details["bottom_gap_ratio"] is not None and
                details["bottom_gap_ratio"] >= min_bottom_gap_ratio)
            consecutive = consecutive + 1 if reached else 0

            now = time.monotonic()
            if now - last_report >= 0.35:
                left = details["left"]
                right = details["right"]
                print(
                    "[detect-api] blue-distance left_top=%s right_top=%s "
                    "top=%s (diagnostic) gap=%s/%.3f reached=%d/%d" % (
                        "none" if left is None else left["top_y"],
                        "none" if right is None else right["top_y"],
                        "none" if details["top_ratio"] is None else
                        "%.3f" % details["top_ratio"],
                        "none" if details["bottom_gap_ratio"] is None else
                        "%.3f" % details["bottom_gap_ratio"],
                        min_bottom_gap_ratio, consecutive, confirm_frames),
                    flush=True,
                )
                last_report = now
            if consecutive >= confirm_frames:
                print(
                    "[detect-api] calibrated bypass distance reached; "
                    "blue position detection stopped",
                    flush=True,
                )
                return details
        raise RuntimeError("blue-obstacle distance detection timed out")

    def wait_height_bar_passage(
            self, timeout, heartbeat=None, distance=0.50,
            half_width=5.0, min_close_points=3,
            entry_confirm_scans=2, clear_confirm_scans=5,
            require_both_for_entry=False, min_low_duration=3.0):
        """Wait for a side return at entry, then both sides to become clear."""
        # 先确认至少一侧近距离回波，再确认“左右都远”，
        # 避免还没进入限高杆就把初始的空旷状态误判为已通过。
        entered = False
        close_count = 0
        clear_count = 0
        last_scan = self.scan_number
        last_report = 0.0
        started_at = time.monotonic()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._loop_once(heartbeat)
            if self.scan_number == last_scan or self.scan is None:
                continue
            last_scan = self.scan_number
            left = side_result(
                self.scan, 90.0, half_width, distance, min_close_points)
            right = side_result(
                self.scan, -90.0, half_width, distance, min_close_points)
            both_close = left["detected"] and right["detected"]
            either_close = left["detected"] or right["detected"]
            entry_close = both_close if require_both_for_entry else either_close
            both_clear = not left["detected"] and not right["detected"]
            now = time.monotonic()

            if not entered:
                close_count = close_count + 1 if entry_close else 0
                if close_count >= entry_confirm_scans:
                    entered = True
                    clear_count = 0
                    print("[detect-api] entered height-bar passage", flush=True)
            else:
                low_duration_ok = now - started_at >= min_low_duration
                clear_count = clear_count + 1 if (
                    both_clear and low_duration_ok) else 0
                if clear_count >= clear_confirm_scans:
                    print(
                        "[detect-api] cleared height-bar passage after "
                        "%.2fs low-profile travel" % (now - started_at),
                        flush=True,
                    )
                    return

            if now - last_report >= 0.5:
                print(
                    "[detect-api] side entered=%s close=%d/%d clear=%d/%d "
                    "low=%.1f/%.1fs %s %s" % (
                        entered, close_count, entry_confirm_scans, clear_count,
                        clear_confirm_scans, now - started_at,
                        min_low_duration, format_side("left", left),
                        format_side("right", right)),
                    flush=True,
                )
                last_report = now
        state = "exit" if entered else "entry"
        raise RuntimeError("height-bar %s detection timed out" % state)

    def destroy(self):
        """在 ROS 节点销毁前释放相机、TensorRT 和语音客户端。"""
        self.camera.stop()
        if self.yolo is not None:
            self.yolo.close()
        if self.voice is not None:
            self.voice.destroy()

    def start_target_detection(self):
        """Create state for incremental football/cola/orange detection."""
        return {
            "counts": {
                "football": 0, "cola_bottle": 0, "orange_ball": 0},
            "last_frame": self.frame_number,
            "last_report": 0.0,
        }

    def start_selected_target_detection(self, target):
        """只为指定的一种物品创建连续帧确认状态。"""
        if target not in ("football", "cola_bottle", "orange_ball"):
            raise ValueError("invalid selected target: %s" % target)
        if self.enabled_target not in (None, target):
            raise RuntimeError(
                "detector was initialized for %s, not %s" % (
                    self.enabled_target, target))
        if target in ("football", "cola_bottle") and self.yolo is None:
            raise RuntimeError("TensorRT target detector is not loaded")
        return {
            "target": target,
            "count": 0,
            "last_frame": self.frame_number,
            "last_report": 0.0,
        }

    def poll_selected_target(self, state, heartbeat=None):
        """每次最多处理一帧，且只检查选中的物品类型。"""
        self._loop_once(heartbeat)
        if (self.frame_number == state["last_frame"] or
                self.frame is None):
            return None
        state["last_frame"] = self.frame_number
        frame = self.frame.copy()
        target = state["target"]
        confidence = None
        inference_seconds = None
        if target == "orange_ball":
            detected, _, _ = orange_ball_detector.detect_frame(
                frame, self.orange_args)
        else:
            result = self.yolo.detect(frame)
            detected = result[target]["detected"]
            confidence = result[target]["confidence"]
            inference_seconds = result["inference_seconds"]
        state["count"] = state["count"] + 1 if detected else 0
        now = time.monotonic()
        if (state["count"] >= self.target_confirm_frames or
                now - state["last_report"] >= 0.5):
            if target == "orange_ball":
                detail = ""
            else:
                detail = " confidence=%.3f trt=%.3fs" % (
                    confidence, inference_seconds)
            print("[detect-api] selected target=%s confirm=%d/%d%s" % (
                target, state["count"], self.target_confirm_frames, detail),
                flush=True)
            state["last_report"] = now
        if state["count"] < self.target_confirm_frames:
            return None
        print("[detect-api] selected target confirmed: %s" % target,
              flush=True)
        if self.voice:
            self.voice.announce(target)
        return target

    def detect_selected_target(self, target, timeout, heartbeat=None):
        """阻塞等待指定物品，不接受其他类别。"""
        state = self.start_selected_target_detection(target)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            result = self.poll_selected_target(
                state, heartbeat=heartbeat)
            if result is not None:
                return result
        raise RuntimeError("selected %s detection timed out" % target)

    def poll_targets(self, state, heartbeat=None):
        """Process at most one new RGB frame and return a confirmed target."""
        self._loop_once(heartbeat)
        if (self.frame_number == state["last_frame"] or
                self.frame is None):
            return None
        state["last_frame"] = self.frame_number
        frame = self.frame.copy()
        yolo_result = self.yolo.detect(frame)
        orange, _, _ = orange_ball_detector.detect_frame(
            frame, self.orange_args)
        flags = {
            "football": yolo_result["football"]["detected"],
            "cola_bottle": yolo_result["cola_bottle"]["detected"],
            "orange_ball": orange,
        }
        counts = state["counts"]
        for key, detected in flags.items():
            counts[key] = counts[key] + 1 if detected else 0

        confirmed = [
            key for key, count in counts.items()
            if count >= self.target_confirm_frames
        ]
        now = time.monotonic()
        if confirmed or now - state["last_report"] >= 0.5:
            print("[detect-api] targets football=%d/%d(%.3f) "
                  "cola=%d/%d(%.3f) orange=%d/%d trt=%.3fs" % (
                      counts["football"], self.target_confirm_frames,
                      yolo_result["football"]["confidence"],
                      counts["cola_bottle"], self.target_confirm_frames,
                      yolo_result["cola_bottle"]["confidence"],
                      counts["orange_ball"], self.target_confirm_frames,
                      yolo_result["inference_seconds"]),
                  flush=True)
            state["last_report"] = now
        if not confirmed:
            return None
        key = max(confirmed, key=lambda item: counts[item])
        print("[detect-api] target confirmed: %s" % key, flush=True)
        if self.voice:
            # 异步提交；语音网络不可用不得阻塞赛道主流程。
            self.voice.announce(key)
        return key

    def detect_targets(self, timeout, heartbeat=None):
        """Run football, cola and orange-ball modules on every shared frame."""
        state = self.start_target_detection()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            target = self.poll_targets(state, heartbeat=heartbeat)
            if target is not None:
                return target
        raise RuntimeError("football/cola/orange detection timed out")

    def wait_ground_target_contact_ready(
            self, target, timeout, heartbeat=None,
            min_height_ratio=0.30, center_tolerance=0.20,
            confirm_frames=3):
        """Visually centre a cola/football until it is close enough to push."""
        if target not in ("football", "cola_bottle"):
            raise ValueError("visual ground contact only supports cola/football")
        if heartbeat is None:
            raise ValueError("target contact heartbeat is required")
        last_frame = self.frame_number
        last_report = 0.0
        close_count = 0
        lost_count = 0
        best_height_ratio = 0.0
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._loop_once(None)
            if self.frame_number == last_frame or self.frame is None:
                continue
            last_frame = self.frame_number
            frame = self.frame.copy()
            result = self.yolo.detect(frame)
            item = result[target]
            observation = None
            if item["detected"] and item["box"] is not None:
                x0, y0, x1, y1 = item["box"]
                frame_height, frame_width = frame.shape[:2]
                center_error = (
                    (0.5 * (x0 + x1) - 0.5 * frame_width) /
                    max(1.0, 0.5 * self.yolo.roi_width)
                )
                height_ratio = float(max(0, y1 - y0)) / float(frame_height)
                best_height_ratio = max(best_height_ratio, height_ratio)
                observation = {
                    "center_error": center_error,
                    "height_ratio": height_ratio,
                    "confidence": item["confidence"],
                }
                lost_count = 0
                close_count = close_count + 1 if (
                    height_ratio >= min_height_ratio and
                    abs(center_error) <= center_tolerance) else 0
            else:
                lost_count += 1
                close_count = 0

            heartbeat(observation)
            now = time.monotonic()
            if now - last_report >= 0.35:
                if observation is None:
                    print(
                        "[detect-api] target contact %s lost=%d "
                        "best_height=%.3f" % (
                            target, lost_count, best_height_ratio), flush=True)
                else:
                    print(
                        "[detect-api] target contact %s conf=%.3f "
                        "center=%+.3f height=%.3f/%.3f close=%d/%d" % (
                            target, observation["confidence"],
                            observation["center_error"],
                            observation["height_ratio"], min_height_ratio,
                            close_count, confirm_frames), flush=True)
                last_report = now
            if close_count >= confirm_frames:
                print("[detect-api] ground target centred and near", flush=True)
                return observation
            if lost_count >= 6 and best_height_ratio < 0.18:
                raise RuntimeError(
                    "ground target lost before it became near")
        raise RuntimeError("ground target visual contact approach timed out")

    def push_ground_target_until_contact(
            self, target, timeout, heartbeat=None, near_height_ratio=0.38,
            max_distance=0.60, lost_frames=4):
        """Keep visual steering active through the actual contact push.

        Distance is only a safety bound, never evidence of contact.  Contact
        requires the already-near object to disappear for several frames, or
        (for cola) its box to change robustly from upright to horizontal.
        Every visible frame continues correcting horizontal target error.
        """
        if target not in ("football", "cola_bottle"):
            raise ValueError("contact push only supports cola/football")
        if heartbeat is None:
            raise ValueError("contact push heartbeat is required")
        last_frame = self.frame_number
        deadline = time.monotonic() + timeout
        lost = 0
        best_height = float(near_height_ratio)
        initial_aspect = None
        toppled_count = 0
        last_report = 0.0
        while time.monotonic() < deadline:
            self._loop_once(None)
            if self.frame_number == last_frame or self.frame is None:
                continue
            last_frame = self.frame_number
            frame = self.frame.copy()
            result = self.yolo.detect(frame)
            item = result[target]
            observation = None
            if item["detected"] and item["box"] is not None:
                x0, y0, x1, y1 = item["box"]
                frame_height, frame_width = frame.shape[:2]
                observation = {
                    "center_error": (
                        (0.5 * (x0 + x1) - 0.5 * frame_width) /
                        max(1.0, 0.5 * self.yolo.roi_width)),
                    "height_ratio": float(max(0, y1 - y0)) /
                    float(frame_height),
                    "aspect_ratio": float(max(0, x1 - x0)) /
                    float(max(1, y1 - y0)),
                    "confidence": item["confidence"],
                }
                best_height = max(best_height, observation["height_ratio"])
                if initial_aspect is None:
                    initial_aspect = observation["aspect_ratio"]
                if (target == "cola_bottle" and
                        observation["aspect_ratio"] >= 0.85 and
                        observation["aspect_ratio"] >=
                        1.8 * max(0.05, initial_aspect)):
                    toppled_count += 1
                else:
                    toppled_count = 0
                lost = 0
            else:
                lost += 1
                toppled_count = 0

            travelled = float(heartbeat(observation))
            now = time.monotonic()
            if now - last_report >= 0.30:
                print(
                    "[detect-api] contact-push %s distance=%.3f/%.3fm "
                    "center=%s height=%s aspect=%s toppled=%d/3 lost=%d/%d" % (
                        target, travelled, max_distance,
                        "none" if observation is None else
                        "%+.3f" % observation["center_error"],
                        "none" if observation is None else
                        "%.3f" % observation["height_ratio"],
                        "none" if observation is None else
                        "%.3f" % observation["aspect_ratio"],
                        toppled_count,
                        lost, lost_frames), flush=True)
                last_report = now
            if lost >= lost_frames and best_height >= near_height_ratio:
                # The head RGB camera cannot see an object once it is directly
                # below its lower image boundary.  This is a hand-off signal
                # to a short odometry-bounded final push, not contact evidence.
                return "near target entered camera blind zone after %.3fm" % travelled
            if toppled_count >= 3:
                return "cola changed from upright to horizontal after %.3fm" % travelled
            if travelled >= max_distance:
                raise RuntimeError(
                    "%.3fm safety bound reached but target is still visible; "
                    "contact is unconfirmed" % travelled)
        raise RuntimeError("ground target contact push timed out")

    def front_average_distance(
            self, half_width_deg=15.0, scan_count=5, timeout=5.0):
        """Average valid lidar points in the front +/- angle window."""
        # 先对每帧正前方窗口求平均，再对多帧求平均，减少单帧波动。
        averages = []
        last_scan = self.scan_number
        deadline = time.monotonic() + timeout
        while len(averages) < scan_count and time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.1)
            if self.scan is None or self.scan_number == last_scan:
                continue
            last_scan = self.scan_number
            values = []
            for index, distance in enumerate(self.scan.ranges):
                angle = self.scan.angle_min + index * self.scan.angle_increment
                if abs(angle_delta_degrees(angle, 0.0)) > half_width_deg:
                    continue
                if valid_range(self.scan, distance):
                    values.append(float(distance))
            if values:
                averages.append(statistics.mean(values))
        if len(averages) < scan_count:
            raise RuntimeError(
                "front lidar only produced %d/%d valid scans" % (
                    len(averages), scan_count))
        result = statistics.mean(averages)
        print("[detect-api] front +/-%.1fdeg mean=%.3fm scans=%d range=%.3f..%.3f" % (
            half_width_deg, result, len(averages), min(averages), max(averages)),
            flush=True)
        return result
