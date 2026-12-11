#!/usr/bin/env python3
"""TensorRT YOLO detector for cola and football in the center 320x480 ROI."""

import argparse
import ctypes
import os
import sys
import time

import cv2
import numpy as np
import rclpy
import tensorrt as trt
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
DEFAULT_ENGINE = os.path.join(os.path.dirname(__file__), "best_fp16.engine")
CUDA_SUCCESS = 0
CUDA_MEMCPY_HOST_TO_DEVICE = 1
CUDA_MEMCPY_DEVICE_TO_HOST = 2
CLASS_NAMES = {0: "cola_bottle", 1: "football"}


def _cuda_check(code, operation):
    if code != CUDA_SUCCESS:
        raise RuntimeError("%s failed with CUDA error %d" % (operation, code))


class TensorRTTargetDetector(object):
    """Keep one TensorRT engine and its CUDA buffers alive across frames."""

    def __init__(self, engine_path=DEFAULT_ENGINE, confidence=0.50,
                 roi_width=320, roi_height=480, warmup=True):
        if not os.path.isfile(engine_path):
            raise RuntimeError("TensorRT engine not found: %s" % engine_path)
        if not 0.0 < confidence < 1.0:
            raise ValueError("confidence must be in (0, 1)")
        if roi_width != 320 or roi_height != 480:
            raise ValueError("Stage 4 YOLO ROI must be exactly 320x480")

        self.engine_path = engine_path
        self.confidence = float(confidence)
        self.roi_width = int(roi_width)
        self.roi_height = int(roi_height)
        self.cuda = ctypes.CDLL("libcudart.so")
        self.cuda.cudaMalloc.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.cuda.cudaMemcpy.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.cuda.cudaFree.argtypes = [ctypes.c_void_p]

        logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(logger)
        with open(engine_path, "rb") as engine_file:
            self.engine = self.runtime.deserialize_cuda_engine(
                engine_file.read())
        if self.engine is None:
            raise RuntimeError("could not deserialize TensorRT engine")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("could not create TensorRT execution context")

        self.input_index = self.engine.get_binding_index("images")
        self.output_index = self.engine.get_binding_index("output0")
        self.input_shape = tuple(
            self.context.get_binding_shape(self.input_index))
        self.output_shape = tuple(
            self.context.get_binding_shape(self.output_index))
        if self.input_shape != (1, 3, 640, 640):
            raise RuntimeError("unexpected input shape: %s" % (
                self.input_shape,))
        if self.output_shape != (1, 6, 8400):
            raise RuntimeError("unexpected output shape: %s" % (
                self.output_shape,))

        self.input_host = np.empty(self.input_shape, dtype=np.float32)
        self.output_host = np.empty(self.output_shape, dtype=np.float32)
        self.input_device = ctypes.c_void_p()
        self.output_device = ctypes.c_void_p()
        _cuda_check(self.cuda.cudaMalloc(
            ctypes.byref(self.input_device), self.input_host.nbytes),
            "cudaMalloc(input)")
        try:
            _cuda_check(self.cuda.cudaMalloc(
                ctypes.byref(self.output_device), self.output_host.nbytes),
                "cudaMalloc(output)")
        except Exception:
            self.cuda.cudaFree(self.input_device)
            self.input_device = ctypes.c_void_p()
            raise
        self.bindings = [0] * self.engine.num_bindings
        self.bindings[self.input_index] = self.input_device.value
        self.bindings[self.output_index] = self.output_device.value
        self.closed = False

        if warmup:
            self._execute(np.zeros(self.input_shape, dtype=np.float32))
            print("[yolo-trt] engine ready input=%s output=%s" % (
                self.input_shape, self.output_shape), flush=True)

    def _execute(self, input_tensor):
        np.copyto(self.input_host, input_tensor)
        _cuda_check(self.cuda.cudaMemcpy(
            self.input_device,
            ctypes.c_void_p(self.input_host.ctypes.data),
            self.input_host.nbytes,
            CUDA_MEMCPY_HOST_TO_DEVICE), "input copy")
        started = time.monotonic()
        if not self.context.execute_v2(self.bindings):
            raise RuntimeError("TensorRT execute_v2 returned false")
        elapsed = time.monotonic() - started
        _cuda_check(self.cuda.cudaMemcpy(
            ctypes.c_void_p(self.output_host.ctypes.data),
            self.output_device,
            self.output_host.nbytes,
            CUDA_MEMCPY_DEVICE_TO_HOST), "output copy")
        return self.output_host.copy(), elapsed

    def _preprocess(self, frame):
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be a BGR image")
        height, width = frame.shape[:2]
        if height < self.roi_height or width < self.roi_width:
            raise ValueError("frame is smaller than the required 320x480 ROI")

        # 只取 640x480 头部 RGB 画面正中间的 320x480。
        crop_x = (width - self.roi_width) // 2
        crop_y = (height - self.roi_height) // 2
        roi = frame[
            crop_y:crop_y + self.roi_height,
            crop_x:crop_x + self.roi_width]

        scale = min(640.0 / self.roi_width, 640.0 / self.roi_height)
        resized_width = int(round(self.roi_width * scale))
        resized_height = int(round(self.roi_height * scale))
        resized = cv2.resize(
            roi, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
        pad_x = (640 - resized_width) // 2
        pad_y = (640 - resized_height) // 2
        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        canvas[pad_y:pad_y + resized_height,
               pad_x:pad_x + resized_width] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        tensor = np.ascontiguousarray(
            rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        transform = {
            "roi": (crop_x, crop_y,
                    crop_x + self.roi_width, crop_y + self.roi_height),
            "scale": scale,
            "pad_x": pad_x,
            "pad_y": pad_y,
        }
        return tensor, transform

    @staticmethod
    def _box_for_index(output, index, transform, frame_shape):
        center_x, center_y, width, height = [
            float(output[channel, index]) for channel in range(4)]
        scale = transform["scale"]
        crop_x, crop_y, crop_x1, crop_y1 = transform["roi"]
        x0 = (center_x - width / 2.0 - transform["pad_x"]) / scale + crop_x
        y0 = (center_y - height / 2.0 - transform["pad_y"]) / scale + crop_y
        x1 = (center_x + width / 2.0 - transform["pad_x"]) / scale + crop_x
        y1 = (center_y + height / 2.0 - transform["pad_y"]) / scale + crop_y
        frame_height, frame_width = frame_shape[:2]
        return (
            max(crop_x, min(frame_width - 1, int(round(x0)))),
            max(crop_y, min(frame_height - 1, int(round(y0)))),
            min(crop_x1 - 1, max(0, int(round(x1)))),
            min(crop_y1 - 1, max(0, int(round(y1)))),
        )

    def detect(self, frame):
        tensor, transform = self._preprocess(frame)
        raw_output, elapsed = self._execute(tensor)
        output = raw_output[0]
        result = {
            "roi": transform["roi"],
            "inference_seconds": elapsed,
            "cola_bottle": {"detected": False, "confidence": 0.0,
                            "box": None, "class_id": 0},
            "football": {"detected": False, "confidence": 0.0,
                         "box": None, "class_id": 1},
        }
        for class_id, name in CLASS_NAMES.items():
            scores = output[4 + class_id]
            best_index = int(np.argmax(scores))
            confidence = float(scores[best_index])
            item = result[name]
            item["confidence"] = confidence
            # 始终保留最佳候选框，便于现场观察低置信度误差。
            item["box"] = self._box_for_index(
                output, best_index, transform, frame.shape)
            if confidence >= self.confidence:
                item["detected"] = True
        return result

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.input_device.value:
            self.cuda.cudaFree(self.input_device)
        if self.output_device.value:
            self.cuda.cudaFree(self.output_device)
        self.input_device = ctypes.c_void_p()
        self.output_device = ctypes.c_void_p()


class TargetNode(Node):
    def __init__(self, args, target):
        super().__init__("yolo_%s_detector" % target)
        self.args = args
        self.target = target
        self.namespace = args.namespace.rstrip("/")
        self.topic = self.namespace + "/image_rgb"
        self.bridge = CvBridge()
        self.frame = None
        self.frame_number = 0
        self.voice = None if args.no_voice else CompetitionVoice(
            self, self.namespace)
        qos = QoSProfile(
            depth=1, reliability=QoSReliabilityPolicy.BEST_EFFORT)
        self.subscription = self.create_subscription(
            Image, self.topic, self._on_image, qos)
        self.camera_backend = Gc02m1RgbPublisher(self, self.namespace)

    def _on_image(self, message):
        self.frame = self.bridge.imgmsg_to_cv2(
            message, desired_encoding="bgr8")
        self.frame_number += 1

    def start_camera(self):
        self.camera_backend.start()


def _draw(frame, result, target, confirmed):
    x0, y0, x1, y1 = result["roi"]
    cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 255), 2)
    item = result[target]
    if item["box"] is not None:
        bx0, by0, bx1, by1 = item["box"]
        color = (0, 255, 0) if item["detected"] else (0, 165, 255)
        cv2.rectangle(frame, (bx0, by0), (bx1, by1), color, 2)
        label = "%s %.3f" % (target.upper(), item["confidence"])
        label_y = by0 - 8 if by0 >= 28 else by0 + 22
        cv2.putText(
            frame, label, (bx0, label_y), cv2.FONT_HERSHEY_SIMPLEX,
            0.55, color, 2, cv2.LINE_AA)
    cv2.putText(
        frame, "%s %s %.3f" % (
            target.upper(), "YES" if confirmed else "NO",
            item["confidence"]),
        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
        (0, 255, 0) if confirmed else (0, 255, 255), 2, cv2.LINE_AA)


def parse_args(argv, target):
    parser = argparse.ArgumentParser(
        description="TensorRT YOLO %s detector" % target)
    parser.add_argument("--namespace", default=DEFAULT_NS)
    parser.add_argument("--engine", default=DEFAULT_ENGINE)
    parser.add_argument("--confidence", type=float, default=0.50)
    parser.add_argument("--confirm-frames", type=int, default=1)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--frame-timeout", type=float, default=8.0)
    parser.add_argument("--service-timeout", type=float, default=5.0)
    parser.add_argument("--voice-timeout", type=float, default=12.0)
    parser.add_argument("--no-start-camera", action="store_true")
    parser.add_argument("--no-voice", action="store_true")
    parser.add_argument("--exit-on-detect", action="store_true")
    parser.add_argument("--save-debug")
    display_group = parser.add_mutually_exclusive_group()
    display_group.add_argument("--show", dest="show", action="store_true")
    display_group.add_argument(
        "--no-show", dest="show", action="store_false")
    parser.set_defaults(show=bool(os.environ.get("DISPLAY")))
    return parser.parse_args(argv)


def run_target(target, argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv, target)
    if target not in ("cola_bottle", "football"):
        raise ValueError("unsupported target: %s" % target)
    if args.confirm_frames <= 0:
        raise SystemExit("--confirm-frames must be positive")
    if args.show and not os.environ.get("DISPLAY"):
        raise SystemExit("--show requires DISPLAY; use NoMachine or ssh -Y")

    rclpy.init()
    node = TargetNode(args, target)
    detector = None
    consecutive = 0
    confirmed = False
    voice_attempted = False
    last_frame = -1
    last_report = 0.0
    try:
        detector = TensorRTTargetDetector(
            engine_path=args.engine, confidence=args.confidence)
        if not args.no_start_camera:
            node.start_camera()
        print("[yolo-%s] center ROI=320x480 confidence=%.2f" % (
            target, args.confidence), flush=True)
        print("[yolo-%s] display=%s; green=detected, orange=best below "
              "threshold" % (target, args.show), flush=True)
        deadline = time.monotonic() + args.frame_timeout
        while rclpy.ok() and node.frame is None:
            rclpy.spin_once(node, timeout_sec=0.1)
            node.camera_backend.check()
            if time.monotonic() >= deadline:
                raise RuntimeError("no RGB frame received")

        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            node.camera_backend.check()
            if node.frame_number == last_frame or node.frame is None:
                continue
            last_frame = node.frame_number
            frame = node.frame.copy()
            result = detector.detect(frame)
            item = result[target]
            consecutive = consecutive + 1 if item["detected"] else 0
            confirmed = consecutive >= args.confirm_frames
            now = time.monotonic()
            if confirmed or now - last_report >= 0.5:
                print("[yolo-%s] frame=%s confidence=%.3f consecutive=%d/%d "
                      "inference=%.3fs box=%s" % (
                          target, item["detected"], item["confidence"],
                          consecutive, args.confirm_frames,
                          result["inference_seconds"], item["box"]),
                      flush=True)
                last_report = now
            if confirmed and not voice_attempted and node.voice:
                voice_attempted = True
                node.voice.announce(target)
            if args.show or args.save_debug:
                annotated = frame.copy()
                _draw(annotated, result, target, confirmed)
                if args.save_debug:
                    cv2.imwrite(args.save_debug, annotated)
                if args.show:
                    cv2.imshow("YOLO %s" % target, annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
            if confirmed and args.exit_on_detect:
                print("[yolo-%s] DETECTED" % target, flush=True)
                if node.voice and node.voice.pending:
                    node.voice.wait(args.voice_timeout)
                return 0
    except KeyboardInterrupt:
        print("\n[yolo-%s] interrupted" % target, flush=True)
    finally:
        if detector is not None:
            detector.close()
        if node.voice is not None:
            node.voice.destroy()
        cv2.destroyAllWindows()
        node.camera_backend.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if confirmed else 1
