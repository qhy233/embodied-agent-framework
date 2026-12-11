#!/usr/bin/env python3
"""腕部相机指定商品的网页实时识别服务。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

VISION_DIR = Path(__file__).resolve().parent
AGENT_ROOT = VISION_DIR.parents[3]
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

from grasp.vision.common.ros_camera import _decode_color_rgb, _decode_depth_m
from grasp.vision.shop.detector import detect_products, resolve_product_id


class ProductStream:
    """订阅相机、执行识别并缓存最新 JPEG。"""

    def __init__(self, product_id: str, arm: str, jpeg_quality: int = 85) -> None:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import Image

        self.product_id = product_id
        self.arm = arm
        self.jpeg_quality = jpeg_quality
        self.lock = threading.Lock()
        self.condition = threading.Condition(self.lock)
        self.rgb = None
        self.depth = None
        self.jpeg = b""
        self.frame_number = 0
        self.detection_count = 0
        self.last_error = None
        self.running = True

        self.node = Node(f"product_{product_id}_{arm}_web_stream")
        namespace = f"/realcam_{arm}_hand/realcam_{arm}_hand"
        color_topic = f"{namespace}/color/image_rect_raw"
        depth_topic = f"{namespace}/aligned_depth_to_color/image_raw"
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.color_subscription = self.node.create_subscription(
            Image, color_topic, self._on_color, qos
        )
        self.depth_subscription = self.node.create_subscription(
            Image, depth_topic, self._on_depth, qos
        )
        self.worker = threading.Thread(target=self._inference_loop, daemon=True)
        self.worker.start()

    def _on_color(self, message) -> None:
        try:
            frame = _decode_color_rgb(message)
            with self.lock:
                self.rgb = frame
                self.frame_number += 1
        except Exception as exc:
            self.last_error = f"彩色图解码失败: {exc}"

    def _on_depth(self, message) -> None:
        try:
            frame = _decode_depth_m(message, 0.001)
            with self.lock:
                self.depth = frame
        except Exception as exc:
            self.last_error = f"深度图解码失败: {exc}"

    def _inference_loop(self) -> None:
        processed_number = -1
        while self.running:
            with self.lock:
                if (
                    self.rgb is None
                    or self.depth is None
                    or self.frame_number == processed_number
                ):
                    rgb = depth = None
                else:
                    rgb = self.rgb.copy()
                    depth = self.depth.copy()
                    processed_number = self.frame_number
            if rgb is None or depth is None:
                time.sleep(0.02)
                continue
            if rgb.shape[:2] != depth.shape:
                self.last_error = f"图像尺寸不一致: RGB={rgb.shape}, depth={depth.shape}"
                time.sleep(0.1)
                continue

            try:
                results = detect_products(
                    rgb, depth, [self.product_id], nearest_only=False
                )[self.product_id]
                frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                for item in results:
                    x1, y1, x2, y2 = item["bbox"]
                    cx, cy = item["center"]
                    confidence = float(item["confidence"])
                    distance = float(item["average_depth"])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.drawMarker(
                        frame, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 18, 2
                    )
                    label = f"ID {self.product_id}  conf {confidence:.2f}  depth {distance:.3f} m"
                    cv2.putText(
                        frame,
                        label,
                        (x1, max(22, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )
                if not results:
                    cv2.putText(
                        frame,
                        f"ID {self.product_id}: not detected",
                        (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2,
                        cv2.LINE_AA,
                    )
                ok, encoded = cv2.imencode(
                    ".jpg", frame, (cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality)
                )
                if not ok:
                    raise RuntimeError("JPEG 编码失败")
                with self.condition:
                    self.jpeg = encoded.tobytes()
                    self.detection_count = len(results)
                    self.last_error = None
                    self.condition.notify_all()
            except Exception as exc:
                self.last_error = f"识别失败: {type(exc).__name__}: {exc}"
                time.sleep(0.2)

    def health(self) -> dict[str, object]:
        with self.lock:
            return {
                "product_id": self.product_id,
                "arm": self.arm,
                "has_frame": bool(self.jpeg),
                "camera_frames": self.frame_number,
                "detections": self.detection_count,
                "last_error": self.last_error,
            }


def make_handler(stream: ProductStream):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/index"):
                body = (
                    f"<!doctype html><meta charset='utf-8'><title>Product {stream.product_id}</title>"
                    "<style>body{margin:0;background:#111;color:#eee;font-family:sans-serif;"
                    "text-align:center}h2{margin:12px}img{max-width:100vw;height:auto}</style>"
                    f"<h2>{stream.arm.title()} wrist camera - Product ID {stream.product_id}</h2>"
                    "<img src='/stream.mjpg'>"
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/snapshot.jpg"):
                with stream.lock:
                    jpeg = stream.jpeg
                if not jpeg:
                    self.send_error(503, "annotated frame is not ready")
                    return
                self.send_response(200)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpeg)))
                self.end_headers()
                self.wfile.write(jpeg)
                return
            if self.path.startswith("/health"):
                body = json.dumps(stream.health(), ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/stream.mjpg"):
                self.send_response(200)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                last_jpeg = None
                try:
                    while True:
                        with stream.condition:
                            stream.condition.wait_for(
                                lambda: stream.jpeg and stream.jpeg is not last_jpeg,
                                timeout=2.0,
                            )
                            jpeg = stream.jpeg
                        if not jpeg:
                            continue
                        last_jpeg = jpeg
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            self.send_error(404)

        def log_message(self, format: str, *args) -> None:
            return

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--product-id", default="82")
    parser.add_argument("--arm", choices=("left", "right"), default="left")
    parser.add_argument("--host", default="0.0.0.0")
    # 8093 已由 agent-shop 状态调试页使用，独立视觉页默认避让到 8094。
    parser.add_argument("--port", type=int, default=8094)
    args = parser.parse_args()

    import rclpy
    from rclpy.executors import SingleThreadedExecutor

    rclpy.init(args=None)
    stream = ProductStream(resolve_product_id(args.product_id), args.arm)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(stream))
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    print(f"网页识别服务已启动: http://{args.host}:{args.port}/", flush=True)

    executor = SingleThreadedExecutor()
    executor.add_node(stream.node)
    try:
        executor.spin()
    finally:
        stream.running = False
        server.shutdown()
        executor.remove_node(stream.node)
        stream.node.destroy_node()
        executor.shutdown()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
