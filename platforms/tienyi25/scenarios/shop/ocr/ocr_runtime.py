#!/usr/bin/env python3
"""OCR 单文件运行模块。

本文件合并了原来的 ``ocr_step.py`` 与 ``ros_image_capture.py``：

1. 从 ROS2 彩色 ``sensor_msgs/Image`` topic 获取一帧并保存 JPEG；
2. 调用 OCR 服务 ``GET /health``；
3. 以 multipart/form-data 调用 ``POST /infer``；
4. 保持原来的图像解码、请求字段、返回字段检查和异常语义。

ROS、OpenCV 等依赖只在真正拍照时导入，因此普通电脑仍能执行 API
参数检查、已有图片识别和项目 dry-run。
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import mimetypes
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request
import uuid


DEFAULT_API_URL = os.getenv("OCR_API_URL", "http://127.0.0.1:8000")
DEFAULT_TIMEOUT_SECONDS = float(os.getenv("OCR_API_TIMEOUT", "180"))
DEFAULT_CAMERA_TOPIC = os.getenv(
    "OCR_CAMERA_TOPIC",
    "/realcam_left_hand/realcam_left_hand/color/image_rect_raw",
)
MAX_IMAGE_BYTES = 25 * 1024 * 1024


class OcrApiError(RuntimeError):
    """OCR 服务连接、协议或业务响应错误。"""


def _decode_json(raw: bytes, url: str) -> dict[str, Any]:
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OcrApiError(f"OCR接口返回的不是合法JSON：{url}") from exc
    if not isinstance(value, dict):
        raise OcrApiError(f"OCR接口响应必须是JSON对象：{url}")
    return value


def _multipart_body(image_path: Path, request_id: str | None) -> tuple[bytes, str]:
    """构造与旧 OCR 客户端完全相同的 multipart 请求体。"""

    image = image_path.read_bytes()
    if len(image) > MAX_IMAGE_BYTES:
        raise OcrApiError(
            f"图片超过文档规定的25MiB上限：{image_path} ({len(image)} bytes)"
        )
    boundary = f"----agent-shop-ocr-{uuid.uuid4().hex}"
    chunks: list[bytes] = []

    def field(name: str, value: str) -> None:
        chunks.extend(
            [
                f"--{boundary}\r\n".encode("ascii"),
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode(
                    "ascii"
                ),
                value.encode("utf-8"),
                b"\r\n",
            ]
        )

    if request_id:
        field("request_id", request_id)
    mime_type = mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
    safe_name = image_path.name.replace('"', "_")
    chunks.extend(
        [
            f"--{boundary}\r\n".encode("ascii"),
            (
                f'Content-Disposition: form-data; name="image"; '
                f'filename="{safe_name}"\r\n'
            ).encode("utf-8"),
            f"Content-Type: {mime_type}\r\n\r\n".encode("ascii"),
            image,
            b"\r\n",
            f"--{boundary}--\r\n".encode("ascii"),
        ]
    )
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


class OcrClient:
    """OCR HTTP 客户端；API 路径和响应检查保持原实现不变。"""

    def __init__(self, api_url: str, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> None:
        self.api_url = api_url.rstrip("/")
        if not self.api_url.startswith(("http://", "https://")):
            raise ValueError("OCR API地址必须以http://或https://开头")
        if timeout <= 0:
            raise ValueError("OCR超时时间必须大于0")
        self.timeout = timeout

    def _request(self, request: urllib.request.Request) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
                status = response.status
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise OcrApiError(f"OCR HTTP {exc.code}：{body}") from exc
        except urllib.error.URLError as exc:
            raise OcrApiError(
                f"无法连接OCR服务 {request.full_url}：{exc.reason}"
            ) from exc
        if status != 200:
            raise OcrApiError(f"OCR接口返回HTTP {status}：{request.full_url}")
        return _decode_json(raw, request.full_url)

    def health(self) -> dict[str, Any]:
        data = self._request(
            urllib.request.Request(f"{self.api_url}/health", method="GET")
        )
        if data.get("status") != "ready":
            raise OcrApiError(f"OCR服务尚未就绪：{data}")
        return data

    def infer(self, image_path: Path, request_id: str | None = None) -> dict[str, Any]:
        if not image_path.is_file():
            raise FileNotFoundError(f"OCR图片不存在：{image_path}")
        body, content_type = _multipart_body(image_path, request_id)
        request = urllib.request.Request(
            f"{self.api_url}/infer",
            data=body,
            headers={"Content-Type": content_type, "Accept": "application/json"},
            method="POST",
        )
        data = self._request(request)
        if data.get("status") != "success" or data.get("error") not in (None, ""):
            raise OcrApiError(f"OCR识别失败：{data.get('error') or data}")
        for key in ("recognized", "matched", "result"):
            if not isinstance(data.get(key), list):
                raise OcrApiError(f"OCR成功响应缺少数组字段：{key}")
        return data


def _decode_bgr(message: Any):
    """按 ROS Image 的 encoding/step 解码，逻辑与原文件一致。"""

    import cv2
    import numpy as np

    encoding = str(message.encoding).lower()
    channels = {
        "bgr8": 3,
        "rgb8": 3,
        "bgra8": 4,
        "rgba8": 4,
        "mono8": 1,
    }.get(encoding)
    if channels is None:
        raise RuntimeError(f"OCR相机不支持图像编码：{message.encoding}")
    width, height, step = int(message.width), int(message.height), int(message.step)
    row_bytes = width * channels
    raw = np.frombuffer(message.data, dtype=np.uint8)
    if step < row_bytes or raw.size < height * step:
        raise RuntimeError("OCR相机图像长度或step无效")
    packed = raw[: height * step].reshape(height, step)[:, :row_bytes]
    if channels == 1:
        return cv2.cvtColor(packed.reshape(height, width), cv2.COLOR_GRAY2BGR)
    frame = packed.reshape(height, width, channels)
    conversions = {
        "rgb8": cv2.COLOR_RGB2BGR,
        "bgra8": cv2.COLOR_BGRA2BGR,
        "rgba8": cv2.COLOR_RGBA2BGR,
    }
    return (
        cv2.cvtColor(frame, conversions[encoding])
        if encoding in conversions
        else frame.copy()
    )


def capture_jpeg(topic: str, destination: Path, timeout: float = 10.0) -> Path:
    """订阅一次 ROS2 彩色帧并保存 JPEG。"""

    if not topic.strip():
        raise ValueError("OCR相机topic不能为空")
    if timeout <= 0:
        raise ValueError("OCR拍照超时必须大于0")

    import cv2
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    owns_rclpy = not rclpy.ok()
    if owns_rclpy:
        rclpy.init(args=None)
    node = Node(f"shop_ocr_capture_{uuid.uuid4().hex[:8]}")
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    result: dict[str, Any] = {"frame": None, "error": None}

    def on_image(message: Image) -> None:
        if result["frame"] is not None or result["error"] is not None:
            return
        try:
            result["frame"] = _decode_bgr(message)
        except BaseException as exc:  # 保留回调中的原始异常，主线程统一抛出。
            result["error"] = exc

    subscription = node.create_subscription(
        Image,
        topic,
        on_image,
        qos_profile_sensor_data,
    )
    deadline = time.monotonic() + timeout
    try:
        while result["frame"] is None and result["error"] is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"等待OCR相机图像超时：{topic}")
            executor.spin_once(timeout_sec=min(0.2, remaining))
        if result["error"] is not None:
            raise RuntimeError(f"读取OCR相机失败：{result['error']}") from result[
                "error"
            ]
        destination = destination.expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), result["frame"]):
            raise OSError(f"保存OCR图片失败：{destination}")
        return destination.resolve()
    finally:
        node.destroy_subscription(subscription)
        executor.remove_node(node)
        node.destroy_node()
        executor.shutdown()
        if owns_rclpy and rclpy.ok():
            rclpy.shutdown()


def capture_and_infer(
    *,
    api_url: str = DEFAULT_API_URL,
    api_timeout: float = DEFAULT_TIMEOUT_SECONDS,
    camera_topic: str = DEFAULT_CAMERA_TOPIC,
    capture_timeout: float = 10.0,
    output: Path | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    """拍照并识别；未指定 output 时使用临时 JPEG。"""

    client = OcrClient(api_url, api_timeout)
    if output is not None:
        image_path = capture_jpeg(camera_topic, output, capture_timeout)
        print(f"OCR拍照：{image_path}")
        return client.infer(image_path, request_id)

    with tempfile.TemporaryDirectory(prefix="shop_ocr_") as temp_dir:
        image_path = capture_jpeg(
            camera_topic,
            Path(temp_dir) / "receipt.jpg",
            capture_timeout,
        )
        print(f"OCR拍照：{image_path}")
        return client.infer(image_path, request_id)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default=DEFAULT_API_URL)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--health", action="store_true", help="只调用 GET /health")
    parser.add_argument("--image", type=Path, help="识别已有图片，不订阅ROS相机")
    parser.add_argument("--camera-topic", default=DEFAULT_CAMERA_TOPIC)
    parser.add_argument("--capture-timeout", type=float, default=10.0)
    parser.add_argument("--output", type=Path, help="保留相机拍摄的JPEG")
    parser.add_argument("--capture-only", action="store_true", help="只拍照，不调用OCR")
    parser.add_argument("--request-id")
    parser.add_argument(
        "--ocr-test",
        "--ocr_test",
        dest="ocr_test",
        action="store_true",
        help="识别后调用ocr_test输出真实result分析，不改变OCR返回结果",
    )
    args = parser.parse_args()

    try:
        if args.timeout <= 0 or args.capture_timeout <= 0:
            raise ValueError("timeout和capture-timeout必须大于0")
        client = OcrClient(args.api_url, args.timeout)
        health = client.health()
        print("OCR健康状态：")
        print(json.dumps(health, ensure_ascii=False, indent=2))
        if args.health:
            return 0

        if args.image:
            image_path = args.image.expanduser().resolve()
        else:
            output = args.output or (
                Path(__file__).resolve().parent
                / "examples"
                / f"receipt_{datetime.now():%Y%m%d_%H%M%S}.jpg"
            )
            image_path = capture_jpeg(
                args.camera_topic,
                output,
                args.capture_timeout,
            )
            print(f"相机图片：{image_path}")
        if args.capture_only:
            return 0

        request_id = args.request_id or datetime.now().strftime(
            "camera_ocr_%Y%m%d_%H%M%S"
        )
        result = client.infer(image_path, request_id)
        print("OCR识别结果：")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.ocr_test:
            try:
                from .ocr_test import analyze_ocr
            except ImportError:
                from ocr_test import analyze_ocr
            analyze_ocr(result)
        return 0
    except (OSError, ValueError, OcrApiError, RuntimeError, TimeoutError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
