"""通过 ROS2 读取一次腕部彩色图、对齐深度图和运行时内参。"""

from __future__ import annotations

import time
import uuid
from typing import Any

from .exceptions import CameraFrameError
from .models import CameraIntrinsics, HeadCameraConfig, WristCameraConfig


def _decode_color_rgb(message: Any):
    import cv2
    import numpy as np

    encoding = str(message.encoding).lower()
    channels = {"bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4, "mono8": 1}.get(encoding)
    if channels is None:
        raise CameraFrameError(f"unsupported color encoding {message.encoding!r}")
    width, height, step = int(message.width), int(message.height), int(message.step)
    row_bytes = width * channels
    raw = np.frombuffer(message.data, dtype=np.uint8)
    if step < row_bytes or raw.size < height * step:
        raise CameraFrameError("invalid color Image data length or step")
    packed = raw[: height * step].reshape(height, step)[:, :row_bytes]
    if channels == 1:
        return cv2.cvtColor(packed.reshape(height, width), cv2.COLOR_GRAY2RGB)
    frame = packed.reshape(height, width, channels)
    conversions = {
        "bgr8": cv2.COLOR_BGR2RGB,
        "bgra8": cv2.COLOR_BGRA2RGB,
        "rgba8": cv2.COLOR_RGBA2RGB,
    }
    return cv2.cvtColor(frame, conversions[encoding]) if encoding in conversions else frame.copy()


def _decode_depth_m(message: Any, scale_16u: float):
    import numpy as np

    encoding = str(message.encoding).lower()
    if encoding in {"16uc1", "mono16"}:
        dtype = np.dtype(">u2" if message.is_bigendian else "<u2")
        scale = scale_16u
    elif encoding == "32fc1":
        dtype = np.dtype(">f4" if message.is_bigendian else "<f4")
        scale = 1.0
    else:
        raise CameraFrameError(f"unsupported depth encoding {message.encoding!r}")
    width, height, step = int(message.width), int(message.height), int(message.step)
    if step % dtype.itemsize:
        raise CameraFrameError("depth Image step is not aligned to element size")
    row_values = step // dtype.itemsize
    raw = np.frombuffer(message.data, dtype=dtype)
    if row_values < width or raw.size < height * row_values:
        raise CameraFrameError("invalid depth Image data length or step")
    values = raw[: height * row_values].reshape(height, row_values)[:, :width]
    return values.astype(np.float32) * float(scale)


CameraConfig = WristCameraConfig | HeadCameraConfig


class CalibrationCheckedCamera:
    """Reject frames whose resolution differs from the calibration file."""

    def __init__(self, camera: Any, expected_size: tuple[int, int]) -> None:
        self.camera = camera
        self.expected_size = tuple(int(value) for value in expected_size)

    def snapshot(self):
        return self.snapshots(1)[0]

    def snapshots(self, count: int):
        frames = self.camera.snapshots(count)
        for rgb, depth, intrinsics in frames:
            actual = (int(intrinsics.width), int(intrinsics.height))
            if actual != self.expected_size:
                raise CameraFrameError(
                    f"camera resolution {actual[0]}x{actual[1]} does not match "
                    f"calibration {self.expected_size[0]}x{self.expected_size[1]}"
                )
        return frames


class RosRgbdCamera:
    """通用 RGB-D 快照读取器；不创建 Station，也不发送机器人命令。"""

    def __init__(self, config: CameraConfig) -> None:
        self.config = config

    def snapshot(self) -> tuple[Any, Any, CameraIntrinsics]:
        return self.snapshots(1)[0]

    def snapshots(self, count: int) -> list[tuple[Any, Any, CameraIntrinsics]]:
        """一次订阅连续读取指定数量的不同彩色帧及其最新对齐深度。"""
        count = int(count)
        if count <= 0:
            raise ValueError("count must be positive")

        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CameraInfo, Image

        owns_rclpy = not rclpy.ok()
        if owns_rclpy:
            rclpy.init(args=None)
        camera_name = getattr(self.config, "arm", getattr(self.config, "name", "rgbd"))
        node = Node(f"agent_{camera_name}_vision_{uuid.uuid4().hex[:8]}")
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        frames: dict[str, Any] = {"rgb": None, "depth": None, "info": None}
        color_sequence = 0
        errors: list[BaseException] = []

        def on_color(message: Image) -> None:
            nonlocal color_sequence
            try:
                frames["rgb"] = _decode_color_rgb(message)
                color_sequence += 1
            except BaseException as exc:
                errors.append(exc)

        def on_depth(message: Image) -> None:
            try:
                frames["depth"] = _decode_depth_m(message, self.config.depth_scale_16u)
            except BaseException as exc:
                errors.append(exc)

        def on_info(message: CameraInfo) -> None:
            try:
                k = list(message.k)
                frames["info"] = CameraIntrinsics(
                    width=int(message.width),
                    height=int(message.height),
                    fx=float(k[0]),
                    fy=float(k[4]),
                    cx=float(k[2]),
                    cy=float(k[5]),
                    frame_id=str(message.header.frame_id),
                )
            except BaseException as exc:
                errors.append(exc)

        subscriptions = [
            node.create_subscription(Image, self.config.color_topic, on_color, qos),
            node.create_subscription(Image, self.config.depth_topic, on_depth, qos),
            node.create_subscription(CameraInfo, self.config.camera_info_topic, on_info, qos),
        ]
        deadline = time.monotonic() + self.config.timeout_sec
        captured: list[tuple[Any, Any, CameraIntrinsics]] = []
        last_captured_sequence = -1
        try:
            while len(captured) < count:
                if errors:
                    raise CameraFrameError(str(errors[0])) from errors[0]
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    missing = [key for key, value in frames.items() if value is None]
                    raise CameraFrameError(
                        f"waiting for {count} {camera_name} camera frames timed out; "
                        f"captured={len(captured)}, missing={missing}"
                    )
                executor.spin_once(timeout_sec=min(0.2, remaining))
                if any(value is None for value in frames.values()):
                    continue
                if color_sequence == last_captured_sequence:
                    continue
                rgb, depth, intrinsics = frames["rgb"], frames["depth"], frames["info"]
                if (
                    tuple(rgb.shape[:2]) != tuple(depth.shape)
                    or rgb.shape[1] != intrinsics.width
                    or rgb.shape[0] != intrinsics.height
                ):
                    raise CameraFrameError(
                        f"color/depth/CameraInfo size mismatch: rgb={rgb.shape}, "
                        f"depth={depth.shape}, info={intrinsics.width}x{intrinsics.height}"
                    )
                captured.append((rgb.copy(), depth.copy(), intrinsics))
                last_captured_sequence = color_sequence
            return captured
        finally:
            for subscription in subscriptions:
                node.destroy_subscription(subscription)
            executor.remove_node(node)
            node.destroy_node()
            executor.shutdown()
            if owns_rclpy and rclpy.ok():
                rclpy.shutdown()


# Backward-compatible name used by the existing shop pipeline.
RosWristCamera = RosRgbdCamera
