#!/usr/bin/env python3
"""ROS camera subscription worker shared by the browser controller."""

from __future__ import annotations

import queue
import threading
import time
from typing import Any

from xrocs.utils.camera_utils import CameraUtils


CAMERA_ORDER = ("head", "left", "right")


class RosCameraWorker(threading.Thread):
    """Read one Station-owned ROS camera handle without opening USB hardware."""

    def __init__(
        self,
        *,
        station: Any,
        camera_key: str,
        station_name: str,
        label: str,
        fps: float,
        frame_queue: queue.Queue[tuple[str, Any, float]],
        log_queue: Any,
    ) -> None:
        super().__init__(daemon=True, name=f"ros-camera-{camera_key}")
        self.station = station
        self.camera_key = camera_key
        self.station_name = station_name
        self.label = label
        self.fps = max(float(fps), 0.5)
        self.frame_queue = frame_queue
        self.log_queue = log_queue
        self.stop_event = threading.Event()
        self.last_error_log = 0.0

    def stop(self) -> None:
        self.stop_event.set()

    def run(self) -> None:
        try:
            cameras = self.station.get_camera_handle()
            if self.station_name not in cameras:
                available = ", ".join(sorted(cameras)) or "无"
                self.log_queue.put(
                    f"{self.label}相机句柄不存在: {self.station_name}; "
                    f"当前句柄: {available}"
                )
                return

            camera = cameras[self.station_name]
            period = 1.0 / self.fps
            self.log_queue.put(
                f"{self.label} ROS订阅线程已启动: {self.station_name}"
            )
            while not self.stop_event.is_set():
                started = time.monotonic()
                try:
                    encoded_color, _encoded_depth = camera.read(
                        timeout=2.0,
                        check_interval=0.05,
                    )
                    if encoded_color is None:
                        self._log_error(f"{self.label}没有收到RGB帧。")
                        continue

                    rgb = CameraUtils.decode_color_image(
                        encoded_color_image=encoded_color,
                        output_format="rgb",
                    )
                    self._put_latest((self.label, rgb, time.time()))
                except Exception as exc:
                    self._log_error(f"{self.label}读取失败: {exc}")

                elapsed = time.monotonic() - started
                if elapsed < period:
                    time.sleep(period - elapsed)
        finally:
            self.log_queue.put(f"{self.label} ROS订阅线程已停止。")

    def _log_error(self, message: str) -> None:
        now = time.monotonic()
        if now - self.last_error_log >= 3.0:
            self.log_queue.put(message)
            self.last_error_log = now

    def _put_latest(self, item: tuple[str, Any, float]) -> None:
        while True:
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break
        try:
            self.frame_queue.put_nowait(item)
        except queue.Full:
            pass
