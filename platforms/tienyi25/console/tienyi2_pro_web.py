#!/usr/bin/env python3
"""Browser control server for the TienYi 2.0 Pro robot.

The process owns one Station instance, reads the three ROS camera handles, and
serves a small local web application. Browsers never open USB cameras or ROS
devices directly.
"""

from __future__ import annotations

import argparse
import fcntl
import io
import json
import math
import os
import queue
import re
import secrets
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

from xrocs.entity.station.TienYi2Pro.tienyi2_pro_ros2_station import (
    TienYi2ProRos2Station,
)

from tienyi2_pro_config import load_profile, station_kwargs
from tienyi2_pro_ros_camera import CAMERA_ORDER, RosCameraWorker
from tienyi2_pro_micro_adjust import TienYiMicroAdjuster
from tienyi2_pro_station import (
    BODY_HEIGHT_MIN_NORMALIZED,
    BODY_HEIGHT_MODEL_MAX_M,
    BODY_HEIGHT_MODEL_MIN_M,
    build_pose_action,
    load_pose_json,
    parse_joint_speeds,
    temporary_joint_speeds,
)


APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "tienyi2_pro_web_static"
STATE_MAX_AGE_SECONDS = 1.0


@dataclass(frozen=True)
class JointSpec:
    label: str
    motor_id: int
    lower_deg: float
    upper_deg: float


HEAD_SPECS = (
    JointSpec("Yaw", 1, -90.0, 90.0),
    JointSpec("Pitch", 2, -25.0, 25.0),
    JointSpec("Roll", 3, -26.0, 26.0),
)

LEFT_ARM_SPECS = (
    JointSpec("Shoulder pitch", 11, -170.0, 170.0),
    JointSpec("Shoulder roll", 12, -15.0, 150.0),
    JointSpec("Shoulder yaw", 13, -170.0, 170.0),
    JointSpec("Elbow pitch", 14, -150.0, 15.0),
    JointSpec("Elbow yaw", 15, -170.0, 170.0),
    JointSpec("Wrist pitch", 16, -45.0, 60.0),
    JointSpec("Wrist roll", 17, -95.0, 95.0),
)

RIGHT_ARM_SPECS = (
    JointSpec("Shoulder pitch", 21, -170.0, 170.0),
    JointSpec("Shoulder roll", 22, -150.0, 15.0),
    JointSpec("Shoulder yaw", 23, -170.0, 170.0),
    JointSpec("Elbow pitch", 24, -150.0, 15.0),
    JointSpec("Elbow yaw", 25, -170.0, 170.0),
    JointSpec("Wrist pitch", 26, -45.0, 60.0),
    JointSpec("Wrist roll", 27, -95.0, 95.0),
)

WAIST_SPECS = (
    JointSpec("Waist yaw", 31, -180.0, 180.0),
    JointSpec("Waist pitch", 32, 0.0, 125.0),
)

# These controller limits intentionally follow motor IDs 51/52, not URDF signs.
LEG_SPECS = (
    JointSpec("Leg joint 1", 51, -115.0, 0.0),
    JointSpec("Leg joint 2", 52, 0.0, 125.0),
)

GROUP_SPECS: dict[str, tuple[JointSpec, ...]] = {
    "head": HEAD_SPECS,
    "left_arm": LEFT_ARM_SPECS,
    "right_arm": RIGHT_ARM_SPECS,
    "waist": WAIST_SPECS,
    "leg": LEG_SPECS,
}


class ApiError(RuntimeError):
    """A request error that can be returned to the browser safely."""

    def __init__(self, message: str, status: HTTPStatus = HTTPStatus.BAD_REQUEST) -> None:
        super().__init__(message)
        self.status = status


class ServiceLogSink:
    """Adapter used by the existing ROS camera worker."""

    def __init__(self, service: "RobotWebService") -> None:
        self.service = service

    def put(self, message: str) -> None:
        self.service.log(str(message))


@dataclass(frozen=True)
class CameraFrame:
    label: str
    jpeg: bytes
    timestamp: float
    width: int
    height: int


class RobotStateWorker(threading.Thread):
    """Poll robot state without allowing one missing gripper to hide all joints."""

    def __init__(self, service: "RobotWebService", station: TienYi2ProRos2Station) -> None:
        super().__init__(daemon=True, name="tienyi-web-state")
        self.service = service
        self.station = station
        self.stop_event = threading.Event()
        self.last_error_log = 0.0

    def stop(self) -> None:
        self.stop_event.set()

    def run(self) -> None:
        while not self.stop_event.is_set():
            started = time.monotonic()
            try:
                state, warnings = self.service.read_station_state(self.station)
                if state:
                    self.service.publish_state(state)
                if warnings:
                    self._log_error("状态部分读取失败: " + "; ".join(warnings))
            except Exception as exc:
                self._log_error(f"机器人状态读取失败: {exc}")

            elapsed = time.monotonic() - started
            self.stop_event.wait(max(0.5 - elapsed, 0.05))

    def _log_error(self, message: str) -> None:
        now = time.monotonic()
        if now - self.last_error_log >= 5.0:
            self.service.log(message)
            self.last_error_log = now


class CameraHub:
    """Cache one JPEG per ROS camera topic for all browser clients."""

    def __init__(self, service: "RobotWebService") -> None:
        self.service = service
        self.workers: dict[str, RosCameraWorker] = {}
        self.pumps: dict[str, threading.Thread] = {}
        self.queues: dict[str, queue.Queue[tuple[str, Any, float]]] = {}
        self.stop_event = threading.Event()
        self.frame_lock = threading.Lock()
        self.frames: dict[str, CameraFrame] = {}

    def start(self, station: TienYi2ProRos2Station, config: Mapping[str, Any]) -> int:
        if any(worker.is_alive() for worker in self.workers.values()):
            return len(self.workers)

        self.stop()
        self.stop_event = threading.Event()
        views = config.get("gui", {}).get("camera_views", {})
        log_sink = ServiceLogSink(self.service)
        workers: dict[str, RosCameraWorker] = {}
        queues: dict[str, queue.Queue[tuple[str, Any, float]]] = {}

        for key in CAMERA_ORDER:
            view = views.get(key, {})
            station_name = str(view.get("station_name", "")).strip()
            if not station_name:
                self.service.log(f"{key} 缺少 station_name 配置。")
                continue
            frame_queue: queue.Queue[tuple[str, Any, float]] = queue.Queue(maxsize=2)
            queues[key] = frame_queue
            workers[key] = RosCameraWorker(
                station=station,
                camera_key=key,
                station_name=station_name,
                label=str(view.get("label", key)),
                fps=float(view.get("fps", 10.0)),
                frame_queue=frame_queue,
                log_queue=log_sink,
            )

        self.queues = queues
        self.workers = workers
        for key, worker in workers.items():
            worker.start()
            pump = threading.Thread(
                target=self._pump,
                args=(key, queues[key]),
                daemon=True,
                name=f"tienyi-web-camera-cache-{key}",
            )
            self.pumps[key] = pump
            pump.start()
        self.service.log(f"已启动 {len(workers)} 路 ROS 相机订阅。")
        return len(workers)

    def stop(self) -> None:
        self.stop_event.set()
        workers = self.workers
        pumps = self.pumps
        self.workers = {}
        self.pumps = {}
        self.queues = {}
        with self.frame_lock:
            self.frames = {}
        for worker in workers.values():
            worker.stop()
        for worker in workers.values():
            if worker.is_alive():
                worker.join(timeout=3.0)
        for pump in pumps.values():
            if pump.is_alive():
                pump.join(timeout=1.0)

    def _pump(self, key: str, frame_queue: queue.Queue[tuple[str, Any, float]]) -> None:
        while not self.stop_event.is_set():
            try:
                label, rgb, timestamp = frame_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                image = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
                if image.mode != "RGB":
                    image = image.convert("RGB")
                image.thumbnail((1280, 720))
                buffer = io.BytesIO()
                image.save(buffer, format="JPEG", quality=82, optimize=False)
                frame = CameraFrame(
                    label=label,
                    jpeg=buffer.getvalue(),
                    timestamp=timestamp,
                    width=image.width,
                    height=image.height,
                )
                with self.frame_lock:
                    self.frames[key] = frame
            except Exception as exc:
                self.service.log(f"{key} 相机 JPEG 编码失败: {exc}")

    def get_frame(self, key: str) -> CameraFrame | None:
        with self.frame_lock:
            return self.frames.get(key)

    def status(self) -> dict[str, Any]:
        now = time.time()
        with self.frame_lock:
            frames = dict(self.frames)
        result: dict[str, Any] = {}
        for key in CAMERA_ORDER:
            frame = frames.get(key)
            result[key] = {
                "subscribed": key in self.workers,
                "available": frame is not None,
                "label": frame.label if frame else key,
                "age_seconds": round(now - frame.timestamp, 2) if frame else None,
                "width": frame.width if frame else None,
                "height": frame.height if frame else None,
            }
        return result


class CachedStateMicroAdjuster(TienYiMicroAdjuster):
    """Use the web server's state snapshot for Cartesian micro-adjustment."""

    def __init__(self, *args: Any, state_provider: Callable[[], dict[str, Any]], **kwargs: Any) -> None:
        self.state_provider = state_provider
        super().__init__(*args, **kwargs)

    def get_state(self) -> dict[str, Any]:
        return self.state_provider()


class RobotWebService:
    """Serializes control actions and shares state/camera data with HTTP handlers."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.station_io_lock = threading.Lock()
        self.motion_lock = threading.Lock()
        self.hold_requested = threading.Event()
        self.config_data = load_profile("gui")
        self.station: TienYi2ProRos2Station | None = None
        self.station_instance: TienYi2ProRos2Station | None = None
        self.state_worker: RobotStateWorker | None = None
        self.camera_hub = CameraHub(self)
        self.micro_adjusters: dict[str, CachedStateMicroAdjuster] = {}
        self.latest_state: dict[str, Any] = {}
        self.latest_state_time = 0.0
        self.dry_run = True
        self.active_task: dict[str, Any] | None = None
        self.last_task: dict[str, Any] | None = None
        self.json_motion: dict[str, Any] | None = None
        self.json_motion_cancel: threading.Event | None = None
        self.next_task_id = 1
        self.logs: deque[dict[str, str]] = deque(maxlen=250)
        self.log("Web 控制服务已启动，默认 Dry run。")

    def log(self, message: str) -> None:
        with self.lock:
            self.logs.append(
                {
                    "time": time.strftime("%H:%M:%S"),
                    "message": str(message),
                }
            )

    def connect(self) -> dict[str, Any]:
        with self.lock:
            if self.station is not None:
                return {"connected": True, "message": "Station 已连接。"}
            self.config_data = load_profile("gui")
            if self.station_instance is None:
                self.log("正在初始化 Station...")
                self.station_instance = TienYi2ProRos2Station(
                    **station_kwargs(self.config_data)
                )
                wait_s = float(
                    self.config_data.get("basic", {}).get("connect_wait_seconds", 1.0)
                )
                if wait_s > 0:
                    time.sleep(wait_s)
            self.station = self.station_instance
            self.micro_adjusters.clear()
            station = self.station

        self.start_state_worker(station)
        self.camera_hub.start(station, self.config_data)
        self.log("Station 已连接。")
        return {"connected": True, "message": "Station 已连接，状态与相机订阅已启动。"}

    def disconnect(self) -> dict[str, Any]:
        self.camera_hub.stop()
        self.stop_state_worker()
        with self.lock:
            self.station = None
            self.micro_adjusters.clear()
            if self.json_motion_cancel is not None:
                self.json_motion_cancel.set()
            self.json_motion = None
            self.json_motion_cancel = None
        self.log("界面已断开；ROS 资源保留，可再次连接。")
        return {"connected": False, "message": "已断开。"}

    def shutdown(self) -> None:
        try:
            self.disconnect()
        finally:
            with self.lock:
                station = self.station_instance
                self.station_instance = None
            if station is not None:
                try:
                    station.shutdown()
                except Exception as exc:
                    self.log(f"Station 关闭失败: {exc}")

    def start_state_worker(self, station: TienYi2ProRos2Station) -> None:
        self.stop_state_worker()
        worker = RobotStateWorker(self, station)
        with self.lock:
            self.state_worker = worker
        worker.start()

    def stop_state_worker(self) -> None:
        with self.lock:
            worker = self.state_worker
            self.state_worker = None
        if worker is not None:
            worker.stop()
            if worker.is_alive():
                worker.join(timeout=2.0)

    def restart_state_worker(self) -> None:
        station = self.require_station()
        self.start_state_worker(station)
        self.log("状态刷新线程已重启。")

    def require_station(self) -> TienYi2ProRos2Station:
        with self.lock:
            station = self.station
        if station is None:
            raise ApiError("请先连接 Station。", HTTPStatus.CONFLICT)
        return station

    def require_state(self) -> dict[str, Any]:
        with self.lock:
            state = self.latest_state
            age = time.time() - self.latest_state_time
        if not state:
            raise ApiError("尚未收到机器人状态，请等待状态刷新。", HTTPStatus.CONFLICT)
        if age > STATE_MAX_AGE_SECONDS:
            raise ApiError(
                f"机器人状态已超过 {STATE_MAX_AGE_SECONDS:.1f} 秒未更新，拒绝生成动作。",
                HTTPStatus.CONFLICT,
            )
        return state

    def read_station_state(
        self, station: TienYi2ProRos2Station
    ) -> tuple[dict[str, Any], list[str]]:
        observations: dict[str, Any] = {}
        warnings: list[str] = []
        enable_pin = bool(
            self.config_data.get("robot", {})
            .get("controller", {})
            .get("enable_pin_kine", False)
        )
        with self.station_io_lock:
            robot_handles = station.get_robot_handle()
            robot = robot_handles.get("robot") if isinstance(robot_handles, Mapping) else None
            if robot is not None:
                readers = (
                    ("头部", station.get_head_state),
                    ("双臂", station.get_arm_state),
                    ("腰部", station.get_waist_joints_state),
                    ("腿部", station.get_leg_state),
                )
                for name, reader in readers:
                    try:
                        if name in ("头部", "双臂"):
                            reader(robot, observations, enable_pin)
                        else:
                            reader(robot, observations)
                    except Exception as exc:
                        warnings.append(f"{name}: {exc}")

            hand_handles = station.get_gripper_handle()
            if isinstance(hand_handles, Mapping):
                for side, hand in hand_handles.items():
                    try:
                        current = hand.get_current_joint()
                        if current is None:
                            warnings.append(f"{side}夹爪: 无状态")
                            continue
                        observations.setdefault("hand_joints", {})[side] = (
                            current.get_radian_ndarray()
                        )
                    except Exception as exc:
                        warnings.append(f"{side}夹爪: {exc}")
        return observations, warnings

    def publish_state(self, state: dict[str, Any]) -> None:
        with self.lock:
            self.latest_state = state
            self.latest_state_time = time.time()

    def set_dry_run(self, value: Any) -> dict[str, Any]:
        if not isinstance(value, bool):
            raise ApiError("dry_run 必须为 true 或 false。")
        with self.lock:
            self.dry_run = value
        self.log("Dry run 已开启。" if value else "真实运动控制已开启。")
        return {"dry_run": value}

    def clear_json_motion(self) -> None:
        with self.lock:
            if self.json_motion_cancel is not None:
                self.json_motion_cancel.set()
            self.json_motion = None
            self.json_motion_cancel = None

    def submit_motion(
        self,
        title: str,
        operation: Callable[..., Any],
        *,
        json_source: str | None = None,
        replaces_json: bool = False,
    ) -> dict[str, Any]:
        self.require_station()
        if self.hold_requested.is_set():
            raise ApiError("正在停止 JSON 动作，请稍后再发送动作。", HTTPStatus.CONFLICT)
        if not self.motion_lock.acquire(blocking=False):
            raise ApiError("已有运动任务正在执行。", HTTPStatus.CONFLICT)

        with self.lock:
            task_id = self.next_task_id
            self.next_task_id += 1
            task = {
                "id": task_id,
                "title": title,
                "state": "running",
                "started_at": time.time(),
            }
            if replaces_json:
                if self.json_motion_cancel is not None:
                    self.json_motion_cancel.set()
                self.json_motion = None
                self.json_motion_cancel = None
            json_cancel_event = threading.Event() if json_source is not None else None
            if json_source is not None:
                task["kind"] = "json"
                task["file"] = json_source
                self.json_motion = {
                    "task_id": task_id,
                    "file": json_source,
                    "submitted_at": task["started_at"],
                    "send_attempted": False,
                }
                self.json_motion_cancel = json_cancel_event
            self.active_task = task

        def clear_failed_json_motion(*, preserve_if_attempted: bool = False) -> None:
            if json_source is None:
                return
            current = self.json_motion
            if current is not None and current.get("task_id") == task_id:
                if preserve_if_attempted and current.get("send_attempted"):
                    return
                self.json_motion = None
                self.json_motion_cancel = None

        def runner() -> None:
            try:
                result = (
                    operation(json_cancel_event)
                    if json_cancel_event is not None
                    else operation()
                )
            except Exception as exc:
                detail = traceback.format_exc()
                with self.lock:
                    task["state"] = "error"
                    task["error"] = str(exc)
                    task["finished_at"] = time.time()
                    clear_failed_json_motion(preserve_if_attempted=True)
                    self.last_task = dict(task)
                    self.active_task = None
                self.log(f"{title}失败: {exc}\n{detail}")
            else:
                with self.lock:
                    task["state"] = "completed"
                    task["result"] = json_ready(result)
                    task["finished_at"] = time.time()
                    if json_source is not None and not (
                        isinstance(result, Mapping) and bool(result.get("sent"))
                    ):
                        clear_failed_json_motion()
                    self.last_task = dict(task)
                    self.active_task = None
                self.log(f"{title}完成。\n{format_result(result)}")
            finally:
                self.motion_lock.release()

        threading.Thread(
            target=runner,
            daemon=True,
            name=f"tienyi-web-motion-{task_id}",
        ).start()
        self.log(f"{title}已提交。")
        return dict(task)

    def execute_pose(
        self,
        pose: Mapping[str, Any],
        dry_run: bool,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        if cancel_event is not None and cancel_event.is_set():
            return {"pose": dict(pose), "sent": False, "cancelled": True}
        station = self.require_station()
        state = self.require_state()
        action = build_pose_action(state, pose)
        speeds = parse_joint_speeds(pose)
        if not dry_run:
            with self.station_io_lock:
                if self.hold_requested.is_set() or (
                    cancel_event is not None and cancel_event.is_set()
                ):
                    return {
                        "pose": dict(pose),
                        "action": action,
                        "speed": speeds,
                        "sent": False,
                        "cancelled": True,
                    }
                with temporary_joint_speeds(station, speeds):
                    if cancel_event is not None:
                        with self.lock:
                            if (
                                self.json_motion_cancel is cancel_event
                                and self.json_motion is not None
                            ):
                                self.json_motion["send_attempted"] = True
                    station.execute_action(action)
        return {
            "pose": dict(pose),
            "action": action,
            "speed": speeds,
            "sent": not dry_run,
        }

    def hold_current_position(self) -> dict[str, Any]:
        """Stop the latest JSON pose by commanding freshly read joint positions."""
        station = self.require_station()
        self.hold_requested.set()
        try:
            with self.lock:
                dry_run = self.dry_run
                json_motion = dict(self.json_motion) if self.json_motion else None
                json_cancel_event = self.json_motion_cancel
                if json_cancel_event is not None:
                    json_cancel_event.set()
            if json_motion is None:
                raise ApiError(
                    "当前没有可停止的 JSON 位姿动作。",
                    HTTPStatus.CONFLICT,
                )
            observations: dict[str, Any] = {}
            errors: list[str] = []
            enable_pin = bool(
                self.config_data.get("robot", {})
                .get("controller", {})
                .get("enable_pin_kine", False)
            )

            with self.station_io_lock:
                robot_handles = station.get_robot_handle()
                robot = (
                    robot_handles.get("robot")
                    if isinstance(robot_handles, Mapping)
                    else None
                )
                if robot is None:
                    raise ApiError(
                        "Station 未返回 TianYi2Pro 机器人句柄。",
                        HTTPStatus.CONFLICT,
                    )

                readers = (
                    ("头部", station.get_head_state, True),
                    ("双臂", station.get_arm_state, True),
                    ("腰部", station.get_waist_joints_state, False),
                    ("腿部", station.get_leg_state, False),
                )
                for label, reader, needs_pin in readers:
                    try:
                        if needs_pin:
                            reader(robot, observations, enable_pin)
                        else:
                            reader(robot, observations)
                    except Exception as exc:
                        errors.append(f"{label}: {exc}")

                raw_groups: dict[str, Any] = {
                    "head": observations.get("head_joints"),
                    "left_arm": observations.get("arm_joints", {}).get("left")
                    if isinstance(observations.get("arm_joints"), Mapping)
                    else None,
                    "right_arm": observations.get("arm_joints", {}).get("right")
                    if isinstance(observations.get("arm_joints"), Mapping)
                    else None,
                    "waist": observations.get("waist_joints"),
                    "leg": observations.get("leg_joints"),
                }
                pose: dict[str, list[float]] = {}
                missing: list[str] = []
                for group, raw in raw_groups.items():
                    values = as_vector(raw, len(GROUP_SPECS[group]))
                    if values is None:
                        missing.append(group)
                    else:
                        pose[group] = values

                if errors or missing:
                    details = errors + (
                        ["缺少状态: " + ", ".join(missing)] if missing else []
                    )
                    raise ApiError(
                        "无法安全保持全部关节；" + "; ".join(details),
                        HTTPStatus.CONFLICT,
                    )

                action = build_pose_action(observations, pose)
                if not dry_run:
                    for _ in range(3):
                        station.execute_action(action)

            if not dry_run:
                with self.lock:
                    current = self.json_motion
                    if (
                        current is not None
                        and current.get("task_id") == json_motion.get("task_id")
                    ):
                        self.json_motion = None
                        self.json_motion_cancel = None
                self.log(
                    f"已停止 JSON 位姿 {json_motion['file']} 并保持当前位置，"
                    "关节保持使能。"
                )
            return {
                "sent": not dry_run,
                "dry_run": dry_run,
                "json_motion": json_motion,
                "pose": pose,
                "action": action,
            }
        finally:
            self.hold_requested.clear()

    def execute_gripper(
        self, side: str, position: float, dry_run: bool
    ) -> dict[str, Any]:
        """Send only the selected TianYi2Pro gripper."""
        station = self.require_station()
        if dry_run:
            return {"side": side, "position": position, "sent": False}

        with self.station_io_lock:
            hand_handles = station.get_gripper_handle()
            if not isinstance(hand_handles, Mapping):
                raise ApiError("Station 未返回夹爪句柄。", HTTPStatus.CONFLICT)
            hand = hand_handles.get(side)
            if hand is None:
                raise ApiError(
                    f"{side} 夹爪未启用或初始化失败。",
                    HTTPStatus.CONFLICT,
                )
            hand.sync_target_joint(position)
        return {"side": side, "position": position, "sent": True}

    def current_pose(self) -> dict[str, Any]:
        state = self.require_state()
        sources: dict[str, Any] = {
            "head": state.get("head_joints"),
            "left_arm": state.get("arm_joints", {}).get("left")
            if isinstance(state.get("arm_joints"), Mapping)
            else None,
            "right_arm": state.get("arm_joints", {}).get("right")
            if isinstance(state.get("arm_joints"), Mapping)
            else None,
            "waist": state.get("waist_joints"),
            "leg": state.get("leg_joints"),
        }
        pose: dict[str, Any] = {}
        for name, raw in sources.items():
            values = as_vector(raw, len(GROUP_SPECS[name]))
            if values is not None:
                pose[name] = [round(value, 6) for value in values]

        hands = state.get("hand_joints", {})
        if isinstance(hands, Mapping):
            for side in ("left", "right"):
                values = as_vector(hands.get(side), 1)
                if values is not None:
                    pose[f"{side}_hand"] = [round(min(max(values[0], 0.0), 1.0), 6)]

        speed = {
            group: [0.05] * len(pose[group])
            for group in GROUP_SPECS
            if group in pose
        }
        if speed:
            pose["speed"] = speed

        if not pose:
            raise ApiError("No current robot pose is available.", HTTPStatus.CONFLICT)
        return pose

    def save_current_pose(self, filename: Any) -> dict[str, Any]:
        pose = self.current_pose()
        name = normalize_pose_filename(filename)
        poses_dir = APP_DIR / "poses"
        poses_dir.mkdir(parents=True, exist_ok=True)
        path = (poses_dir / name).resolve()
        try:
            path.relative_to(poses_dir.resolve())
        except ValueError as exc:
            raise ApiError("Pose file must stay inside poses/.", HTTPStatus.FORBIDDEN) from exc
        path.write_text(
            json.dumps(json_ready(pose), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        relative = path.relative_to(APP_DIR).as_posix()
        self.log(f"Saved current pose: {relative}")
        return {"file": relative, "pose": pose}
    def get_micro_adjuster(
        self, side: str, dry_run: bool
    ) -> CachedStateMicroAdjuster:
        if side not in ("left", "right"):
            raise ApiError("机械臂必须为 left 或 right。")
        with self.lock:
            controller = self.micro_adjusters.get(side)
        if controller is not None:
            controller.dry_run = dry_run
            return controller

        motion = self.config_data.get("motion", {})
        controller = CachedStateMicroAdjuster(
            self.require_station(),
            urdf_path=str(
                motion.get(
                    "urdf_path",
                    APP_DIR / "tianyi25_urdf.urdf",
                )
            ),
            arm=side,
            dry_run=dry_run,
            damping=float(motion.get("damping", 0.01)),
            gain=float(motion.get("gain", 0.7)),
            max_dq=float(motion.get("max_dq", 0.02)),
            max_translation_mm=float(motion.get("max_translation_mm", 20.0)),
            orientation_weight=float(motion.get("orientation_weight", 0.2)),
            max_iterations=int(motion.get("max_iterations", 30)),
            position_tolerance_mm=float(
                motion.get("position_tolerance_mm", 0.2)
            ),
            orientation_tolerance_deg=float(
                motion.get("orientation_tolerance_deg", 0.2)
            ),
            joint_limit_margin_deg=float(
                motion.get("joint_limit_margin_deg", 0.5)
            ),
            state_provider=self.require_state,
        )
        with self.lock:
            self.micro_adjusters[side] = controller
        return controller

    def execute_tcp(
        self,
        side: str,
        dx: float,
        dy: float,
        dz: float,
        dry_run: bool,
        coordinate_frame: str = "waist",
    ) -> Any:
        if coordinate_frame not in ("waist", "tcp"):
            raise ApiError("TCP 坐标系必须为 waist 或 tcp。")
        max_translation = float(
            self.config_data.get("motion", {}).get("max_translation_mm", 20.0)
        )
        for axis, value in (("dx", dx), ("dy", dy), ("dz", dz)):
            if not math.isfinite(value) or abs(value) > max_translation:
                raise ApiError(
                    f"{axis} 必须是 [-{max_translation:.1f}, {max_translation:.1f}] mm 内的有限数值。"
                )
        controller = self.get_micro_adjuster(side, dry_run)
        with self.station_io_lock:
            if self.hold_requested.is_set():
                return {"sent": False, "cancelled": True}
            return controller.move_relative_mm(
                dx,
                dy,
                dz,
                coordinate_frame=coordinate_frame,
            )

    def list_pose_files(self) -> list[str]:
        paths = set(APP_DIR.glob("*.json"))
        poses_dir = APP_DIR / "poses"
        if poses_dir.is_dir():
            paths.update(poses_dir.rglob("*.json"))
        return [path.relative_to(APP_DIR).as_posix() for path in sorted(paths)]

    def resolve_pose_file(self, selected: Any) -> Path:
        if not isinstance(selected, str) or not selected.strip():
            raise ApiError("请选择 JSON 姿态文件。")
        root = APP_DIR.resolve()
        path = (root / selected).resolve()
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise ApiError("JSON 文件必须位于项目目录内。", HTTPStatus.FORBIDDEN) from exc
        if path.suffix.lower() != ".json" or not path.is_file():
            raise ApiError("所选 JSON 文件不存在。", HTTPStatus.NOT_FOUND)
        return path

    def status(self) -> dict[str, Any]:
        with self.lock:
            station_connected = self.station is not None
            dry_run = self.dry_run
            active_task = dict(self.active_task) if self.active_task else None
            last_task = dict(self.last_task) if self.last_task else None
            state = self.latest_state
            state_time = self.latest_state_time
            logs = list(self.logs)
            json_motion = dict(self.json_motion) if self.json_motion else None
        return {
            "connected": station_connected,
            "dry_run": dry_run,
            "hold_requested": self.hold_requested.is_set(),
            "json_motion": json_ready(json_motion),
            "state": build_state_view(state, state_time),
            "active_task": json_ready(active_task),
            "last_task": json_ready(last_task),
            "cameras": self.camera_hub.status(),
            "chassis": {
                "available": False,
                "reason": (
                    "当前 XROCS 的 TienYi2Pro Station 未实现 chassis action；"
                    "所需 knewbots_msgs 也未安装，已禁用以避免伪控制。"
                ),
            },
            "logs": logs,
            "server_time": time.time(),
        }


def as_vector(value: Any, length: int) -> list[float] | None:
    if value is None:
        return None
    try:
        vector = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None
    if vector.size != length or not np.isfinite(vector).all():
        return None
    return [float(item) for item in vector]


def estimate_body_state(waist: list[float], leg: list[float]) -> tuple[float, float]:
    link_32_to_51 = 0.35
    link_51_to_52 = 0.24
    rad_51, rad_52 = leg
    height_m = math.sqrt(
        link_32_to_51**2
        + link_51_to_52**2
        + 2.0 * link_32_to_51 * link_51_to_52 * math.cos(-rad_51)
    )
    height_norm = min(
        max(
            (height_m - BODY_HEIGHT_MODEL_MIN_M)
            / (BODY_HEIGHT_MODEL_MAX_M - BODY_HEIGHT_MODEL_MIN_M),
            0.0,
        ),
        1.0,
    )
    return height_norm, waist[1] + rad_52 + rad_51


def build_state_view(state: Mapping[str, Any], timestamp: float) -> dict[str, Any]:
    now = time.time()
    vectors: dict[str, Any] = {
        "head": state.get("head_joints"),
        "left_arm": state.get("arm_joints", {}).get("left")
        if isinstance(state.get("arm_joints"), Mapping)
        else None,
        "right_arm": state.get("arm_joints", {}).get("right")
        if isinstance(state.get("arm_joints"), Mapping)
        else None,
        "waist": state.get("waist_joints"),
        "leg": state.get("leg_joints"),
    }
    groups: dict[str, Any] = {}
    raw_vectors: dict[str, list[float]] = {}
    for name, raw in vectors.items():
        values = as_vector(raw, len(GROUP_SPECS[name]))
        if values is not None:
            raw_vectors[name] = values
        groups[name] = {
            "values_rad": [round(value, 6) for value in values]
            if values is not None
            else None,
            "values_deg": [round(math.degrees(value), 3) for value in values]
            if values is not None
            else None,
            "age_seconds": round(now - timestamp, 2) if values is not None and timestamp else None,
        }
    hands = state.get("hand_joints", {})
    grippers: dict[str, Any] = {}
    for side in ("left", "right"):
        values = as_vector(hands.get(side), 1) if isinstance(hands, Mapping) else None
        grippers[side] = {
            "position": round(min(max(values[0], 0.0), 1.0), 4) if values else None,
        }

    arm_poses = state.get("arm_pose", {})
    tcp: dict[str, Any] = {}
    for side in ("left", "right"):
        values = as_vector(arm_poses.get(side), 7) if isinstance(arm_poses, Mapping) else None
        tcp[side] = {
            "xyz_mm": [round(value * 1000.0, 2) for value in values[:3]] if values else None,
            "quaternion": [round(value, 5) for value in values[3:]] if values else None,
        }

    body = {"height": None, "pitch_rad": None, "pitch_deg": None}
    if "waist" in raw_vectors and "leg" in raw_vectors:
        height, pitch = estimate_body_state(raw_vectors["waist"], raw_vectors["leg"])
        body = {
            "height": round(height, 4),
            "pitch_rad": round(pitch, 6),
            "pitch_deg": round(math.degrees(pitch), 3),
        }
    return {
        "available": bool(state),
        "timestamp": timestamp or None,
        "age_seconds": round(now - timestamp, 2) if timestamp else None,
        "groups": groups,
        "grippers": grippers,
        "body": body,
        "tcp": tcp,
    }


def finite_float(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ApiError(f"{name} 必须是数值。") from exc
    if not math.isfinite(number):
        raise ApiError(f"{name} 不能是 NaN 或 Inf。")
    return number


def normalize_pose_filename(value: Any) -> str:
    raw = value.strip() if isinstance(value, str) else ""
    if raw.lower().endswith(".json"):
        raw = raw[:-5]
    if not raw:
        raw = time.strftime("current_pose_%Y%m%d_%H%M%S")
    chars: list[str] = []
    for char in raw:
        if char.isalnum() or char in ("_", "-", "."):
            chars.append(char)
        elif char.isspace():
            chars.append("_")
        else:
            chars.append("_")
    stem = re.sub(r"_+", "_", "".join(chars)).strip("._-")
    if not stem:
        stem = time.strftime("current_pose_%Y%m%d_%H%M%S")
    return f"{stem}.json"


def float_list(value: Any, name: str, length: int) -> list[float]:
    if not isinstance(value, list) or len(value) != length:
        raise ApiError(f"{name} 必须包含 {length} 个数值。")
    return [finite_float(item, f"{name}[{index}]") for index, item in enumerate(value)]


def json_ready(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def format_result(result: Any) -> str:
    try:
        return json.dumps(json_ready(result), ensure_ascii=False, indent=2, default=str)
    except Exception:
        return str(result)


class TienYiHttpServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], service: RobotWebService, token: str) -> None:
        super().__init__(address, TienYiRequestHandler)
        self.service = service
        self.token = token


class TienYiRequestHandler(BaseHTTPRequestHandler):
    server: TienYiHttpServer
    protocol_version = "HTTP/1.1"

    def handle(self) -> None:
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True

    def log_message(self, _format: str, *args: Any) -> None:
        return

    def end_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; connect-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; base-uri 'none'; frame-ancestors 'none'",
        )
        super().end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send_file(STATIC_DIR / "index.html", "text/html; charset=utf-8", public=True)
            return
        if parsed.path == "/web.css":
            self._send_file(STATIC_DIR / "web.css", "text/css; charset=utf-8", public=True)
            return
        if parsed.path == "/web.js":
            self._send_file(STATIC_DIR / "web.js", "application/javascript; charset=utf-8", public=True)
            return
        if parsed.path == "/healthz":
            self._send_json({"ok": True}, public=True)
            return
        if not self._authorized(parsed):
            self._send_error_json(HTTPStatus.UNAUTHORIZED, "访问令牌无效。")
            return
        try:
            if parsed.path == "/api/status":
                self._send_json(self.server.service.status())
                return
            if parsed.path == "/api/poses":
                self._send_json({"files": self.server.service.list_pose_files()})
                return
            if parsed.path.startswith("/api/cameras/") and parsed.path.endswith(".jpg"):
                key = parsed.path.removeprefix("/api/cameras/").removesuffix(".jpg")
                if key not in CAMERA_ORDER:
                    raise ApiError("未知相机。", HTTPStatus.NOT_FOUND)
                frame = self.server.service.camera_hub.get_frame(key)
                if frame is None:
                    self.send_response(HTTPStatus.NO_CONTENT)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(frame.jpeg)))
                self.send_header("Cache-Control", "no-store, max-age=0")
                self.end_headers()
                self.wfile.write(frame.jpeg)
                return
            raise ApiError("接口不存在。", HTTPStatus.NOT_FOUND)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
        except ApiError as exc:
            self._send_error_json(exc.status, str(exc))
        except Exception as exc:
            self.server.service.log(f"GET {parsed.path} 失败: {exc}\n{traceback.format_exc()}")
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, "服务器内部错误。")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if not self._authorized(parsed):
            self._send_error_json(HTTPStatus.UNAUTHORIZED, "访问令牌无效。")
            return
        try:
            payload = self._read_json()
            result, status = self._dispatch_post(parsed.path, payload)
            self._send_json(result, status=status)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
        except ApiError as exc:
            self._send_error_json(exc.status, str(exc))
        except Exception as exc:
            self.server.service.log(f"POST {parsed.path} 失败: {exc}\n{traceback.format_exc()}")
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, "服务器内部错误。")

    def _dispatch_post(self, path: str, payload: Mapping[str, Any]) -> tuple[dict[str, Any], HTTPStatus]:
        service = self.server.service
        if path == "/api/connect":
            return service.connect(), HTTPStatus.OK
        if path == "/api/disconnect":
            return service.disconnect(), HTTPStatus.OK
        if path == "/api/state/refresh":
            service.restart_state_worker()
            return {"message": "状态刷新线程已重启。"}, HTTPStatus.OK
        if path == "/api/settings":
            return service.set_dry_run(payload.get("dry_run")), HTTPStatus.OK
        if path == "/api/cameras/start":
            station = service.require_station()
            count = service.camera_hub.start(station, service.config_data)
            return {"count": count}, HTTPStatus.OK
        if path == "/api/cameras/stop":
            service.camera_hub.stop()
            return {"message": "相机订阅已停止。"}, HTTPStatus.OK
        if path == "/api/poses/save":
            return service.save_current_pose(payload.get("filename")), HTTPStatus.OK
        if path == "/api/motion/hold":
            return service.hold_current_position(), HTTPStatus.OK
        if path == "/api/motion/joint":
            group = payload.get("group")
            if group not in GROUP_SPECS:
                raise ApiError("Unknown joint group.")
            if "values_rad" in payload:
                values = float_list(payload.get("values_rad"), "values_rad", len(GROUP_SPECS[group]))
            else:
                values = [
                    math.radians(value)
                    for value in float_list(payload.get("values_deg"), "values_deg", len(GROUP_SPECS[group]))
                ]
            for spec, value in zip(GROUP_SPECS[group], values):
                lower = math.radians(spec.lower_deg)
                upper = math.radians(spec.upper_deg)
                if not lower <= value <= upper:
                    raise ApiError(
                        f"{spec.label} target {value:.4f} rad outside [{lower:.4f}, {upper:.4f}] rad."
                    )
            dry_run = service.dry_run
            task = service.submit_motion(
                f"发送 {group}",
                lambda: service.execute_pose({group: values}, dry_run),
                replaces_json=not dry_run,
            )
            return {"task": task}, HTTPStatus.ACCEPTED
        if path == "/api/motion/body":
            height = finite_float(payload.get("height"), "height")
            if "pitch_rad" in payload:
                pitch_rad = finite_float(payload.get("pitch_rad"), "pitch_rad")
            else:
                pitch_rad = math.radians(finite_float(payload.get("pitch_deg"), "pitch_deg"))
            if not BODY_HEIGHT_MIN_NORMALIZED <= height <= 1.0:
                raise ApiError(
                    f"height must be between {BODY_HEIGHT_MIN_NORMALIZED:.3f} and 1.0."
                )
            min_pitch = math.radians(-15.0)
            max_pitch = math.radians(15.0)
            if not min_pitch <= pitch_rad <= max_pitch:
                raise ApiError("pitch must be between -0.2618 rad and 0.2618 rad.")
            dry_run = service.dry_run
            task = service.submit_motion(
                "发送 height / pitch",
                lambda: service.execute_pose(
                    {"height": height, "pitch": pitch_rad}, dry_run
                ),
                replaces_json=not dry_run,
            )
            return {"task": task}, HTTPStatus.ACCEPTED
        if path == "/api/motion/gripper":
            side = payload.get("side")
            if side not in ("left", "right"):
                raise ApiError("夹爪必须为 left 或 right。")
            position = finite_float(payload.get("position"), "position")
            if not 0.0 <= position <= 1.0:
                raise ApiError("夹爪开合必须在 0.0 到 1.0 之间。")
            dry_run = service.dry_run
            return service.execute_gripper(side, position, dry_run), HTTPStatus.OK
        if path == "/api/motion/tcp":
            side = payload.get("side")
            dx = finite_float(payload.get("dx_mm"), "dx_mm")
            dy = finite_float(payload.get("dy_mm"), "dy_mm")
            dz = finite_float(payload.get("dz_mm"), "dz_mm")
            coordinate_frame = payload.get("coordinate_frame", "waist")
            if coordinate_frame not in ("waist", "tcp"):
                raise ApiError("TCP 坐标系必须为 waist 或 tcp。")
            dry_run = service.dry_run
            task = service.submit_motion(
                f"{side} TCP 微调 ({coordinate_frame})",
                lambda: service.execute_tcp(
                    side,
                    dx,
                    dy,
                    dz,
                    dry_run,
                    coordinate_frame=coordinate_frame,
                ),
                replaces_json=not dry_run,
            )
            return {"task": task}, HTTPStatus.ACCEPTED
        if path == "/api/motion/pose":
            pose_file = service.resolve_pose_file(payload.get("file"))
            dry_run = service.dry_run
            task = service.submit_motion(
                f"执行 JSON: {pose_file.name}",
                lambda cancel_event: service.execute_pose(
                    load_pose_json(pose_file), dry_run, cancel_event
                ),
                json_source=pose_file.relative_to(APP_DIR).as_posix(),
            )
            return {"task": task}, HTTPStatus.ACCEPTED
        if path.startswith("/api/motion/chassis"):
            raise ApiError(
                "底盘接口当前不可用：Station 未实现 chassis action，且 knewbots_msgs 未安装。",
                HTTPStatus.CONFLICT,
            )
        raise ApiError("接口不存在。", HTTPStatus.NOT_FOUND)

    def _read_json(self) -> Mapping[str, Any]:
        raw_length = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise ApiError("无效的 Content-Length。") from exc
        if length < 0 or length > 64 * 1024:
            raise ApiError("请求体过大。", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        if length == 0:
            return {}
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ApiError("请求必须是 UTF-8 JSON。") from exc
        if not isinstance(payload, Mapping):
            raise ApiError("请求 JSON 必须是对象。")
        return payload

    def _authorized(self, parsed: Any) -> bool:
        header_token = self.headers.get("X-Tienyi-Token", "")
        query_token = parse_qs(parsed.query).get("token", [""])[0]
        supplied = header_token or query_token
        return bool(supplied) and secrets.compare_digest(supplied, self.server.token)

    def _send_file(self, path: Path, content_type: str, *, public: bool = False) -> None:
        if not path.is_file():
            self._send_error_json(HTTPStatus.NOT_FOUND, "静态文件不存在。")
            return
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store" if not public else "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _send_json(
        self, payload: Mapping[str, Any], *, status: HTTPStatus = HTTPStatus.OK, public: bool = False
    ) -> None:
        data = json.dumps(json_ready(payload), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store" if not public else "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _send_error_json(self, status: HTTPStatus, message: str) -> None:
        self._send_json({"error": message}, status=status)


class SingleInstanceLock:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.handle: Any | None = None

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("w", encoding="utf-8")
        try:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self.handle.close()
            self.handle = None
            raise RuntimeError("浏览器控制服务已在运行。") from exc
        self.handle.write(str(os.getpid()))
        self.handle.flush()

    def release(self) -> None:
        if self.handle is not None:
            try:
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
            finally:
                self.handle.close()
                self.handle = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TienYi 2.0 Pro browser controller")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--token", default=os.environ.get("TIENYI_WEB_TOKEN", ""))
    parser.add_argument("--advertise-host", default="172.16.16.87")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 1 <= args.port <= 65535:
        raise SystemExit("port 必须在 1 到 65535 之间")
    token = args.token or secrets.token_urlsafe(24)
    lock = SingleInstanceLock(Path("/tmp/tienyi2_pro_web.lock"))
    try:
        lock.acquire()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    service = RobotWebService()
    server = TienYiHttpServer((args.host, args.port), service, token)
    print("TienYi 2.0 Pro 浏览器控制服务已启动")
    print(f"Open: http://{args.advertise_host}:{args.port}/?token={token}")
    print("默认 Dry run；仅在网页中显式关闭 Dry run 后才发送真实运动指令。")
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("正在停止服务...")
    finally:
        server.shutdown()
        server.server_close()
        service.shutdown()
        lock.release()


if __name__ == "__main__":
    main()
