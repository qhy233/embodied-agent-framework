"""右臂投掷：xrocs 位置接口按固定周期的 smoothstep 轨迹点甩臂。

绕开 MoveIt，直接以控制频率流式下发关节位置。轨迹：当前位 → 后摆
（WINDUP）→ 快速前甩（SWING，由独立进程计时并通知主进程释放）。

天轶2Pro 没有 Skydroid 遥控器，因此没有天工3 那道 E 挡安全联锁，甩臂期间无法
在控制周期内中止。执行前必须由操作员确认场地安全。
"""

from __future__ import annotations

import multiprocessing
import time
from typing import Any

import numpy as np

import settings

_RATE_HZ = float(settings.TASK["station"]["control_rate_hz"])
_PERIOD_S = 1.0 / _RATE_HZ
_RELEASE_POLL_S = 0.001
_MP_CONTEXT = multiprocessing.get_context("spawn")


def _smoothstep(ratio: float) -> float:
    value = max(0.0, min(1.0, ratio))
    return value * value * (3.0 - 2.0 * value)


def _submit_arm(station: Any, left_arm: np.ndarray, right_arm: np.ndarray) -> None:
    """下发一个双臂轨迹点（左 11-17，右 21-27）。"""
    station.get_robot_handle().get("robot").arm_ctrler.set_cmd_position(
        np.concatenate((left_arm, right_arm)).astype(float).tolist()
    )


def _submit_hand(station: Any, right_hand: np.ndarray) -> None:
    """下发右手手型，不调用包含隐式控制周期 sleep 的 execute_action。"""
    station.execute_hand_action({"hand": {"position": {"right": right_hand.tolist()}}})


def _arm_vector(values: Any, name: str) -> np.ndarray:
    if values is None:
        raise RuntimeError(f"未收到{name}状态")
    vector = np.asarray(values, dtype=float)
    if vector.shape != (7,) or not np.all(np.isfinite(vector)):
        raise RuntimeError(f"{name}状态无效: {values!r}")
    return vector


def _sleep_until(deadline: float) -> None:
    remaining = deadline - time.monotonic()
    if remaining > 0.0:
        time.sleep(remaining)


def _release_timer_process(
    ready_event: Any,
    start_event: Any,
    release_event: Any,
    release_deadline: Any,
) -> None:
    ready_event.set()
    start_event.wait()
    _sleep_until(release_deadline.value)
    release_event.set()


def _run_segment(
    station: Any,
    left_arm: np.ndarray,
    start_right_arm: np.ndarray,
    target_right_arm: np.ndarray,
    hold_right_hand: np.ndarray,
    release_right_hand: np.ndarray | None,
    duration_s: float,
    release_time: float | None = None,
) -> None:
    """以绝对时钟下发固定轨迹，由独立计时进程触发释放。"""
    if duration_s <= 0.0:
        raise ValueError(f"轨迹时长必须大于 0: {duration_s}")
    if release_right_hand is not None and (
        release_time is None or not 0.0 <= release_time <= duration_s
    ):
        raise ValueError(
            f"release_time 必须位于 [0, {duration_s}]，当前为 {release_time}"
        )
    point_count = max(2, int(round(duration_s * _RATE_HZ)))
    delta_right_arm = target_right_arm - start_right_arm
    trajectory = tuple(
        start_right_arm + delta_right_arm * _smoothstep(index / (point_count - 1))
        for index in range(point_count)
    )
    timer_process = None
    ready_event = start_event = release_event = release_deadline = None
    if release_right_hand is not None:
        ready_event = _MP_CONTEXT.Event()
        start_event = _MP_CONTEXT.Event()
        release_event = _MP_CONTEXT.Event()
        release_deadline = _MP_CONTEXT.Value("d", 0.0)
        timer_process = _MP_CONTEXT.Process(
            target=_release_timer_process,
            args=(ready_event, start_event, release_event, release_deadline),
            daemon=True,
        )
        timer_process.start()
        if not ready_event.wait(timeout=2.0):
            timer_process.terminate()
            timer_process.join()
            raise RuntimeError("释放计时进程启动超时")
    _submit_hand(station, hold_right_hand)
    started_at = time.monotonic()
    if timer_process is not None:
        release_deadline.value = started_at + release_time
        start_event.set()
    released = release_right_hand is None

    def wait_until(deadline: float) -> None:
        nonlocal released
        if released:
            _sleep_until(deadline)
            return
        while True:
            if release_event.is_set():
                _submit_hand(station, release_right_hand)
                released = True
                print(
                    f"计时触发释放: elapsed={time.monotonic() - started_at:.4f}s, "
                    f"target={release_time:.4f}s",
                    flush=True,
                )
                _sleep_until(deadline)
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return
            time.sleep(min(_RELEASE_POLL_S, remaining))

    try:
        for index, right_arm in enumerate(trajectory):
            _sleep_until(started_at + index * _PERIOD_S)
            _submit_arm(station, left_arm, right_arm)
            wait_until(started_at + (index + 1) * _PERIOD_S)
        if timer_process is not None and not released:
            timer_process.join(timeout=0.05)
            wait_until(time.monotonic())
            if not released:
                raise TimeoutError(f"释放计时进程未在 {duration_s:.3f}s 轨迹内触发")
    finally:
        if timer_process is not None:
            start_event.set()
            timer_process.join(timeout=0.2)
            if timer_process.is_alive():
                timer_process.terminate()
                timer_process.join()


def throw_arrow(
    station: Any,
    release_time: float = 0.15,
) -> None:
    """右臂移动到后摆位，再快速前甩并按时间释放。"""
    throw_config = settings.TASK["throw"]
    windup = np.asarray(settings.PRESETS["throw_windup"]["right_arm"], dtype=float)
    swing = np.asarray(settings.PRESETS["throw_swing"]["right_arm"], dtype=float)
    hold_hand = np.asarray(settings.HANDS["grip"], dtype=float)
    release_hand = np.asarray(settings.HANDS["throw_arrow"], dtype=float)
    robot = station.get_robot_handle().get("robot")
    left_arm = _arm_vector(robot.state.get_left_arm_pos_list(), "左臂位置")
    current_right = _arm_vector(robot.state.get_right_arm_pos_list(), "右臂位置")
    speed_limits = [3.0] * 14
    speed_limits[10] = float(throw_config["id24_speed_limit_rad_s"])
    robot.arm_ctrler.set_motor_config(spd=speed_limits)
    _run_segment(
        station,
        left_arm,
        current_right,
        windup,
        hold_hand,
        None,
        float(throw_config["windup_s"]),
    )
    time.sleep(0.5)
    _run_segment(
        station,
        left_arm,
        windup,
        swing,
        hold_hand,
        release_hand,
        float(throw_config["swing_s"]),
        release_time,
    )
    print("投掷完成，右臂位于 throw_swing，右手已执行释放手型", flush=True)

def throw_arrow_3d(
    station: Any,
    release_time: float = 0.15,
) -> None:
    """右臂移动到后摆位，再快速前甩并按时间释放。"""
    throw_config = settings.TASK["throw"]
    windup = np.asarray(settings.PRESETS["throw_windup"]["right_arm"], dtype=float)
    swing = np.asarray(settings.PRESETS["throw_swing"]["right_arm"], dtype=float)
    hold_hand = np.asarray(settings.HANDS["3d"], dtype=float)
    release_hand = np.asarray(settings.HANDS["3d_throw"], dtype=float)
    robot = station.get_robot_handle().get("robot")
    left_arm = _arm_vector(robot.state.get_left_arm_pos_list(), "左臂位置")
    current_right = _arm_vector(robot.state.get_right_arm_pos_list(), "右臂位置")
    speed_limits = [3.0] * 14
    speed_limits[10] = float(throw_config["id24_speed_limit_rad_s"])
    robot.arm_ctrler.set_motor_config(spd=speed_limits)
    _run_segment(
        station,
        left_arm,
        current_right,
        windup,
        hold_hand,
        None,
        float(throw_config["windup_s"]),
    )
    time.sleep(0.5)
    _run_segment(
        station,
        left_arm,
        windup,
        swing,
        hold_hand,
        release_hand,
        float(throw_config["swing_s"]),
        release_time,
    )
    print("投掷完成，右臂位于 throw_swing，右手已执行释放手型", flush=True)