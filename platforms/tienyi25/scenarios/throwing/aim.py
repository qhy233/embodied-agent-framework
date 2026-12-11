"""投壶瞄准：由壶口坐标解算腰偏航与出手时刻。

模型只负责曲线形状（右臂正运动学 + 无阻力弹道），速度偏差收进单一标度 kappa；
参考点吸收相机外参、工具系、箭在手中位置等系统偏差。推导与标定见 AIM_CALIBRATION.md。

甩臂由 arrow_throw.py 按 smoothstep 流式下发、出手由独立进程按时间触发，因此归一化
时间 tau = release_time / swing_s 直接可得，无需从关节角反解。

正运动学走 pin_kine、工具偏移读 tool_frame、swing_s 与投掷预设读配置，模块内不硬编码
任何标定常数；配置或 URDF 变更会自动跟随。
"""

from __future__ import annotations

import math

import numpy as np

import settings
import tool_frame

_CONFIG = settings.TASK["aim"]
_REFERENCE = _CONFIG["reference"]
_TOOL = tool_frame.load_tool("right")
_WINDUP = np.asarray(settings.PRESETS["throw_windup"]["right_arm"], dtype=float)
_SWING = np.asarray(settings.PRESETS["throw_swing"]["right_arm"], dtype=float)
_DELTA = _SWING - _WINDUP
_SWING_S = float(settings.TASK["throw"]["swing_s"])
_GRAVITY = 9.81
_FRAC_STEP = 1e-4          # 姿态插值比例的差分步长（无量纲）
_TIME_STEP = 1e-5          # 出手时刻的差分步长（s）


def _tool_position(station, joints) -> np.ndarray:
    """右手工具点（箭）在 waist_yaw_link 下的位置。

    注意 pin_kine 会把传入的关节角写进其内部状态；这里传的是轨迹上的假想角。
    """
    pin_kine = station.get_robot_handle().get("robot").pin_kine
    tcp = tool_frame.pose_7d(pin_kine.get_right_tcp_pose(np.asarray(joints, dtype=float)))
    return tool_frame.tool_from_tcp(tcp, _TOOL)[:3]


def landing(station, release_time_s, *, kappa=None, pot_height_m=None) -> tuple[float, float]:
    """该出手时刻下落点在 waist_yaw_link 的 (水平距 m, 方位角 rad)。

    tau  = release_time / swing_s          归一化时间
    frac = sigma(tau) = tau²(3−2tau)       姿态插值比例
    v    = dp/dfrac · sigma'(tau)/swing_s · kappa
    """
    scale = float(_CONFIG["kappa"]) if kappa is None else float(kappa)
    height = float(_REFERENCE["pot_xyz"][2]) if pot_height_m is None else float(pot_height_m)
    tau = float(release_time_s) / _SWING_S
    if not 0.0 < tau < 1.0:
        raise ValueError(
            f"出手时刻 {float(release_time_s):.4f} s 必须落在 (0, {_SWING_S}) 内"
        )
    frac = tau * tau * (3.0 - 2.0 * tau)
    position = _tool_position(station, _WINDUP + frac * _DELTA)
    velocity = (
        (
            _tool_position(station, _WINDUP + (frac + _FRAC_STEP) * _DELTA)
            - _tool_position(station, _WINDUP + (frac - _FRAC_STEP) * _DELTA)
        )
        / (2.0 * _FRAC_STEP)
        * (6.0 * tau * (1.0 - tau) / _SWING_S)
        * scale
    )
    rise = velocity[2] ** 2 + 2.0 * _GRAVITY * (position[2] - height)
    if rise < 0.0:
        raise ValueError(f"出手时刻 {float(release_time_s):.4f} s 的弹道打不到壶口高度")
    flight = (velocity[2] + math.sqrt(rise)) / _GRAVITY
    point = position[:2] + velocity[:2] * flight
    return float(math.hypot(point[0], point[1])), float(math.atan2(point[1], point[0]))


def range_slope(station, release_time_s, **kwargs) -> float:
    """dR/d(release_time)，单位 m/s。中心差分。"""
    high = landing(station, float(release_time_s) + _TIME_STEP, **kwargs)[0]
    low = landing(station, float(release_time_s) - _TIME_STEP, **kwargs)[0]
    return (high - low) / (2.0 * _TIME_STEP)


def solve(station, pot_xyz, waist_yaw_now) -> tuple[float, float]:
    """由壶口坐标解算 (腰偏航目标 rad, 出手时刻 s)。

    pot_xyz        壶口中心在 waist_yaw_link 下的 [x, y, z]
    waist_yaw_now  测量该坐标时的实际腰角

    转腰后复测时，用新坐标与当时的腰角再调用一次即可，无需另写残差公式。
    """
    reference_xyz = _REFERENCE["pot_xyz"]
    if abs(float(pot_xyz[2]) - float(reference_xyz[2])) > float(_CONFIG["pot_height_tolerance_m"]):
        raise ValueError(
            f"壶口高度 {float(pot_xyz[2]):.3f} m 偏离参考 {float(reference_xyz[2]):.3f} m 过多"
        )

    time_ref = float(_REFERENCE["release_time_s"])
    range_ref, azimuth_ref = landing(station, time_ref)
    delta_range = math.hypot(pot_xyz[0], pot_xyz[1]) - math.hypot(
        reference_xyz[0], reference_xyz[1]
    )

    # 差分求出手时刻：模型只提供形状，绝对偏差被参考点抵消。
    # 单步限幅到窗口的 1/4，避免斜率接近零时跨过 R(t) 的峰值。
    low, high = (float(value) for value in _CONFIG["release_clamp_s"])
    limit = 0.25 * (high - low)
    release = time_ref
    for _ in range(4):
        slope = range_slope(station, release)
        if abs(slope) < 0.1:
            raise ValueError(
                f"出手时刻 {release:.4f} s 处 dR/dt = {slope:+.3f} m/s 过小，"
                f"接近 R(t) 峰值，无法求解；请检查 release_clamp_s 是否跨越峰值"
            )
        step = (delta_range - (landing(station, release)[0] - range_ref)) / slope
        release = min(max(release + min(max(step, -limit), limit), low), high)

    # 改出手时刻会让落点方位漂移，必须扣掉
    correction = (
        math.atan2(pot_xyz[1], pot_xyz[0])
        - math.atan2(reference_xyz[1], reference_xyz[0])
        - (landing(station, release)[1] - azimuth_ref)
    )
    limit_psi = float(_CONFIG["max_waist_correction_rad"])
    return float(waist_yaw_now) + min(max(correction, -limit_psi), limit_psi), release


def kappa_for_range(station, measured_range_m, release_time_s, *, pot_height_m=None) -> float:
    """由实测落点水平距反解出手速度标度 kappa（射程随 kappa 单调）。"""
    scale = float(_CONFIG["kappa"])
    step = 1e-4
    for _ in range(8):
        high = landing(station, release_time_s, kappa=scale + step, pot_height_m=pot_height_m)[0]
        low = landing(station, release_time_s, kappa=scale - step, pot_height_m=pot_height_m)[0]
        current = landing(station, release_time_s, kappa=scale, pot_height_m=pot_height_m)[0]
        scale += (float(measured_range_m) - current) * 2.0 * step / (high - low)
    return scale


def describe(station, *, kappa=None, pot_height_m=None) -> dict:
    """当前配置下的曲线特征，供启动自检：峰值、窗口两端、工作点斜率。

    不与任何硬编码常数比对——swing_s、预设、tool.right、URDF 变了这里就会跟着变，
    直接看输出是否符合预期即可。
    """
    options = {"kappa": kappa, "pot_height_m": pot_height_m}
    low, high = (float(value) for value in _CONFIG["release_clamp_s"])
    time_ref = float(_REFERENCE["release_time_s"])
    samples = np.arange(0.02 * _SWING_S, 0.98 * _SWING_S, _SWING_S / 2000.0)
    peak_time = max(samples, key=lambda t: landing(station, t, **options)[0])
    return {
        "swing_s": _SWING_S,
        "elbow_peak_speed_rad_s": float(abs(_DELTA[3]) * 1.5 / _SWING_S),
        "peak_time_s": float(peak_time),
        "peak_range_m": landing(station, peak_time, **options)[0],
        "clamp_s": [low, high],
        "clamp_range_m": [
            landing(station, low, **options)[0],
            landing(station, high, **options)[0],
        ],
        "reference_time_s": time_ref,
        "reference_range_m": landing(station, time_ref, **options)[0],
        "reference_azimuth_rad": landing(station, time_ref, **options)[1],
        "reference_slope_m_s": range_slope(station, time_ref, **options),
        "clamp_spans_peak": bool(low < peak_time < high),
    }
