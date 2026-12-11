#!/usr/bin/env python3
"""
TienYi 2.0 Pro — 底盘微调控制

功能
----
1. 非交互式底盘微调。
2. 支持函数接口，可复用其他阶段创建的 station。
3. 支持命令行接口。
4. 支持按相对距离移动：
       dx_mm      前后位移，单位毫米
       dy_mm      左右位移，单位毫米
       dyaw_deg   偏航旋转，单位度
5. 支持直接发送速度并持续指定时间。
6. 运动结束、发生异常或收到 Ctrl+C 时，强制发送零速度停车。

说明
----
station 的底盘接口为速度控制：

    {
        "chassis": {
            "move_vel": [vx, vy, wz]
        }
    }

其中：
    vx：底盘 X 方向速度，m/s
    vy：底盘 Y 方向速度，m/s
    wz：底盘偏航角速度，rad/s

由于示例代码中的 chassis_state 尚未实现，本脚本的相对距离控制
属于基于时间的开环估算，不是带里程计反馈的闭环定位。
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from typing import Any, Mapping

from xrocs.entity.station.TienYi2Pro.tienyi2_pro_ros2_station import (
    TienYi2ProRos2Station,
)
try:
    from tienyi2_pro_config import load_profile
except Exception:  # pragma: no cover - fallback keeps old standalone behavior.
    load_profile = None


# ============================================================
# 默认 Station 配置
# ============================================================

DEFAULT_CONFIG: dict[str, Any] = {
    "hand": {
        "left": {
            "enable": False,
        },
        "right": {
            "enable": False,
        },
    },
    "robot": {
        "enable": True,
        "controller": {
            # station/机器人状态基础订阅
            "sub_robot_state": True,

            # 关闭与底盘微调无关的状态订阅
            "sub_head_status": False,
            "sub_arm_status": False,
            "sub_waist_status": False,
            "sub_leg_status": False,
            "enable_pin_kine": False,

            # 只开启底盘控制器
            "enable_head_controller": False,
            "enable_arm_controller": False,
            "enable_waist_controller": False,
            "enable_leg_controller": False,
            "enable_body_pitch_controller": False,
            "enable_chassis_controller": True,
            "enable_direct_motion_controller": False,
            "enable_moveit_motion_controller": False,
        },
    },
    "force_sensor": {},
    "camera": {},
    "basic": {
        "control_rate_hz": 100,
    },
}

if load_profile is not None:
    try:
        DEFAULT_CONFIG = load_profile("chassis")
    except Exception as exc:
        warnings.warn(
            f"Failed to load tienyi2_pro_config.yaml profile 'chassis'; "
            f"using built-in defaults: {exc}",
            RuntimeWarning,
        )

# ============================================================
# 创建 Station
# ============================================================

def create_station(
    config: Mapping[str, Any] | None = None,
    *,
    connect_wait_seconds: float = 1.0,
) -> TienYi2ProRos2Station:
    """
    创建用于底盘控制的 station。

    如果前面阶段已经创建了 station，建议直接复用原 station，
    不需要再次调用此函数。
    """
    cfg = config or DEFAULT_CONFIG

    station = TienYi2ProRos2Station(
        robot_dict=cfg.get(
            "robot",
            {},
        ),
        camera_dict=cfg.get(
            "camera",
            {},
        ),
        hand_dict=cfg.get(
            "hand",
            {},
        ),
        force_sensor_dict=cfg.get(
            "force_sensor",
            {},
        ),
        control_rate_hz=cfg.get(
            "basic",
            {},
        ).get(
            "control_rate_hz",
            100,
        ),
    )

    if connect_wait_seconds > 0:
        time.sleep(connect_wait_seconds)

    return station


# ============================================================
# 底盘微调控制器
# ============================================================

class ChassisMicroAdjuster:
    """
    TienYi 2.0 Pro 底盘微调控制器。

    坐标方向通常为：
        +vx：前进
        -vx：后退
        +vy：向左平移
        -vy：向右平移
        +wz：逆时针旋转
        -wz：顺时针旋转

    实际正负方向仍应以机器人底盘驱动定义为准。
    第一次真机测试建议使用很小的速度和持续时间。
    """

    def __init__(
        self,
        station: TienYi2ProRos2Station,
        *,
        dry_run: bool = False,
        publish_rate_hz: float = 20.0,
        max_linear_speed_mps: float = 0.15,
        max_angular_speed_rps: float = 0.50,
        max_duration_seconds: float = 10.0,
        stop_repeat: int = 3,
    ) -> None:
        if publish_rate_hz <= 0:
            raise ValueError(
                "publish_rate_hz 必须大于 0"
            )

        if max_linear_speed_mps <= 0:
            raise ValueError(
                "max_linear_speed_mps 必须大于 0"
            )

        if max_angular_speed_rps <= 0:
            raise ValueError(
                "max_angular_speed_rps 必须大于 0"
            )

        if max_duration_seconds <= 0:
            raise ValueError(
                "max_duration_seconds 必须大于 0"
            )

        if stop_repeat < 1:
            raise ValueError(
                "stop_repeat 必须至少为 1"
            )

        self.station = station
        self.dry_run = bool(dry_run)
        self.publish_rate_hz = float(
            publish_rate_hz
        )
        self.max_linear_speed_mps = float(
            max_linear_speed_mps
        )
        self.max_angular_speed_rps = float(
            max_angular_speed_rps
        )
        self.max_duration_seconds = float(
            max_duration_seconds
        )
        self.stop_repeat = int(stop_repeat)

    # ========================================================
    # 参数检查
    # ========================================================

    @staticmethod
    def _finite_float(
        value: float,
        name: str,
    ) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{name} 必须是数值"
            ) from exc

        if not math.isfinite(number):
            raise ValueError(
                f"{name} 不能是 NaN 或 Inf"
            )

        return number

    def _validate_velocity(
        self,
        vx: float,
        vy: float,
        wz: float,
    ) -> tuple[float, float, float]:
        vx = self._finite_float(vx, "vx")
        vy = self._finite_float(vy, "vy")
        wz = self._finite_float(wz, "wz")

        linear_speed = math.hypot(
            vx,
            vy,
        )

        if (
            linear_speed
            > self.max_linear_speed_mps
        ):
            raise ValueError(
                f"请求线速度 {linear_speed:.4f} m/s "
                f"超过限制 "
                f"{self.max_linear_speed_mps:.4f} m/s"
            )

        if (
            abs(wz)
            > self.max_angular_speed_rps
        ):
            raise ValueError(
                f"请求角速度 {abs(wz):.4f} rad/s "
                f"超过限制 "
                f"{self.max_angular_speed_rps:.4f} rad/s"
            )

        return vx, vy, wz

    # ========================================================
    # 底层速度发送
    # ========================================================

    @staticmethod
    def build_velocity_action(
        vx: float,
        vy: float,
        wz: float,
    ) -> dict[str, Any]:
        """构造底盘速度 action。"""
        return {
            "chassis": {
                "move_vel": [
                    float(vx),
                    float(vy),
                    float(wz),
                ]
            }
        }

    def send_velocity(
        self,
        vx: float,
        vy: float,
        wz: float,
    ) -> dict[str, Any]:
        """
        发送一次底盘速度命令。

        这个函数只发送一次，不负责持续时间，也不会自动停车。
        普通任务建议使用 move_velocity() 或 move_relative()。
        """
        vx, vy, wz = self._validate_velocity(
            vx,
            vy,
            wz,
        )

        action = self.build_velocity_action(
            vx,
            vy,
            wz,
        )

        if not self.dry_run:
            self.station.execute_action(
                action
            )

        return action

    def stop(self) -> dict[str, Any]:
        """
        强制停止底盘。

        为提高停车命令的可靠性，会重复发送数次零速度。
        """
        action = self.build_velocity_action(
            0.0,
            0.0,
            0.0,
        )

        if self.dry_run:
            print(
                "[DRY-RUN] stop:",
                action,
            )
            return action

        last_error: Exception | None = None

        for _ in range(self.stop_repeat):
            try:
                self.station.execute_action(
                    action
                )
                last_error = None

            except Exception as exc:
                last_error = exc

            time.sleep(0.02)

        if last_error is not None:
            raise RuntimeError(
                f"底盘停车命令发送失败: "
                f"{last_error}"
            ) from last_error

        return action

    # ========================================================
    # 按速度运动
    # ========================================================

    def move_velocity(
        self,
        vx: float,
        vy: float,
        wz: float,
        duration_seconds: float,
    ) -> dict[str, Any]:
        """
        按给定速度运动指定时间，结束后自动停车。

        参数：
            vx：X 方向速度，m/s
            vy：Y 方向速度，m/s
            wz：偏航角速度，rad/s
            duration_seconds：持续时间，秒
        """
        vx, vy, wz = self._validate_velocity(
            vx,
            vy,
            wz,
        )

        duration_seconds = self._finite_float(
            duration_seconds,
            "duration_seconds",
        )

        if duration_seconds <= 0:
            raise ValueError(
                "duration_seconds 必须大于 0"
            )

        if (
            duration_seconds
            > self.max_duration_seconds
        ):
            raise ValueError(
                f"请求持续时间 "
                f"{duration_seconds:.3f} 秒超过限制 "
                f"{self.max_duration_seconds:.3f} 秒"
            )

        if (
            abs(vx) < 1e-12
            and abs(vy) < 1e-12
            and abs(wz) < 1e-12
        ):
            raise ValueError(
                "vx、vy、wz 不能全部为 0"
            )

        result = {
            "mode": "velocity",
            "vx_mps": vx,
            "vy_mps": vy,
            "wz_rps": wz,
            "duration_seconds": duration_seconds,
            "estimated_dx_mm": (
                vx * duration_seconds * 1000.0
            ),
            "estimated_dy_mm": (
                vy * duration_seconds * 1000.0
            ),
            "estimated_dyaw_deg": math.degrees(
                wz * duration_seconds
            ),
            "dry_run": self.dry_run,
        }

        print(
            json.dumps(
                result,
                ensure_ascii=False,
                indent=2,
            )
        )

        if self.dry_run:
            print(
                "[DRY-RUN] 未发送底盘运动命令"
            )
            return result

        period = 1.0 / self.publish_rate_hz
        deadline = (
            time.monotonic()
            + duration_seconds
        )

        try:
            # 在持续时间内周期性发送速度命令。
            while time.monotonic() < deadline:
                self.send_velocity(
                    vx,
                    vy,
                    wz,
                )

                remaining = (
                    deadline
                    - time.monotonic()
                )

                if remaining <= 0:
                    break

                time.sleep(
                    min(
                        period,
                        remaining,
                    )
                )

        finally:
            # 无论正常结束、报错还是 Ctrl+C，
            # 都发送零速度停车。
            try:
                self.stop()
            except Exception as stop_exc:
                print(
                    f"[ERROR] 底盘停车失败: "
                    f"{stop_exc}"
                )

        return result

    # ========================================================
    # 按相对距离运动
    # ========================================================

    def move_relative(
        self,
        dx_mm: float = 0.0,
        dy_mm: float = 0.0,
        dyaw_deg: float = 0.0,
        *,
        linear_speed_mps: float = 0.03,
        angular_speed_rps: float = 0.15,
    ) -> dict[str, Any]:
        """
        根据相对距离计算速度和持续时间并执行微调。

        参数：
            dx_mm：
                X 方向相对位移，单位毫米。

            dy_mm：
                Y 方向相对位移，单位毫米。

            dyaw_deg：
                偏航旋转量，单位度。

            linear_speed_mps：
                平移微调速度，默认 0.03 m/s。

            angular_speed_rps：
                旋转微调角速度，默认 0.15 rad/s。

        平移和旋转可以同时进行。函数会选择一个统一持续时间，
        再调整 vx、vy、wz，使各分量理论上同时到达目标。
        """
        dx_mm = self._finite_float(
            dx_mm,
            "dx_mm",
        )
        dy_mm = self._finite_float(
            dy_mm,
            "dy_mm",
        )
        dyaw_deg = self._finite_float(
            dyaw_deg,
            "dyaw_deg",
        )

        linear_speed_mps = self._finite_float(
            linear_speed_mps,
            "linear_speed_mps",
        )
        angular_speed_rps = self._finite_float(
            angular_speed_rps,
            "angular_speed_rps",
        )

        if linear_speed_mps <= 0:
            raise ValueError(
                "linear_speed_mps 必须大于 0"
            )

        if angular_speed_rps <= 0:
            raise ValueError(
                "angular_speed_rps 必须大于 0"
            )

        if (
            linear_speed_mps
            > self.max_linear_speed_mps
        ):
            raise ValueError(
                f"linear_speed_mps 超过限制 "
                f"{self.max_linear_speed_mps} m/s"
            )

        if (
            angular_speed_rps
            > self.max_angular_speed_rps
        ):
            raise ValueError(
                f"angular_speed_rps 超过限制 "
                f"{self.max_angular_speed_rps} rad/s"
            )

        dx_m = dx_mm / 1000.0
        dy_m = dy_mm / 1000.0
        dyaw_rad = math.radians(
            dyaw_deg
        )

        linear_distance = math.hypot(
            dx_m,
            dy_m,
        )
        angular_distance = abs(
            dyaw_rad
        )

        if (
            linear_distance < 1e-12
            and angular_distance < 1e-12
        ):
            raise ValueError(
                "dx_mm、dy_mm、dyaw_deg "
                "不能全部为 0"
            )

        linear_duration = (
            linear_distance
            / linear_speed_mps
            if linear_distance > 0
            else 0.0
        )

        angular_duration = (
            angular_distance
            / angular_speed_rps
            if angular_distance > 0
            else 0.0
        )

        duration_seconds = max(
            linear_duration,
            angular_duration,
        )

        if duration_seconds <= 0:
            raise RuntimeError(
                "无法计算有效运动时间"
            )

        if (
            duration_seconds
            > self.max_duration_seconds
        ):
            raise ValueError(
                f"根据请求位移计算出的持续时间为 "
                f"{duration_seconds:.3f} 秒，超过限制 "
                f"{self.max_duration_seconds:.3f} 秒"
            )

        # 使用统一持续时间，使平移和旋转理论上同时完成。
        vx = dx_m / duration_seconds
        vy = dy_m / duration_seconds
        wz = dyaw_rad / duration_seconds

        result = self.move_velocity(
            vx,
            vy,
            wz,
            duration_seconds,
        )

        result.update(
            {
                "mode": "relative",
                "requested_dx_mm": dx_mm,
                "requested_dy_mm": dy_mm,
                "requested_dyaw_deg": (
                    dyaw_deg
                ),
                "linear_speed_limit_mps": (
                    linear_speed_mps
                ),
                "angular_speed_limit_rps": (
                    angular_speed_rps
                ),
            }
        )

        return result

    # ========================================================
    # 常用方向快捷函数
    # ========================================================

    def forward_mm(
        self,
        distance_mm: float,
        *,
        speed_mps: float = 0.03,
    ) -> dict[str, Any]:
        """前进指定毫米。"""
        return self.move_relative(
            dx_mm=abs(
                float(distance_mm)
            ),
            linear_speed_mps=speed_mps,
        )

    def backward_mm(
        self,
        distance_mm: float,
        *,
        speed_mps: float = 0.03,
    ) -> dict[str, Any]:
        """后退指定毫米。"""
        return self.move_relative(
            dx_mm=-abs(
                float(distance_mm)
            ),
            linear_speed_mps=speed_mps,
        )

    def left_mm(
        self,
        distance_mm: float,
        *,
        speed_mps: float = 0.03,
    ) -> dict[str, Any]:
        """向左平移指定毫米。"""
        return self.move_relative(
            dy_mm=abs(
                float(distance_mm)
            ),
            linear_speed_mps=speed_mps,
        )

    def right_mm(
        self,
        distance_mm: float,
        *,
        speed_mps: float = 0.03,
    ) -> dict[str, Any]:
        """向右平移指定毫米。"""
        return self.move_relative(
            dy_mm=-abs(
                float(distance_mm)
            ),
            linear_speed_mps=speed_mps,
        )

    def rotate_degrees(
        self,
        angle_degrees: float,
        *,
        speed_rps: float = 0.15,
    ) -> dict[str, Any]:
        """
        旋转指定角度。

        正数通常为逆时针，负数通常为顺时针。
        """
        return self.move_relative(
            dyaw_deg=angle_degrees,
            angular_speed_rps=speed_rps,
        )


# ============================================================
# 单次函数接口
# ============================================================

def chassis_adjust_once(
    station: TienYi2ProRos2Station,
    *,
    dx_mm: float = 0.0,
    dy_mm: float = 0.0,
    dyaw_deg: float = 0.0,
    linear_speed_mps: float = 0.03,
    angular_speed_rps: float = 0.15,
    dry_run: bool = False,
) -> dict[str, Any]:
    """
    一次性底盘微调函数。

    适合在任务脚本中直接调用。
    """
    controller = ChassisMicroAdjuster(
        station,
        dry_run=dry_run,
    )

    return controller.move_relative(
        dx_mm=dx_mm,
        dy_mm=dy_mm,
        dyaw_deg=dyaw_deg,
        linear_speed_mps=linear_speed_mps,
        angular_speed_rps=angular_speed_rps,
    )


# ============================================================
# 命令行
# ============================================================

def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "TienYi 2.0 Pro 底盘非交互式微调"
        )
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只计算并打印，不发送动作",
    )

    parser.add_argument(
        "--connect-wait",
        type=float,
        default=1.0,
        help="创建 station 后等待的秒数",
    )

    parser.add_argument(
        "--publish-rate",
        type=float,
        default=20.0,
        help="速度命令重复发送频率，默认 20 Hz",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    # --------------------------------------------------------
    # 相对距离模式
    # --------------------------------------------------------
    relative_parser = subparsers.add_parser(
        "relative",
        help="按相对距离和角度微调",
    )

    relative_parser.add_argument(
        "--dx-mm",
        type=float,
        default=0.0,
        help="X 方向位移，单位毫米",
    )

    relative_parser.add_argument(
        "--dy-mm",
        type=float,
        default=0.0,
        help="Y 方向位移，单位毫米",
    )

    relative_parser.add_argument(
        "--dyaw-deg",
        type=float,
        default=0.0,
        help="偏航旋转量，单位度",
    )

    relative_parser.add_argument(
        "--linear-speed",
        type=float,
        default=0.03,
        help="平移速度上限，单位 m/s",
    )

    relative_parser.add_argument(
        "--angular-speed",
        type=float,
        default=0.15,
        help="旋转角速度上限，单位 rad/s",
    )

    # --------------------------------------------------------
    # 直接速度模式
    # --------------------------------------------------------
    velocity_parser = subparsers.add_parser(
        "velocity",
        help="按指定速度运动指定时间",
    )

    velocity_parser.add_argument(
        "--vx",
        type=float,
        required=True,
        help="X 方向速度，单位 m/s",
    )

    velocity_parser.add_argument(
        "--vy",
        type=float,
        required=True,
        help="Y 方向速度，单位 m/s",
    )

    velocity_parser.add_argument(
        "--wz",
        type=float,
        required=True,
        help="偏航角速度，单位 rad/s",
    )

    velocity_parser.add_argument(
        "--duration",
        type=float,
        required=True,
        help="运动持续时间，单位秒",
    )

    # --------------------------------------------------------
    # 停车模式
    # --------------------------------------------------------
    subparsers.add_parser(
        "stop",
        help="立即发送零速度停车",
    )

    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    station = create_station(
        connect_wait_seconds=(
            args.connect_wait
        )
    )

    controller = ChassisMicroAdjuster(
        station,
        dry_run=args.dry_run,
        publish_rate_hz=args.publish_rate,
    )

    try:
        if args.command == "relative":
            controller.move_relative(
                dx_mm=args.dx_mm,
                dy_mm=args.dy_mm,
                dyaw_deg=args.dyaw_deg,
                linear_speed_mps=(
                    args.linear_speed
                ),
                angular_speed_rps=(
                    args.angular_speed
                ),
            )

        elif args.command == "velocity":
            controller.move_velocity(
                vx=args.vx,
                vy=args.vy,
                wz=args.wz,
                duration_seconds=(
                    args.duration
                ),
            )

        elif args.command == "stop":
            controller.stop()
            print("底盘停车命令已发送")

    except KeyboardInterrupt:
        print(
            "\n收到 Ctrl+C，正在停止底盘"
        )

        try:
            controller.stop()
        except Exception as exc:
            print(
                f"停车失败: {exc}"
            )

        raise SystemExit(130)


if __name__ == "__main__":
    main()