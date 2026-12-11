#!/usr/bin/env python3
"""
TienYi 2.0 Pro — Stage 2: one-shot Cartesian micro adjustment.

Purpose
-------
Move one arm TCP by a relative XYZ displacement. Public inputs are in mm;
internal Pinocchio/Jacobian calculations use metres. There is no input loop.

Recommended import usage
------------------------
    from tienyi2_pro_stage2_micro_adjust import TienYiMicroAdjuster

    adjuster = TienYiMicroAdjuster(
        station,
        arm="left",
    )

    adjuster.move_relative_mm(
        dx_mm=1.0,
        dy_mm=0.0,
        dz_mm=-0.5,
    )

Pass the Stage 1 station object into this class to reuse the same connection.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pinocchio as pin

from xrocs.entity.station.TienYi2Pro.tienyi2_pro_ros2_station import (
    TienYi2ProRos2Station,
)
try:
    from tienyi2_pro_config import load_profile
except Exception:  # pragma: no cover - fallback keeps old standalone behavior.
    load_profile = None


DEFAULT_URDF = str(
    Path(__file__).resolve().parent
    / "tianyi25_urdf.urdf"
)


DEFAULT_CONFIG: dict[str, Any] = {
    "hand": {
        "left": {"enable": False},
        "right": {"enable": False},
    },
    "robot": {
        "enable": True,
        "controller": {
            "sub_robot_state": True,
            "sub_arm_status": True,
            "enable_pin_kine": True,
            "enable_arm_controller": True,
        },
        "arm": {
            "mode": "position",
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
        DEFAULT_CONFIG = load_profile("micro_adjust")
        DEFAULT_URDF = DEFAULT_CONFIG.get(
            "motion",
            {},
        ).get(
            "urdf_path",
            DEFAULT_URDF,
        )
    except Exception as exc:
        warnings.warn(
            "Failed to load tienyi2_pro_config.yaml profile "
            f"'micro_adjust'; using built-in defaults: {exc}",
            RuntimeWarning,
        )

JOINT_NAMES = {
    "left": [
        "shoulder_pitch_l_joint",
        "shoulder_roll_l_joint",
        "shoulder_yaw_l_joint",
        "elbow_pitch_l_joint",
        "elbow_yaw_l_joint",
        "wrist_pitch_l_joint",
        "wrist_roll_l_joint",
    ],
    "right": [
        "shoulder_pitch_r_joint",
        "shoulder_roll_r_joint",
        "shoulder_yaw_r_joint",
        "elbow_pitch_r_joint",
        "elbow_yaw_r_joint",
        "wrist_pitch_r_joint",
        "wrist_roll_r_joint",
    ],
}


EE_FRAMES = {
    "left": "left_tcp_link",
    "right": "right_tcp_link",
}

COORDINATE_FRAMES = ("waist", "tcp")


def create_station(
    config: Mapping[str, Any] | None = None,
    *,
    connect_wait_s: float = 1.0,
) -> TienYi2ProRos2Station:
    """
    单独运行第二阶段时创建 station。

    如果第一阶段已经创建 station，
    建议直接将同一个 station 传给 TienYiMicroAdjuster。
    """
    cfg = dict(config or DEFAULT_CONFIG)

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

    if connect_wait_s > 0:
        time.sleep(connect_wait_s)

    return station


class TienYiMicroAdjuster:
    """基于 6D 阻尼 IK 的单侧机械臂末端 XYZ 相对微调控制器。"""

    def __init__(
        self,
        station: TienYi2ProRos2Station,
        urdf_path: str = DEFAULT_URDF,
        arm: str = "left",
        *,
        dry_run: bool = False,
        damping: float = 0.01,
        gain: float = 0.7,
        max_dq: float = 0.02,
        max_translation_mm: float = 20.0,
        orientation_weight: float = 0.2,
        max_iterations: int = 30,
        position_tolerance_mm: float = 0.2,
        orientation_tolerance_deg: float = 0.2,
        joint_limit_margin_deg: float = 0.5,
    ) -> None:
        if arm not in ("left", "right"):
            raise ValueError("arm 必须为 'left' 或 'right'")
        if damping <= 0:
            raise ValueError("damping 必须大于 0")
        if not 0 < gain <= 1.0:
            raise ValueError("6D 迭代 IK 的 gain 必须在 (0, 1] 范围内")
        if max_dq <= 0:
            raise ValueError("max_dq 必须大于 0")
        if max_translation_mm <= 0:
            raise ValueError("max_translation_mm 必须大于 0")
        if orientation_weight <= 0:
            raise ValueError("orientation_weight 必须大于 0")
        if max_iterations <= 0:
            raise ValueError("max_iterations 必须大于 0")
        if position_tolerance_mm <= 0:
            raise ValueError("position_tolerance_mm 必须大于 0")
        if orientation_tolerance_deg <= 0:
            raise ValueError("orientation_tolerance_deg 必须大于 0")
        if joint_limit_margin_deg < 0:
            raise ValueError("joint_limit_margin_deg 不能小于 0")

        self.station = station
        self.arm = arm
        self.dry_run = dry_run
        self.damping = float(damping)
        self.gain = float(gain)
        self.max_dq = float(max_dq)
        self.max_translation_mm = float(max_translation_mm)
        self.orientation_weight = float(orientation_weight)
        self.max_iterations = int(max_iterations)
        self.position_tolerance_m = float(position_tolerance_mm) / 1000.0
        self.orientation_tolerance_rad = math.radians(
            float(orientation_tolerance_deg)
        )
        self.joint_limit_margin_rad = math.radians(float(joint_limit_margin_deg))

        self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()

        self.joint_ids: list[int] = []
        self.q_indices: list[int] = []
        self.v_indices: list[int] = []

        for joint_name in JOINT_NAMES[arm]:
            joint_id = self.model.getJointId(joint_name)
            if joint_id <= 0:
                raise ValueError(f"URDF 中没有找到关节 {joint_name!r}")

            joint = self.model.joints[joint_id]
            if joint.nq != 1 or joint.nv != 1:
                raise ValueError(
                    f"关节 {joint_name!r} 必须是单自由度，"
                    f"当前 nq={joint.nq}, nv={joint.nv}"
                )

            self.joint_ids.append(joint_id)
            self.q_indices.append(joint.idx_q)
            self.v_indices.append(joint.idx_v)

        ee_name = EE_FRAMES[arm]
        self.ee_id = self.model.getFrameId(ee_name)
        if self.ee_id >= self.model.nframes:
            raise ValueError(f"URDF 中没有找到末端 frame {ee_name!r}")

        lower = np.asarray(self.model.lowerPositionLimit, dtype=float)
        upper = np.asarray(self.model.upperPositionLimit, dtype=float)
        self.arm_lower_limits = lower[self.q_indices].copy()
        self.arm_upper_limits = upper[self.q_indices].copy()
        if not (
            np.isfinite(self.arm_lower_limits).all()
            and np.isfinite(self.arm_upper_limits).all()
            and np.all(self.arm_lower_limits < self.arm_upper_limits)
        ):
            raise ValueError("URDF 中的机械臂关节限位无效")

    def get_state(self) -> dict[str, Any]:
        """读取机器人当前状态。"""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                obs = (
                    self.station.get_robot_state()
                )
        except Exception as exc:
            raise RuntimeError(
                f"读取机器人状态失败: {exc}"
            ) from exc

        if not isinstance(obs, dict):
            raise RuntimeError(
                "机器人状态格式错误"
            )

        if not obs:
            raise RuntimeError(
                "机器人状态为空，请检查连接和订阅"
            )

        return obs

    @staticmethod
    def _arm_joints(
        obs: Mapping[str, Any],
        side: str,
    ) -> np.ndarray:
        """读取一侧机械臂的七个当前关节角。"""
        arm_joints = obs.get(
            "arm_joints",
            {},
        )

        if not isinstance(
            arm_joints,
            Mapping,
        ):
            raise RuntimeError(
                "arm_joints 状态格式错误"
            )

        value = arm_joints.get(side)

        if value is None:
            raise RuntimeError(
                f"缺少 {side} 臂当前关节状态"
            )

        q = np.asarray(
            value,
            dtype=float,
        )

        if q.shape != (7,):
            raise RuntimeError(
                f"{side} 臂关节状态形状错误："
                f"{q.shape}"
            )

        if not np.isfinite(q).all():
            raise RuntimeError(
                f"{side} 臂关节状态包含 "
                "NaN 或 Inf"
            )

        return q

    def get_ee_position(
        self,
        obs: Mapping[str, Any] | None = None,
    ) -> np.ndarray:
        """读取当前控制臂 TCP 的 XYZ 位置，单位米。"""
        state = (
            obs
            if obs is not None
            else self.get_state()
        )

        arm_pose = state.get(
            "arm_pose",
            {},
        )

        if not isinstance(
            arm_pose,
            Mapping,
        ):
            raise RuntimeError(
                "arm_pose 状态格式错误"
            )

        pose_value = arm_pose.get(
            self.arm
        )

        if pose_value is None:
            raise RuntimeError(
                f"缺少 {self.arm} 臂当前 TCP 位姿"
            )

        pose = np.asarray(
            pose_value,
            dtype=float,
        )

        if pose.shape[0] < 3:
            raise RuntimeError(
                f"{self.arm} 臂 TCP 位姿长度不足"
            )

        if not np.isfinite(
            pose[:3]
        ).all():
            raise RuntimeError(
                f"{self.arm} 臂 TCP 位置包含 "
                "NaN 或 Inf"
            )

        return pose[:3].copy()

    def _build_full_configuration(self, q_arm: np.ndarray) -> np.ndarray:
        if q_arm.shape != (7,):
            raise ValueError("q_arm 必须是形状为 (7,) 的数组")

        q_full = pin.neutral(self.model)
        for value, q_index in zip(q_arm, self.q_indices):
            q_full[q_index] = value
        return q_full

    def _frame_kinematics(
        self,
        q_arm: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """返回 TCP 位置、旋转矩阵和 LOCAL_WORLD_ALIGNED 6x7 Jacobian。"""
        q_full = self._build_full_configuration(q_arm)
        pin.computeJointJacobians(self.model, self.data, q_full)
        pin.updateFramePlacements(self.model, self.data)

        placement = self.data.oMf[self.ee_id]
        position = np.asarray(placement.translation, dtype=float).reshape(3).copy()
        rotation = np.asarray(placement.rotation, dtype=float).reshape(3, 3).copy()
        full_jacobian = pin.getFrameJacobian(
            self.model,
            self.data,
            self.ee_id,
            pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
        )
        jacobian = np.asarray(full_jacobian, dtype=float)[:, self.v_indices].copy()
        if jacobian.shape != (6, 7) or not np.isfinite(jacobian).all():
            raise RuntimeError("TCP Jacobian 无效")
        return position, rotation, jacobian

    def compute_jacobian(self, q_arm: np.ndarray) -> np.ndarray:
        """根据当前七个机械臂关节角计算 6x7 TCP Jacobian。"""
        return self._frame_kinematics(q_arm)[2]

    @staticmethod
    def _quaternion_xyzw(rotation: np.ndarray) -> np.ndarray:
        quaternion = pin.Quaternion(rotation)
        quaternion.normalize()
        return np.asarray(quaternion.coeffs(), dtype=float).reshape(4).copy()

    @staticmethod
    def _scale_step_to_bounds(
        q: np.ndarray,
        dq: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> np.ndarray:
        """整体缩放关节步长，使其不越界且不破坏 6D 求解方向。"""
        scale = 1.0
        for index, delta in enumerate(dq):
            if abs(delta) <= 1e-12:
                continue
            room = (
                upper[index] - q[index]
                if delta > 0.0
                else q[index] - lower[index]
            )
            if room < -1e-9:
                raise RuntimeError("当前关节状态已经超出允许范围")
            scale = min(scale, max(0.0, room / abs(delta)))
        return dq * scale

    def _solve_pose_locked_ik(
        self,
        q_current: np.ndarray,
        displacement: np.ndarray,
        *,
        coordinate_frame: str = "waist",
    ) -> dict[str, Any]:
        """求解仅改变 TCP 位置、保持当前 TCP 姿态的关节目标。"""
        if q_current.shape != (7,) or displacement.shape != (3,):
            raise ValueError("IK 输入形状错误")
        if coordinate_frame not in COORDINATE_FRAMES:
            raise ValueError("coordinate_frame 必须为 'waist' 或 'tcp'")

        limit_tolerance = 1e-6
        if np.any(q_current < self.arm_lower_limits - limit_tolerance) or np.any(
            q_current > self.arm_upper_limits + limit_tolerance
        ):
            raise RuntimeError("当前机械臂关节角超出 URDF 限位")

        safe_lower = self.arm_lower_limits + self.joint_limit_margin_rad
        safe_upper = self.arm_upper_limits - self.joint_limit_margin_rad
        # 如果当前关节已经位于安全边界内侧，只允许向限位内部运动。
        safe_lower = np.minimum(safe_lower, q_current)
        safe_upper = np.maximum(safe_upper, q_current)
        command_lower = np.maximum(safe_lower, q_current - self.max_dq)
        command_upper = np.minimum(safe_upper, q_current + self.max_dq)

        current_position, target_rotation, _ = self._frame_kinematics(q_current)
        resolved_displacement = (
            target_rotation @ displacement
            if coordinate_frame == "tcp"
            else displacement.copy()
        )
        target_position = current_position + resolved_displacement
        effective_position_tolerance_m = min(
            self.position_tolerance_m,
            max(float(np.linalg.norm(resolved_displacement)) * 0.1, 1e-6),
        )
        q_solution = q_current.copy()
        converged = False
        iterations = 0
        min_singular_value = math.inf

        for iterations in range(1, self.max_iterations + 1):
            position, rotation, jacobian = self._frame_kinematics(q_solution)
            position_error = target_position - position
            rotation_error = np.asarray(
                pin.log3(target_rotation @ rotation.T),
                dtype=float,
            ).reshape(3)

            if (
                np.linalg.norm(position_error) <= effective_position_tolerance_m
                and np.linalg.norm(rotation_error) <= self.orientation_tolerance_rad
            ):
                converged = True
                break

            weighted_jacobian = jacobian.copy()
            weighted_jacobian[3:, :] *= self.orientation_weight
            weighted_error = np.concatenate(
                [position_error, self.orientation_weight * rotation_error]
            )
            singular_values = np.linalg.svd(
                weighted_jacobian,
                compute_uv=False,
            )
            min_singular_value = min(
                min_singular_value,
                float(singular_values[-1]),
            )
            regularized = (
                weighted_jacobian @ weighted_jacobian.T
                + self.damping**2 * np.eye(6)
            )
            try:
                dq = weighted_jacobian.T @ np.linalg.solve(
                    regularized,
                    self.gain * weighted_error,
                )
            except np.linalg.LinAlgError as exc:
                raise RuntimeError(f"6D Jacobian 逆解失败: {exc}") from exc

            if not np.isfinite(dq).all():
                raise RuntimeError("6D IK 产生了 NaN 或 Inf")
            dq = self._scale_step_to_bounds(
                q_solution,
                dq,
                command_lower,
                command_upper,
            )
            if np.max(np.abs(dq)) <= 1e-10:
                break
            q_solution = q_solution + dq

        achieved_position, achieved_rotation, final_jacobian = self._frame_kinematics(
            q_solution
        )
        final_position_error = target_position - achieved_position
        final_rotation_error = np.asarray(
            pin.log3(target_rotation @ achieved_rotation.T),
            dtype=float,
        ).reshape(3)
        position_error_mm = float(np.linalg.norm(final_position_error) * 1000.0)
        orientation_error_deg = math.degrees(float(np.linalg.norm(final_rotation_error)))
        converged = (
            position_error_mm <= effective_position_tolerance_m * 1000.0
            and orientation_error_deg
            <= math.degrees(self.orientation_tolerance_rad)
        )
        if not converged:
            raise RuntimeError(
                "6D IK 未收敛，拒绝发送动作："
                f"位置残差 {position_error_mm:.3f} mm，"
                f"姿态残差 {orientation_error_deg:.3f} deg；"
                "请减小单次位移，或检查奇异位形/关节限位"
            )

        final_singular_values = np.linalg.svd(
            np.vstack(
                [
                    final_jacobian[:3, :],
                    self.orientation_weight * final_jacobian[3:, :],
                ]
            ),
            compute_uv=False,
        )
        min_singular_value = min(
            min_singular_value,
            float(final_singular_values[-1]),
        )
        return {
            "q_target": q_solution,
            "dq": q_solution - q_current,
            "coordinate_frame": coordinate_frame,
            "requested_displacement_m": displacement.copy(),
            "resolved_displacement_m": resolved_displacement,
            "current_position_m": current_position,
            "target_position_m": target_position,
            "achieved_position_m": achieved_position,
            "target_orientation_xyzw": self._quaternion_xyzw(target_rotation),
            "achieved_orientation_xyzw": self._quaternion_xyzw(achieved_rotation),
            "position_error_mm": position_error_mm,
            "orientation_error_deg": orientation_error_deg,
            "effective_position_tolerance_mm": (
                effective_position_tolerance_m * 1000.0
            ),
            "iterations": iterations,
            "min_singular_value": min_singular_value,
        }

    def build_arm_action(
        self,
        obs: Mapping[str, Any],
        q_target: np.ndarray,
    ) -> dict[str, Any]:
        """
        构建双臂 action。

        当前控制臂使用目标关节角，
        另一侧机械臂保持当前关节角。
        """
        if q_target.shape != (7,):
            raise ValueError(
                "q_target 必须包含 7 个关节值"
            )

        if not np.isfinite(
            q_target
        ).all():
            raise ValueError(
                "q_target 包含 NaN 或 Inf"
            )

        left_cmd = self._arm_joints(
            obs,
            "left",
        ).copy()

        right_cmd = self._arm_joints(
            obs,
            "right",
        ).copy()

        if self.arm == "left":
            left_cmd = q_target.copy()
        else:
            right_cmd = q_target.copy()

        return {
            "arm": {
                "position": {
                    "left": left_cmd.tolist(),
                    "right": right_cmd.tolist(),
                }
            }
        }

    def move_relative_m(
        self,
        dx: float,
        dy: float,
        dz: float,
        *,
        coordinate_frame: str = "waist",
    ) -> dict[str, Any]:
        """
        按米执行一次末端 XYZ 相对位移。

        一般建议外部使用 move_relative_mm。
        """
        displacement = np.asarray(
            [
                dx,
                dy,
                dz,
            ],
            dtype=float,
        )

        if not np.isfinite(
            displacement
        ).all():
            raise ValueError(
                "XYZ 位移包含 NaN 或 Inf"
            )

        norm_mm = float(
            np.linalg.norm(
                displacement
            ) * 1000.0
        )

        if norm_mm <= 1e-8:
            raise ValueError(
                "XYZ 位移不能全部为 0"
            )

        if norm_mm > self.max_translation_mm:
            raise ValueError(
                f"请求位移 {norm_mm:.3f} mm "
                f"超过单次最大位移 "
                f"{self.max_translation_mm:.3f} mm"
            )

        obs = self.get_state()
        q_current = self._arm_joints(obs, self.arm)
        observed_position = self.get_ee_position(obs)
        solution = self._solve_pose_locked_ik(
            q_current,
            displacement,
            coordinate_frame=coordinate_frame,
        )
        q_target = solution["q_target"]
        dq = solution["dq"]
        action = self.build_arm_action(obs, q_target)

        result = {
            "arm": self.arm,
            "solver": "pose_locked_6d_dls",
            "coordinate_frame": solution["coordinate_frame"],
            "current_position_m": observed_position.tolist(),
            "target_position_m": (
                observed_position + solution["resolved_displacement_m"]
            ).tolist(),
            "kinematic_current_position_m": solution[
                "current_position_m"
            ].tolist(),
            "predicted_position_m": solution["achieved_position_m"].tolist(),
            "displacement_mm": (
                solution["requested_displacement_m"] * 1000.0
            ).tolist(),
            "requested_displacement_mm": (
                solution["requested_displacement_m"] * 1000.0
            ).tolist(),
            "resolved_waist_displacement_mm": (
                solution["resolved_displacement_m"] * 1000.0
            ).tolist(),
            "target_orientation_xyzw": solution[
                "target_orientation_xyzw"
            ].tolist(),
            "predicted_orientation_xyzw": solution[
                "achieved_orientation_xyzw"
            ].tolist(),
            "position_error_mm": solution["position_error_mm"],
            "position_tolerance_mm": solution[
                "effective_position_tolerance_mm"
            ],
            "orientation_error_deg": solution["orientation_error_deg"],
            "iterations": solution["iterations"],
            "min_singular_value": solution["min_singular_value"],
            "dq_rad": dq.tolist(),
            "max_abs_dq_rad": float(np.max(np.abs(dq))),
            "target_joints_rad": q_target.tolist(),
            "action": action,
            "sent": not self.dry_run,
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
                "[DRY-RUN] 动作未发送到机器人"
            )
        else:
            self.station.execute_action(
                action
            )

        return result

    def move_relative_mm(
        self,
        dx_mm: float,
        dy_mm: float,
        dz_mm: float,
        *,
        coordinate_frame: str = "waist",
    ) -> dict[str, Any]:
        """
        按毫米执行一次末端相对位移。

        例如：
            move_relative_mm(1.0, 0.0, -0.5)

        表示：
            X +1.0 mm
            Y  0.0 mm
            Z -0.5 mm
        """
        return self.move_relative_m(
            float(dx_mm) / 1000.0,
            float(dy_mm) / 1000.0,
            float(dz_mm) / 1000.0,
            coordinate_frame=coordinate_frame,
        )

    def status(self) -> dict[str, Any]:
        """
        返回当前控制臂关节角和 TCP 位姿，
        不发送任何动作。
        """
        obs = self.get_state()

        arm_pose = obs.get(
            "arm_pose",
            {},
        )

        if not isinstance(
            arm_pose,
            Mapping,
        ):
            raise RuntimeError(
                "arm_pose 状态格式错误"
            )

        pose = arm_pose.get(
            self.arm
        )

        if pose is None:
            raise RuntimeError(
                f"缺少 {self.arm} 臂 TCP 位姿"
            )

        result = {
            "arm": self.arm,
            "joints_rad": self._arm_joints(
                obs,
                self.arm,
            ).tolist(),
            "tcp_pose": np.asarray(
                pose,
                dtype=float,
            ).tolist(),
        }

        print(
            json.dumps(
                result,
                ensure_ascii=False,
                indent=2,
            )
        )

        return result


def micro_adjust_once(
    station: TienYi2ProRos2Station,
    *,
    dx_mm: float,
    dy_mm: float,
    dz_mm: float,
    urdf_path: str = DEFAULT_URDF,
    arm: str = "left",
    coordinate_frame: str = "waist",
    dry_run: bool = False,
    damping: float = 0.01,
    gain: float = 0.7,
    max_dq: float = 0.02,
    max_translation_mm: float = 20.0,
    orientation_weight: float = 0.2,
    max_iterations: int = 30,
    position_tolerance_mm: float = 0.2,
    orientation_tolerance_deg: float = 0.2,
    joint_limit_margin_deg: float = 0.5,
) -> dict[str, Any]:
    """
    函数形式的单次 XYZ 微调接口。

    适合任务流程不希望长期保留控制器对象时使用。
    """
    controller = TienYiMicroAdjuster(
        station,
        urdf_path=urdf_path,
        arm=arm,
        dry_run=dry_run,
        damping=damping,
        gain=gain,
        max_dq=max_dq,
        max_translation_mm=max_translation_mm,
        orientation_weight=orientation_weight,
        max_iterations=max_iterations,
        position_tolerance_mm=position_tolerance_mm,
        orientation_tolerance_deg=orientation_tolerance_deg,
        joint_limit_margin_deg=joint_limit_margin_deg,
    )

    return controller.move_relative_mm(
        dx_mm,
        dy_mm,
        dz_mm,
        coordinate_frame=coordinate_frame,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 2：发送一次非交互式 "
            "XYZ 末端微调"
        )
    )

    parser.add_argument(
        "--dx-mm",
        type=float,
        default=0.0,
        help="X 方向相对位移，单位毫米",
    )

    parser.add_argument(
        "--dy-mm",
        type=float,
        default=0.0,
        help="Y 方向相对位移，单位毫米",
    )

    parser.add_argument(
        "--dz-mm",
        type=float,
        default=0.0,
        help="Z 方向相对位移，单位毫米",
    )

    parser.add_argument(
        "--arm",
        choices=(
            "left",
            "right",
        ),
        default="left",
        help="需要控制的机械臂",
    )

    parser.add_argument(
        "--frame",
        choices=COORDINATE_FRAMES,
        default="waist",
        help="位移参考系：waist=机身坐标，tcp=当前夹爪坐标",
    )

    parser.add_argument(
        "--urdf",
        default=DEFAULT_URDF,
        help="机器人 URDF 文件路径",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只计算和打印，不发送动作",
    )

    parser.add_argument(
        "--info",
        action="store_true",
        help="只打印当前状态，不执行位移",
    )

    parser.add_argument(
        "--damping",
        type=float,
        default=0.01,
        help="阻尼最小二乘参数",
    )

    parser.add_argument(
        "--gain",
        type=float,
        default=0.7,
        help="6D IK 迭代增益，范围 (0, 1]",
    )

    parser.add_argument(
        "--max-dq",
        type=float,
        default=0.02,
        help="单次最大关节增量，单位弧度",
    )

    parser.add_argument(
        "--max-translation-mm",
        type=float,
        default=20.0,
        help="单次允许的最大末端位移，单位毫米",
    )

    parser.add_argument(
        "--orientation-weight",
        type=float,
        default=0.2,
        help="姿态约束权重，单位 m/rad",
    )

    parser.add_argument(
        "--max-iterations",
        type=int,
        default=30,
        help="6D IK 最大迭代次数",
    )

    parser.add_argument(
        "--position-tolerance-mm",
        type=float,
        default=0.2,
        help="位置收敛阈值，单位毫米",
    )

    parser.add_argument(
        "--orientation-tolerance-deg",
        type=float,
        default=0.2,
        help="姿态收敛阈值，单位度",
    )

    parser.add_argument(
        "--joint-limit-margin-deg",
        type=float,
        default=0.5,
        help="URDF 关节限位安全余量，单位度",
    )

    parser.add_argument(
        "--connect-wait",
        type=float,
        default=1.0,
        help="创建 station 后等待的秒数",
    )

    args = parser.parse_args()

    station = create_station(
        connect_wait_s=args.connect_wait
    )

    controller = TienYiMicroAdjuster(
        station,
        urdf_path=args.urdf,
        arm=args.arm,
        dry_run=args.dry_run,
        damping=args.damping,
        gain=args.gain,
        max_dq=args.max_dq,
        max_translation_mm=args.max_translation_mm,
        orientation_weight=args.orientation_weight,
        max_iterations=args.max_iterations,
        position_tolerance_mm=args.position_tolerance_mm,
        orientation_tolerance_deg=args.orientation_tolerance_deg,
        joint_limit_margin_deg=args.joint_limit_margin_deg,
    )

    if args.info:
        controller.status()
        return

    controller.move_relative_mm(
        args.dx_mm,
        args.dy_mm,
        args.dz_mm,
        coordinate_frame=args.frame,
    )


if __name__ == "__main__":
    main()
