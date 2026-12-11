#!/usr/bin/env python3
"""
TienYi 2.0 Pro — 第一阶段：JSON 姿态表粗定位

功能：
1. 从单个 JSON 文件读取机器人目标姿态。
2. 支持左臂、右臂、头部、腰部、腿部、左右手。
3. 支持身体高度 height 和身体俯仰 pitch。
4. JSON 中未出现的部件保持不变。
5. 无 input()、无键盘交互。
6. 可以直接运行，也可以被其他 Python 文件 import。

命令行用法：
    python3 tienyi2_pro_stage1_pose.py pose.json

Python 调用方式：
    from tienyi2_pro_stage1_pose import (
        create_station,
        execute_pose_file,
    )

    station = create_station()
    execute_pose_file(station, "pose.json")
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from xrocs.entity.station.TienYi2Pro.tienyi2_pro_ros2_station import (
    TienYi2ProRos2Station,
)
try:
    from tienyi2_pro_config import load_profile
except Exception:  # pragma: no cover - fallback keeps old standalone behavior.
    load_profile = None


# ============================================================
# 运行配置
# ============================================================

# 改为 True 时，只打印 action，不实际发送。
DRY_RUN = False

# 创建 station 后等待状态订阅初始化的时间。
CONNECT_WAIT_SECONDS = 1.0


# ============================================================
# Station 配置
# ============================================================

DEFAULT_CONFIG: dict[str, Any] = {
    "hand": {
        "left": {
            "enable": True,
            "type": "Robotiq2f85Zmq",
            "hand_ip": "127.0.0.1",
            "hand_set_port": "4252",
            "hand_get_port": "4253",
            "sub_hand_joints": True,
            "speed": 255,
            "force": 255,
        },
        "right": {
            "enable": True,
            "type": "Robotiq2f85Zmq",
            "hand_ip": "127.0.0.1",
            "hand_set_port": "4254",
            "hand_get_port": "4255",
            "sub_hand_joints": True,
            "speed": 255,
            "force": 255,
        },
    },
    "robot": {
        "enable": True,
        "controller": {
            # 状态订阅
            "sub_robot_state": True,
            "sub_head_status": True,
            "sub_arm_status": True,
            "sub_waist_status": True,
            "sub_leg_status": True,
            "enable_pin_kine": True,

            # 执行器
            "enable_head_controller": True,
            "enable_arm_controller": True,
            "enable_waist_controller": True,
            "enable_leg_controller": True,

            # 支持 body.height 和 body.pitch
            "enable_body_pitch_controller": True,

            "enable_chassis_controller": False,
            "enable_direct_motion_controller": False,
            "enable_moveit_motion_controller": False,
        },
        "arm": {
            "mode": "position",
        },
        "waist": {
            "mode": "position",
        },
        "leg": {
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
        DEFAULT_CONFIG = load_profile("pose")
    except Exception as exc:
        warnings.warn(
            f"Failed to load tienyi2_pro_config.yaml profile 'pose'; "
            f"using built-in defaults: {exc}",
            RuntimeWarning,
        )

SUPPORTED_FIELDS = {
    "left_arm",
    "right_arm",
    "head",
    "waist",
    "leg",
    "left_hand",
    "right_hand",
    "height",
    "pitch",
    "speed",
}

MAX_JOINT_SPEED_RAD_S = 0.4
BODY_HEIGHT_MODEL_MIN_M = 0.15
BODY_HEIGHT_MODEL_MAX_M = 0.59
BODY_HEIGHT_SAFE_MIN_M = 0.35
BODY_HEIGHT_MIN_NORMALIZED = round(
    (BODY_HEIGHT_SAFE_MIN_M - BODY_HEIGHT_MODEL_MIN_M)
    / (BODY_HEIGHT_MODEL_MAX_M - BODY_HEIGHT_MODEL_MIN_M),
    3,
)
JOINT_SPEED_MOTOR_IDS = {
    "head": (1, 2, 3),
    "left_arm": (11, 12, 13, 14, 15, 16, 17),
    "right_arm": (21, 22, 23, 24, 25, 26, 27),
    "waist": (31, 32),
    "leg": (51, 52),
}


class PoseCommandError(ValueError):
    """JSON 姿态内容错误。"""


# ============================================================
# 创建 station
# ============================================================

def create_station(
    config: Mapping[str, Any] | None = None,
    *,
    connect_wait_seconds: float = CONNECT_WAIT_SECONDS,
) -> TienYi2ProRos2Station:
    """创建并连接 TienYi 2.0 Pro station。"""
    cfg = config or DEFAULT_CONFIG

    station = TienYi2ProRos2Station(
        robot_dict=cfg.get("robot", {}),
        camera_dict=cfg.get("camera", {}),
        hand_dict=cfg.get("hand", {}),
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
# 状态读取
# ============================================================

def get_robot_state(
    station: TienYi2ProRos2Station,
) -> dict[str, Any]:
    """读取当前机器人状态。"""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            obs = station.get_robot_state()

    except Exception as exc:
        raise RuntimeError(
            f"读取机器人状态失败: {exc}"
        ) from exc

    if not isinstance(obs, dict):
        raise RuntimeError(
            "get_robot_state() 返回值不是字典"
        )

    if not obs:
        raise RuntimeError(
            "机器人状态为空，请检查 station 连接、"
            "ROS2 节点以及状态订阅配置"
        )

    return obs


def get_current_arm_joints(
    obs: Mapping[str, Any],
    side: str,
) -> np.ndarray:
    """读取一侧机械臂当前七个关节角。"""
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
            f"无法读取 {side} 臂当前关节状态"
        )

    joints = np.asarray(
        value,
        dtype=float,
    )

    if joints.shape != (7,):
        raise RuntimeError(
            f"{side} 臂当前关节状态应包含 7 个值，"
            f"当前形状为 {joints.shape}"
        )

    if not np.isfinite(joints).all():
        raise RuntimeError(
            f"{side} 臂当前关节状态包含 NaN 或 Inf"
        )

    return joints.copy()


def get_current_waist_joints(
    obs: Mapping[str, Any],
) -> np.ndarray:
    """读取腰部当前 yaw 和 pitch。"""
    value = obs.get("waist_joints")

    if value is None:
        raise RuntimeError(
            "无法读取当前腰部关节状态"
        )

    joints = np.asarray(
        value,
        dtype=float,
    )

    if joints.shape != (2,):
        raise RuntimeError(
            "waist_joints 应包含两个值："
            "yaw 和 pitch"
        )

    if not np.isfinite(joints).all():
        raise RuntimeError(
            "waist_joints 包含 NaN 或 Inf"
        )

    return joints.copy()


# ============================================================
# JSON 数值检查
# ============================================================

def parse_scalar(
    value: Any,
    *,
    name: str,
) -> float:
    """
    解析单个数值。

    同时接受：
        "height": 0.5

    以及：
        "height": [0.5]
    """
    if isinstance(
        value,
        Sequence,
    ) and not isinstance(
        value,
        (str, bytes),
    ):
        values = list(value)

        if len(values) != 1:
            raise PoseCommandError(
                f"{name} 必须是一个数值，"
                "或只包含一个数值的数组"
            )

        value = values[0]

    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise PoseCommandError(
            f"{name} 必须是数值"
        ) from exc

    if not np.isfinite(result):
        raise PoseCommandError(
            f"{name} 不能是 NaN 或 Inf"
        )

    return result


def parse_vector(
    value: Any,
    *,
    name: str,
    length: int,
) -> np.ndarray:
    """解析固定长度数值数组。"""
    try:
        vector = np.asarray(
            value,
            dtype=float,
        )
    except (TypeError, ValueError) as exc:
        raise PoseCommandError(
            f"{name} 必须是数值数组"
        ) from exc

    if vector.shape != (length,):
        raise PoseCommandError(
            f"{name} 必须正好包含 {length} 个值，"
            f"当前形状为 {vector.shape}"
        )

    if not np.isfinite(vector).all():
        raise PoseCommandError(
            f"{name} 包含 NaN 或 Inf"
        )

    return vector


def parse_waist(
    value: Any,
) -> np.ndarray:
    """
    解析腰部指令。

    不使用 body.height 时支持：
        [yaw]
        [yaw, pitch]

    使用 body.height 时只允许：
        [yaw]

    因为此时腰 pitch 由 body.pitch 控制。
    """
    try:
        vector = np.asarray(
            value,
            dtype=float,
        ).reshape(-1)

    except (TypeError, ValueError) as exc:
        raise PoseCommandError(
            "waist 必须是数值数组"
        ) from exc

    if vector.size not in (1, 2):
        raise PoseCommandError(
            "waist 必须包含 1 个或 2 个值："
            "[yaw] 或 [yaw, pitch]"
        )

    if not np.isfinite(vector).all():
        raise PoseCommandError(
            "waist 包含 NaN 或 Inf"
        )

    return vector


def get_current_hand_joints(
    obs: Mapping[str, Any],
    side: str,
) -> np.ndarray:
    """Read one hand state so an omitted hand can hold its current position."""
    hands = obs.get("hand_joints", {})
    value = hands.get(side) if isinstance(hands, Mapping) else None
    if value is None:
        raise PoseCommandError(
            f"无法读取 {side}_hand 当前状态，不能补齐另一侧夹爪命令"
        )

    try:
        joints = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise PoseCommandError(f"{side}_hand 当前状态不是数值数组") from exc

    if joints.size not in (1, 6):
        raise PoseCommandError(
            f"{side}_hand 当前状态必须包含 1 个或 6 个值"
        )
    if not np.isfinite(joints).all():
        raise PoseCommandError(f"{side}_hand 当前状态包含 NaN 或 Inf")
    return joints.copy()


def parse_hand(
    value: Any,
    *,
    name: str,
) -> np.ndarray:
    """解析一侧手部位置指令。"""
    try:
        vector = np.asarray(
            value,
            dtype=float,
        ).reshape(-1)

    except (TypeError, ValueError) as exc:
        raise PoseCommandError(
            f"{name} 必须是数值数组"
        ) from exc

    if vector.size not in (1, 6):
        raise PoseCommandError(
            f"{name} 必须包含 1 个或 6 个值"
        )

    if not np.isfinite(vector).all():
        raise PoseCommandError(
            f"{name} 包含 NaN 或 Inf"
        )

    return vector


def parse_joint_speeds(
    pose: Mapping[str, Any],
) -> dict[str, list[float]]:
    """Parse optional per-group position speed limits in rad/s."""
    raw_speeds = pose.get("speed")
    if raw_speeds is None:
        return {}
    if not isinstance(raw_speeds, Mapping):
        raise PoseCommandError("speed 必须是对象，单位为 rad/s")

    unknown_groups = set(raw_speeds) - set(JOINT_SPEED_MOTOR_IDS)
    if unknown_groups:
        raise PoseCommandError(
            "speed 中存在不支持的关节组: "
            + ", ".join(sorted(unknown_groups))
        )

    speeds: dict[str, list[float]] = {}
    for group, motor_ids in JOINT_SPEED_MOTOR_IDS.items():
        if group not in raw_speeds:
            continue
        if group not in pose:
            raise PoseCommandError(
                f"speed.{group} 只能与 {group} 目标角度一起使用"
            )
        try:
            vector = np.asarray(raw_speeds[group], dtype=float).reshape(-1)
        except (TypeError, ValueError) as exc:
            raise PoseCommandError(f"speed.{group} 必须是数值或数值数组") from exc

        if vector.size == 1:
            vector = np.repeat(vector, len(motor_ids))
        if vector.size != len(motor_ids):
            raise PoseCommandError(
                f"speed.{group} 必须是 1 个值或 {len(motor_ids)} 个值"
            )
        if not np.isfinite(vector).all():
            raise PoseCommandError(f"speed.{group} 包含 NaN 或 Inf")
        if np.any(vector <= 0.0) or np.any(vector > MAX_JOINT_SPEED_RAD_S):
            raise PoseCommandError(
                f"speed.{group} 必须在 (0, {MAX_JOINT_SPEED_RAD_S}] rad/s 范围内"
            )
        speeds[group] = [float(value) for value in vector]
    return speeds


@contextmanager
def temporary_joint_speeds(
    station: TienYi2ProRos2Station,
    speeds: Mapping[str, list[float]],
):
    """Apply TianYi2Pro motor speeds for one action and restore defaults."""
    if not speeds:
        yield
        return

    robot_handles = station.get_robot_handle()
    robot = robot_handles.get("robot") if isinstance(robot_handles, Mapping) else None
    if robot is None:
        raise PoseCommandError("Station 未返回 TianYi2Pro robot 句柄")

    controller_groups = (
        ("head_ctrler", ("head",)),
        ("arm_ctrler", ("left_arm", "right_arm")),
        ("waist_ctrler", ("waist",)),
        ("leg_ctrler", ("leg",)),
    )
    restore: list[tuple[Any, list[float]]] = []
    try:
        for controller_name, groups in controller_groups:
            selected = [group for group in groups if group in speeds]
            if not selected:
                continue
            controller = getattr(robot, controller_name, None)
            config = getattr(controller, "_motor_config", None)
            if controller is None or config is None:
                raise PoseCommandError(
                    f"TianYi2Pro 控制器 {controller_name} 未启用"
                )

            motor_ids = list(config.names)
            original = [float(value) for value in config.spd]
            updated = original.copy()
            for group in selected:
                for motor_id, speed in zip(JOINT_SPEED_MOTOR_IDS[group], speeds[group]):
                    if motor_id not in motor_ids:
                        raise PoseCommandError(
                            f"电机 ID {motor_id} 不在 {controller_name} 中"
                        )
                    updated[motor_ids.index(motor_id)] = speed
            controller.set_motor_config(spd=updated)
            restore.append((controller, original))
        yield
    finally:
        for controller, original in reversed(restore):
            controller.set_motor_config(spd=original)


# ============================================================
# JSON 加载
# ============================================================

def load_pose_json(
    json_path: str | Path,
) -> dict[str, Any]:
    """
    加载单个姿态 JSON。

    JSON 根节点必须直接是姿态对象，不再支持命名姿态表。
    """
    path = Path(json_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"JSON 文件不存在: {path}"
        )

    try:
        with path.open(
            "r",
            encoding="utf-8",
        ) as file:
            pose = json.load(file)

    except json.JSONDecodeError as exc:
        raise PoseCommandError(
            f"JSON 格式错误: {exc}"
        ) from exc

    if not isinstance(pose, dict):
        raise PoseCommandError(
            "JSON 根节点必须是对象"
        )

    unknown_fields = (
        set(pose.keys())
        - SUPPORTED_FIELDS
    )

    if unknown_fields:
        raise PoseCommandError(
            "JSON 中存在不支持的字段: "
            + ", ".join(
                sorted(unknown_fields)
            )
        )

    if not pose:
        raise PoseCommandError(
            "JSON 姿态文件不能为空"
        )

    parse_joint_speeds(pose)
    return pose


# ============================================================
# 构建机械臂 action
# ============================================================

def add_arm_action(
    action: dict[str, Any],
    obs: Mapping[str, Any],
    pose: Mapping[str, Any],
) -> None:
    """
    添加机械臂指令。

    Station 的 arm.position 需要同时包含左右臂。

    如果 JSON 只提供一侧机械臂，另一侧读取当前关节角，
    保持当前位置，不发送七个 0。
    """
    has_left = "left_arm" in pose
    has_right = "right_arm" in pose

    if not has_left and not has_right:
        return

    if has_left:
        left_command = parse_vector(
            pose["left_arm"],
            name="left_arm",
            length=7,
        )
    else:
        left_command = get_current_arm_joints(
            obs,
            "left",
        )

    if has_right:
        right_command = parse_vector(
            pose["right_arm"],
            name="right_arm",
            length=7,
        )
    else:
        right_command = get_current_arm_joints(
            obs,
            "right",
        )

    action["arm"] = {
        "position": {
            "left": left_command.tolist(),
            "right": right_command.tolist(),
        }
    }


# ============================================================
# 构建 body、腰部和腿部 action
# ============================================================

def add_body_waist_leg_action(
    action: dict[str, Any],
    obs: Mapping[str, Any],
    pose: Mapping[str, Any],
) -> None:
    """
    添加 body、waist 和 leg 指令。

    两种控制模式：

    一、普通腰腿控制
        JSON 中没有 height/pitch：
            waist 可为 [yaw] 或 [yaw, pitch]
            leg 可为 [joint51, joint52]

    二、身体高度控制
        JSON 中包含 height：
            body.height 控制身体高度
            body.pitch 控制身体俯仰
            waist 只允许提供 yaw
            leg 不允许同时提供，因为 height 会同步控制腿部

    pitch 必须与 height 一起使用。
    """
    has_height = "height" in pose
    has_pitch = "pitch" in pose
    has_waist = "waist" in pose
    has_leg = "leg" in pose

    if has_pitch and not has_height:
        raise PoseCommandError(
            "pitch 必须与 height 一起使用。"
            "station 的 body 控制接口需要 height"
        )

    # --------------------------------------------------------
    # body.height / body.pitch 模式
    # --------------------------------------------------------
    if has_height:
        if has_leg:
            raise PoseCommandError(
                "使用 height 时不能同时提供 leg。"
                "height 会自动同步控制腿部"
            )

        current_waist = (
            get_current_waist_joints(obs)
        )

        height = parse_scalar(
            pose["height"],
            name="height",
        )

        if not BODY_HEIGHT_MIN_NORMALIZED <= height <= 1.0:
            raise PoseCommandError(
                f"height 必须在 {BODY_HEIGHT_MIN_NORMALIZED:.3f} 到 1.0 之间"
            )

        # JSON 没有 pitch 时，使用当前腰部 pitch，
        # 避免高度调整时改变当前俯仰。
        if has_pitch:
            pitch = parse_scalar(
                pose["pitch"],
                name="pitch",
            )
        else:
            pitch = float(
                current_waist[1]
            )

        action["body"] = {
            "height": [height],
            "pitch": [pitch],
        }

        # body 模式下 waist 只负责 yaw。
        # JSON 没有 waist 时保持当前 yaw。
        if has_waist:
            waist = parse_waist(
                pose["waist"]
            )

            if waist.size != 1:
                raise PoseCommandError(
                    "使用 height 时，waist 只能包含"
                    "一个 yaw 值。腰部 pitch 请使用 "
                    "JSON 顶层的 pitch 字段"
                )

            yaw = float(waist[0])

        else:
            yaw = float(
                current_waist[0]
            )

        action["waist"] = {
            "position": [yaw]
        }

        return

    # --------------------------------------------------------
    # 普通腰腿模式
    # --------------------------------------------------------
    if has_waist:
        waist_command = parse_waist(
            pose["waist"]
        )

        action["waist"] = {
            "position": (
                waist_command.tolist()
            )
        }

    if has_leg:
        leg_command = parse_vector(
            pose["leg"],
            name="leg",
            length=2,
        )

        action["leg"] = {
            "position": (
                leg_command.tolist()
            )
        }


# ============================================================
# 构建完整 action
# ============================================================

def build_pose_action(
    obs: Mapping[str, Any],
    pose: Mapping[str, Any],
) -> dict[str, Any]:
    """
    根据当前状态和 JSON 姿态构建 action。

    JSON 中没有的部件不会出现在 action 中，
    因而保持当前状态。
    """
    action: dict[str, Any] = {}
    parse_joint_speeds(pose)

    # 双臂
    add_arm_action(
        action,
        obs,
        pose,
    )

    # 头部
    if "head" in pose:
        head_command = parse_vector(
            pose["head"],
            name="head",
            length=3,
        )

        action["head"] = {
            "position": (
                head_command.tolist()
            )
        }

    # body、腰部、腿部
    add_body_waist_leg_action(
        action,
        obs,
        pose,
    )

    # XROCS 会遍历所有已配置夹爪，因此只要控制一侧，就必须补齐另一侧。
    hand_position: dict[str, list[float]] = {}
    if "left_hand" in pose or "right_hand" in pose:
        for side in ("left", "right"):
            field = f"{side}_hand"
            if field in pose:
                command = parse_hand(pose[field], name=field)
            else:
                command = get_current_hand_joints(obs, side)
            hand_position[side] = command.tolist()

        action["hand"] = {
            "position": hand_position
        }

    if not action:
        raise PoseCommandError(
            "JSON 中没有可执行的控制字段"
        )

    return action


# ============================================================
# 执行动作
# ============================================================

def execute_pose(
    station: TienYi2ProRos2Station,
    pose: Mapping[str, Any],
    *,
    dry_run: bool = DRY_RUN,
) -> dict[str, Any]:
    """执行已经加载的 JSON 姿态对象。"""
    obs = get_robot_state(station)

    action = build_pose_action(
        obs,
        pose,
    )
    speeds = parse_joint_speeds(pose)

    print("=" * 60)
    print("Stage 1 pose action")
    print("=" * 60)

    print(
        json.dumps(
            action,
            ensure_ascii=False,
            indent=2,
        )
    )

    if speeds:
        print("Joint speed limits (rad/s):")
        print(json.dumps(speeds, ensure_ascii=False, indent=2))

    if dry_run:
        print(
            "[DRY-RUN] action 未发送到机器人"
        )
    else:
        with temporary_joint_speeds(station, speeds):
            station.execute_action(action)
        print(
            "Stage 1 action 已发送"
        )

    return action


def execute_pose_file(
    station: TienYi2ProRos2Station,
    json_path: str | Path,
    *,
    dry_run: bool = DRY_RUN,
) -> dict[str, Any]:
    """加载并执行一个 JSON 姿态文件。"""
    pose = load_pose_json(
        json_path
    )

    return execute_pose(
        station,
        pose,
        dry_run=dry_run,
    )


# ============================================================
# 主程序
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "TienYi 2.0 Pro 第一阶段："
            "从 JSON 文件发送一次粗定位姿态"
        )
    )

    # 唯一的命令行参数：JSON 文件
    parser.add_argument(
        "json_file",
        help="机器人姿态 JSON 文件路径",
    )

    args = parser.parse_args()

    station = create_station()

    execute_pose_file(
        station,
        args.json_file,
        dry_run=DRY_RUN,
    )


if __name__ == "__main__":
    main()