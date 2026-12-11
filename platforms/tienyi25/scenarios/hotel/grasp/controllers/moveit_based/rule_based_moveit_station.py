#!/usr/bin/env python3
"""Rule-based TienYi2Pro control with MoveIt arm-joint execution.

The command-line interface mirrors rule_based/rule_based_station.py. Dry-run
is the default; pass --execute only after checking the printed targets.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml
from sensor_msgs.msg import JointState

from xrocs.common.data_type import Joints
from xrocs.core.config_loader import ConfigLoader
from xrocs.entity.station.TienYi2Pro.tienyi2_pro_ros2_station import (
    TienYi2ProRos2Station,
)
from xrocs.utils.path_manager import path_manager


ROOT = Path(__file__).resolve().parent
POSES_PATH = ROOT.parent / "rule_based" / "poses" / "poses.yaml"
POSES_DIR = POSES_PATH.parent

HAND_CONFIG = {
    "left": {
        "enable": True,
        "type": "Robotiq2f85Zmq",
        "hand_ip": "127.0.0.1",
        "hand_set_port": "4242",
        "hand_get_port": "4243",
        "sub_hand_joints": True,
        "speed": 255,
        "force": 255,
    },
    "right": {
        "enable": True,
        "type": "Robotiq2f85Zmq",
        "hand_ip": "127.0.0.1",
        "hand_set_port": "4244",
        "hand_get_port": "4245",
        "sub_hand_joints": True,
        "speed": 255,
        "force": 255,
    },
}

ARM_JOINT_NAMES = {
    "left": (
        "shoulder_pitch_l_joint",
        "shoulder_roll_l_joint",
        "shoulder_yaw_l_joint",
        "elbow_pitch_l_joint",
        "elbow_yaw_l_joint",
        "wrist_pitch_l_joint",
        "wrist_roll_l_joint",
    ),
    "right": (
        "shoulder_pitch_r_joint",
        "shoulder_roll_r_joint",
        "shoulder_yaw_r_joint",
        "elbow_pitch_r_joint",
        "elbow_yaw_r_joint",
        "wrist_pitch_r_joint",
        "wrist_roll_r_joint",
    ),
}


def load_pose(path: Path, name: str) -> tuple[str, dict[str, Any]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    poses = data.get("poses", {})
    aliases = data.get("aliases", {})
    key = aliases.get(name, name)
    if key not in poses:
        names = sorted(set(poses) | set(aliases))
        raise ValueError(f"未知位姿 {name!r}；可用位姿：{', '.join(names)}")
    return key, dict(poses[key])


def load_json_pose(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"JSON位姿必须是对象：{path}")
    return data


def resolve_json_pose_path(parts: Sequence[str]) -> Path:
    """Resolve either a legacy JSON path or ``task name`` below poses/."""
    if len(parts) == 1:
        return Path(parts[0]).expanduser().resolve()
    if len(parts) != 2:
        raise ValueError("json-pose需要 JSON路径，或 task name 两个参数")

    task, name = parts
    if task not in {"task1", "task2", "task3"}:
        raise ValueError("task必须是 task1、task2 或 task3")
    if Path(name).name != name or name in {".", ".."}:
        raise ValueError("name必须是文件名，不能包含目录")
    filename = name if name.endswith(".json") else f"{name}.json"
    return (POSES_DIR / task / filename).resolve()


def json_pose_action(
    pose: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, list[float]], float | None]:
    """转换pose_replay JSON；忽略hand，并返回MoveIt机械臂速度比例。"""
    speed = pose.get("speed", {})
    if speed is None:
        speed = {}
    if not isinstance(speed, Mapping):
        raise ValueError("JSON speed必须是对象")

    action: dict[str, Any] = {}
    component_specs = {
        "head": ((1, 2, 3), (4.0, 3.0, 4.0)),
        "waist": ((31, 32), (10.0, 10.0)),
        "leg": ((51, 52), (10.0, 10.0)),
    }
    for component, (names, currents) in component_specs.items():
        if component not in pose:
            continue
        positions = [float(value) for value in pose[component]]
        if len(positions) != len(names):
            raise ValueError(
                f"{component}需要{len(names)}个位置值，实际{len(positions)}个"
            )
        component_speed = speed.get(component)
        if component_speed is None:
            action[component] = {"position": positions}
            continue
        speeds = [float(value) for value in component_speed]
        if len(speeds) != len(names) or any(value <= 0.0 for value in speeds):
            raise ValueError(f"{component} speed数量必须匹配且全部大于0")
        action[component] = {
            "position": [
                {"name": name, "pos": pos, "spd": spd, "cur": cur}
                for name, pos, spd, cur in zip(names, positions, speeds, currents)
            ]
        }

    if "height" in pose:
        action["body"] = {"height": float(pose["height"])}
        if "pitch" in pose:
            action["body"]["pitch"] = float(pose["pitch"])

    arms: dict[str, list[float]] = {}
    arm_speeds: list[float] = []
    for side in ("left", "right"):
        key = f"{side}_arm"
        if key not in pose:
            continue
        values = [float(value) for value in pose[key]]
        if len(values) != 7:
            raise ValueError(f"{key}需要7个关节值，实际{len(values)}个")
        arms[side] = values
        if key in speed:
            speeds = [float(value) for value in speed[key]]
            if len(speeds) != 7 or any(not 0.0 < value <= 1.0 for value in speeds):
                raise ValueError(f"{key} speed必须包含7个(0,1]范围内的值")
            arm_speeds.extend(speeds)

    # MoveIt只支持整条轨迹的一个vel_scale；取最小值避免超过任一关节配置。
    moveit_speed = min(arm_speeds) if arm_speeds else None
    if not action and not arms:
        raise ValueError("JSON中没有可执行的head、arm、waist、leg或body位姿")
    return action, arms, moveit_speed


class RuleBasedStation:
    """Compatible rule-based wrapper whose arm joints are executed by MoveIt."""

    def __init__(
        self,
        mode: str = "all",
        speed: float = 0.1,
        acceleration: float = 0.1,
        timeout: float = 60.0,
    ) -> None:
        if mode not in {"all", "pose", "gripper", "record"}:
            raise ValueError("mode 必须是 all、pose、gripper 或 record")
        if not 0.0 < speed <= 1.0:
            raise ValueError("speed 必须在 (0, 1] 范围内")
        if not 0.0 < acceleration <= 1.0:
            raise ValueError("acceleration 必须在 (0, 1] 范围内")
        if timeout <= 0.0:
            raise ValueError("timeout 必须大于 0")

        self.mode = mode
        self.speed = float(speed)
        self.acceleration = float(acceleration)
        self.timeout = float(timeout)
        self.station = self._create_station()
        self.robot = None
        self.moveit = None
        self._joint_positions: dict[str, float] = {}
        self._joint_stamp_ns = -1
        self._joint_subscription = None

        if mode in {"all", "pose", "record"}:
            handles = self.station.get_robot_handle()
            self.robot = handles.get("robot") if isinstance(handles, dict) else None
            if self.robot is None:
                available = sorted(handles) if isinstance(handles, dict) else type(handles).__name__
                raise RuntimeError(f"Station 没有返回 robot 句柄；当前句柄：{available}")
            if mode in {"all", "pose"}:
                self.moveit = self.robot.mc.moveit_ctrler
            self._joint_subscription = self.station.node.create_subscription(
                JointState,
                "/joint_states",
                self._update_joint_states,
                10,
            )
        if mode in {"pose", "record"}:
            time.sleep(1.0)

    def _create_station(self) -> TienYi2ProRos2Station:
        config = ConfigLoader(path_manager.config_toml_path).get_config()
        enable_robot = self.mode in {"all", "pose", "record"}
        enable_motion = self.mode in {"all", "pose"}
        enable_state = self.mode in {"all", "pose", "record"}
        enable_hands = self.mode in {"all", "gripper"}

        robot_config = {
            "enable": enable_robot,
            "controller": {
                "sub_robot_state": enable_state,
                "sub_head_status": enable_state,
                "sub_arm_status": enable_state,
                "sub_waist_status": enable_state,
                "sub_leg_status": enable_state,
                "enable_pin_kine": enable_state,
                "enable_head_controller": enable_motion,
                "enable_arm_controller": False,
                "enable_waist_controller": enable_motion,
                "enable_leg_controller": enable_motion,
                "enable_body_pitch_controller": False,
                "enable_chassis_controller": False,
                "enable_direct_motion_controller": False,
                "enable_moveit_motion_controller": enable_motion,
            },
            "arm": {"mode": "position"},
            "waist": {"mode": "position"},
            "leg": {"mode": "position"},
        }
        return TienYi2ProRos2Station(
            robot_dict=robot_config,
            camera_dict={},
            hand_dict=HAND_CONFIG if enable_hands else {},
            force_sensor_dict={},
            control_rate_hz=config.get("basic", {}).get("control_rate_hz", 100),
        )

    def __enter__(self) -> "RuleBasedStation":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        if self.station is not None:
            time.sleep(0.5)
            self.station.shutdown()
            self.station = None
            self._joint_subscription = None

    def _update_joint_states(self, message: JointState) -> None:
        stamp_ns = int(message.header.stamp.sec) * 1_000_000_000 + int(
            message.header.stamp.nanosec
        )
        if stamp_ns and stamp_ns < self._joint_stamp_ns:
            return
        self._joint_stamp_ns = max(self._joint_stamp_ns, stamp_ns)
        self._joint_positions.update(
            (name, float(position))
            for name, position in zip(message.name, message.position)
        )
        # Deprojector receives the underlying station, so expose the same
        # persistent cache there and avoid another temporary subscription.
        self.station._grasp_joint_positions = self._joint_positions
        self.station._grasp_joint_stamp_ns = self._joint_stamp_ns

    def get_robot_state(self, timeout: float = 5.0) -> dict:
        if self.mode not in {"all", "pose", "record"}:
            raise RuntimeError("当前模式没有订阅机器人状态")
        deadline = time.monotonic() + timeout
        last_error = None
        while time.monotonic() < deadline:
            try:
                return self.station.get_robot_state()
            except (AssertionError, KeyError, TypeError) as exc:
                last_error = exc
                time.sleep(0.1)
        raise RuntimeError("等待完整机器人状态超时") from last_error

    def get_end_effector_poses(
        self, timeout: float = 5.0
    ) -> dict[str, list[float]]:
        """Compute both TCP poses from the persistent /joint_states cache."""
        deadline = time.monotonic() + timeout
        starting_stamp_ns = self._joint_stamp_ns
        while time.monotonic() < deadline:
            latest = dict(self._joint_positions)
            if (
                self._joint_stamp_ns > starting_stamp_ns
                and all(
                    name in latest
                    for names in ARM_JOINT_NAMES.values()
                    for name in names
                )
            ):
                    left_joints = np.asarray(
                        [latest[name] for name in ARM_JOINT_NAMES["left"]],
                        dtype=float,
                    )
                    right_joints = np.asarray(
                        [latest[name] for name in ARM_JOINT_NAMES["right"]],
                        dtype=float,
                    )
                    left_pose = self.robot.pin_kine.get_left_tcp_pose(left_joints)
                    right_pose = self.robot.pin_kine.get_right_tcp_pose(right_joints)
                    return {
                        "left": [
                            float(value)
                            for value in left_pose.get_xyz_m_xyzw_ndarray()
                        ],
                        "right": [
                            float(value)
                            for value in right_pose.get_xyz_m_xyzw_ndarray()
                        ],
                    }
            time.sleep(0.02)
        raise RuntimeError("等待 /joint_states 左右臂关节状态超时")

    @staticmethod
    def pose_action(pose: Mapping[str, Any]) -> dict:
        """Convert a YAML pose to the same display/action shape as the old tool."""
        action: dict[str, Any] = {}
        head = pose.get("head_joints")
        if head:
            head = {int(k): float(v) for k, v in head.items()}
            action["head"] = {"position": [head[1], head[2], head[3]]}

        joints = {int(k): float(v) for k, v in pose.get("joints", {}).items()}
        arms = {}
        if all(joint in joints for joint in range(11, 18)):
            arms["left"] = [joints[joint] for joint in range(11, 18)]
        if all(joint in joints for joint in range(21, 28)):
            arms["right"] = [joints[joint] for joint in range(21, 28)]
        if arms:
            action["arm"] = {"position": arms}

        waist = pose.get("waist_joints")
        if waist:
            waist = {int(k): float(v) for k, v in waist.items()}
            action["waist"] = {"position": 
                               [{"name": 31, "pos": waist[31], "spd": 0.3, "cur": 10.0},
                                {"name": 32, "pos": waist[32], "spd": 0.25, "cur": 10.0}]}
        leg = pose.get("leg_joints")
        if leg:
            leg = {int(k): float(v) for k, v in leg.items()}
            action["leg"] = {"position": [
                {"name": 51, "pos": leg[51], "spd": 0.4, "cur": 10.0},
                {"name": 52, "pos": leg[52], "spd": 0.3, "cur": 10.0}
            ]}
        if not action:
            raise ValueError("位姿没有完整的头部、手臂、腰部或腿部关节")
        return action

    def _prepare_arm(self) -> None:
        """Reconfirm arm enable and MoveIt mode before every joint pose."""
        if not self.robot.mc.disable_arm(timeout_sec=3.0):
            raise RuntimeError("disable_arm() 失败，未下发运动指令")
        if not self.robot.mc.set_arm_mode(3, timeout_sec=3.0):
            raise RuntimeError("set_arm_mode(3) 失败，未下发运动指令")
        if not self.robot.mc.enable_arm(timeout_sec=3.0):
            raise RuntimeError("enable_arm() 失败，未下发运动指令")

    def prepare_arm_for_motion(self, settle_seconds: float = 1.0) -> None:
        """Public arm re-enable hook for pipelines without a prepare pose."""
        if self.mode not in {"all", "pose"} or self.robot is None:
            raise RuntimeError("当前模式不能准备手臂运动")
        self._prepare_arm()
        time.sleep(max(0.0, float(settle_seconds)))
        # Require one fresh joint-state sample before the first MoveIt request.
        self.get_end_effector_poses()

    def _move_arms(
        self,
        arms: Mapping[str, list[float]],
        speed: float | None = None,
    ) -> bool:
        left_values = arms.get("left")
        right_values = arms.get("right")
        left = Joints(left_values, num_of_dofs=7) if left_values else None
        right = Joints(right_values, num_of_dofs=7) if right_values else None
        if left is not None and right is not None:
            motion_mode = "dual_arm"
        elif left is not None:
            motion_mode = "left_arm"
        elif right is not None:
            motion_mode = "right_arm"
        else:
            return True

        self._prepare_arm()
        return bool(
            self.moveit.reach_joints_and_wait(
                motion_mode=motion_mode,
                left_target_joints=left,
                right_target_joints=right,
                vel_scale=self.speed if speed is None else speed,
                acc_scale=self.acceleration,
                timeout=self.timeout,
            )
        )

    def move_to_pose(
        self,
        pose: Mapping[str, Any],
        repeat: int = 30,
        speed: float | None = None,
    ) -> None:
        """Execute non-arm parts first, then execute arm joints through MoveIt."""
        if speed is not None and not 0.0 < speed <= 1.0:
            raise ValueError("speed 必须在 (0, 1] 范围内")
        action = self.pose_action(pose)
        arms = action.pop("arm", {}).get("position", {})

        # This completes before MoveIt is called; the two paths are not concurrent.
        if action:
            for index in range(repeat):
                self.station.execute_action(action)
                if index + 1 < repeat:
                    time.sleep(0.1)

        if arms and not self._move_arms(arms, speed):
            raise RuntimeError("MoveIt 机械臂关节运动失败")

    def move_to_json_pose(self, pose: Mapping[str, Any], repeat: int = 30) -> None:
        """执行pose_replay JSON，保留速度配置并忽略左右hand字段。"""
        action, arms, arm_speed = json_pose_action(pose)
        if action:
            for index in range(repeat):
                self.station.execute_action(action)
                if index + 1 < repeat:
                    time.sleep(0.1)
        if arms and not self._move_arms(arms, arm_speed):
            raise RuntimeError("MoveIt 机械臂关节运动失败")

    def control_gripper(
        self, command: str, hand: str = "right", value: float | None = None
    ) -> None:
        if command == "open":
            target = 0.0
        elif command == "close":
            target = 1.0
        elif command == "set" and value is not None:
            target = float(value)
        else:
            raise ValueError("set 动作必须提供 --value")
        if not 0.0 <= target <= 1.0:
            raise ValueError("夹爪位置必须在 [0.0, 1.0] 范围内")

        hands = ("left", "right") if hand == "both" else (hand,)
        handles = self.station.get_gripper_handle()
        if not isinstance(handles, Mapping):
            raise RuntimeError("Station 没有返回夹爪句柄")
        for name in hands:
            gripper = handles.get(name)
            if gripper is None:
                raise RuntimeError(f"{name}夹爪未初始化")
            gripper.sync_target_joint(target)


def print_action(action: Mapping[str, Any]) -> None:
    print(yaml.safe_dump(dict(action), allow_unicode=True, sort_keys=False).rstrip())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses-file", type=Path, default=POSES_PATH)
    commands = parser.add_subparsers(dest="command", required=True)

    pose = commands.add_parser("pose")
    pose.add_argument("name")
    pose.add_argument("--speed", type=float, default=0.1)
    pose.add_argument("--acceleration", type=float, default=0.1)
    pose.add_argument("--timeout", type=float, default=60.0)
    pose.add_argument("--execute", action="store_true")

    json_pose = commands.add_parser("json-pose")
    json_pose.add_argument(
        "pose_ref",
        nargs="+",
        metavar="POSE",
        help="JSON文件路径，或 poses 下的 TASK NAME（例如 task1 prepare）",
    )
    json_pose.add_argument("--acceleration", type=float, default=0.1)
    json_pose.add_argument("--timeout", type=float, default=60.0)
    json_pose.add_argument("--execute", action="store_true")

    gripper = commands.add_parser("gripper")
    gripper.add_argument("action", choices=("open", "close", "set"))
    gripper.add_argument("--hand", choices=("left", "right", "both"), default="right")
    gripper.add_argument("--value", type=float)
    gripper.add_argument("--execute", action="store_true")

    commands.add_parser("ee-pose")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "pose":
        key, pose = load_pose(args.poses_file.expanduser().resolve(), args.name)
        action = RuleBasedStation.pose_action(pose)
        print(f"pose: {pose.get('name', key)} ({key})")
        print_action(action)
        if "arm" in action:
            print("arm execution: MoveIt reach_joints_and_wait()")
        if not args.execute:
            print("dry-run only; add --execute to move the robot")
            return 0
        with RuleBasedStation(
            "pose", args.speed, args.acceleration, args.timeout
        ) as station:
            station.move_to_pose(pose)

    elif args.command == "json-pose":
        json_path = resolve_json_pose_path(args.pose_ref)
        pose = load_json_pose(json_path)
        action, arms, arm_speed = json_pose_action(pose)
        display = dict(action)
        if arms:
            display["arm"] = {"position": arms, "moveit_speed": arm_speed}
        print(f"json-pose: {json_path}")
        print("ignored fields: left_hand, right_hand")
        print_action(display)
        if not args.execute:
            print("dry-run only; add --execute to move the robot")
            return 0
        station_speed = arm_speed if arm_speed is not None else 0.1
        with RuleBasedStation(
            "pose", station_speed, args.acceleration, args.timeout
        ) as station:
            station.move_to_json_pose(pose)

    elif args.command == "gripper":
        target = 0.0 if args.action == "open" else 1.0
        if args.action == "set":
            if args.value is None:
                raise ValueError("set 动作必须提供 --value")
            target = args.value
        hands = ("left", "right") if args.hand == "both" else (args.hand,)
        print_action({"hand": {"position": {hand: [target] for hand in hands}}})
        if not args.execute:
            print("dry-run only; add --execute to command the gripper")
            return 0
        with RuleBasedStation("gripper") as station:
            station.control_gripper(args.action, args.hand, args.value)

    elif args.command == "ee-pose":
        with RuleBasedStation("record") as station:
            poses = station.get_end_effector_poses()
            print("左手:", poses["left"])
            print("右手:", poses["right"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
