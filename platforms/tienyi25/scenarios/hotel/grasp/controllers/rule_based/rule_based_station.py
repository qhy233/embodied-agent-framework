#!/usr/bin/env python3
"""Simple rule-based control built on TienYi2ProRos2Station.

Dry-run is the default. Add --execute to send a real command.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Mapping

import yaml


ROOT = Path(__file__).resolve().parent
POSES_PATH = ROOT / "poses" / "poses.yaml"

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


class RuleBasedStation:
    """Small wrapper for pose control, gripper control and state reading."""

    def __init__(self, mode: str = "all", speed: float = 0.1) -> None:
        if mode not in {"all", "pose", "gripper", "record"}:
            raise ValueError("mode 必须是 all、pose、gripper 或 record")
        self.mode = mode
        self.speed = float(speed)
        self.station = self._create_station()
        if mode in {"pose", "record"}:
            time.sleep(1.0)

    def _create_station(self):
        try:
            from xrocs.entity.station.TienYi2Pro.tienyi2_pro_ros2_station import (
                TienYi2ProRos2Station,
            )
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "请先执行：\n"
                "source /home/robot/xos/setup.bash\n"
                "source /home/robot/XARM/install/setup.bash\n"
                "source /home/robot/eai/env/bin/activate"
            ) from exc

        enable_robot = self.mode in {"all", "pose", "record"}
        enable_control = self.mode in {"all", "pose"}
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
                "enable_head_controller": enable_control,
                "enable_arm_controller": enable_control,
                "enable_waist_controller": enable_control,
                "enable_leg_controller": enable_control,
                "enable_body_pitch_controller": False,
                "enable_chassis_controller": False,
                "enable_direct_motion_controller": False,
                "enable_moveit_motion_controller": False,
                "arm": {
                    "motor": {
                        "spd": [self.speed] * 14,
                        "cur": [10.0] * 14,
                    }
                },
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
            control_rate_hz=100,
        )

    def __enter__(self) -> "RuleBasedStation":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        if self.station is not None:
            time.sleep(0.1)
            self.station.shutdown()
            self.station = None

    def get_robot_state(self, timeout: float = 5.0) -> dict:
        """Wait for and return one complete robot state."""
        if self.mode not in {"all", "pose", "record"}:
            raise RuntimeError("当前模式没有订阅机器人状态")

        deadline = time.monotonic() + timeout
        last_error = None
        while time.monotonic() < deadline:
            try:
                return self.station.get_robot_state()
            except (AssertionError, TypeError, KeyError) as exc:
                last_error = exc
                time.sleep(0.1)
        raise RuntimeError("等待完整机器人状态超时") from last_error

    def get_end_effector_poses(self) -> dict[str, list[float]]:
        """Return left/right [x, y, z, qx, qy, qz, qw]."""
        arm_pose = self.get_robot_state().get("arm_pose", {})
        result = {}
        for side in ("left", "right"):
            pose = arm_pose.get(side)
            if pose is None or len(pose) != 7:
                raise RuntimeError(f"没有收到{side}手末端七维位姿")
            result[side] = [float(value) for value in pose]
        return result

    @staticmethod
    def pose_action(pose: Mapping[str, Any]) -> dict:
        """Convert one poses.yaml entry into a Station action."""
        action: dict[str, Any] = {}

        head = pose.get("head_joints")
        if head:
            head = {int(k): float(v) for k, v in head.items()}
            action["head"] = {
                "position": [head[1], head[2], head[3]]
            }

        joints = {int(k): float(v) for k, v in pose.get("joints", {}).items()}

        arm = {}
        if all(joint in joints for joint in range(11, 18)):
            arm["left"] = [joints[joint] for joint in range(11, 18)]
        if all(joint in joints for joint in range(21, 28)):
            arm["right"] = [joints[joint] for joint in range(21, 28)]
        if arm:
            action["arm"] = {"position": arm}

        waist = pose.get("waist_joints")
        if waist:
            waist = {int(k): float(v) for k, v in waist.items()}
            action["waist"] = {"position": [waist[31], waist[32]]}

        leg = pose.get("leg_joints")
        if leg:
            leg = {int(k): float(v) for k, v in leg.items()}
            action["leg"] = {"position": [leg[51], leg[52]]}

        if not action:
            raise ValueError("位姿没有完整的头部、手臂、腰部或腿部关节")
        return action

    def _complete_single_arm_action(self, action: dict) -> dict:
        """Fill a missing arm with its current joints so Station gets 14 joints."""
        arms = action.get("arm", {}).get("position", {})
        if len(arms) != 1:
            return action

        state = self.get_robot_state()
        current_arms = state.get("arm_joints", {})
        missing_side = "right" if "left" in arms else "left"
        current = current_arms.get(missing_side)
        if current is None:
            raise RuntimeError(f"没有收到{missing_side}臂当前状态，无法执行单臂位姿")
        arms[missing_side] = [float(value) for value in current]
        return action

    def move_to_pose(self, pose: Mapping[str, Any], repeat: int = 30) -> None:
        """Send a pose action repeatedly at 10 Hz."""
        action = self._complete_single_arm_action(self.pose_action(pose))
        for index in range(repeat):
            self.station.execute_action(action)
            if index + 1 < repeat:
                time.sleep(0.1)

    def control_gripper(
        self, command: str, hand: str = "right", value: float | None = None
    ) -> None:
        """Open, close or set one/both Robotiq grippers."""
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
    pose.add_argument("--execute", action="store_true")

    gripper = commands.add_parser("gripper")
    gripper.add_argument("action", choices=("open", "close", "set"))
    gripper.add_argument("--hand", choices=("left", "right", "both"), default="right")
    gripper.add_argument("--value", type=float)
    gripper.add_argument("--execute", action="store_true")

    commands.add_parser(
        "ee-pose",
        help="读取左右手 [x, y, z, qx, qy, qz, qw]",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        if args.command == "pose":
            from pose_store import PoseStore

            pose = PoseStore(args.poses_file).get(args.name)
            action = RuleBasedStation.pose_action(pose)
            print(f"pose: {pose.get('name', args.name)} ({args.name})")
            print_action(action)
            arms = action.get("arm", {}).get("position", {})
            if len(arms) == 1:
                missing = "right" if "left" in arms else "left"
                print(f"执行时将读取并保持{missing}臂当前位置。")
            if not args.execute:
                print("dry-run only; add --execute to move the robot")
                return 0
            with RuleBasedStation("pose", speed=args.speed) as station:
                station.move_to_pose(pose)

        elif args.command == "gripper":
            target = 0.0 if args.action == "open" else 1.0
            if args.action == "set":
                if args.value is None:
                    raise ValueError("set 动作必须提供 --value")
                target = args.value
            hands = ("left", "right") if args.hand == "both" else (args.hand,)
            action = {"hand": {"position": {hand: [target] for hand in hands}}}
            print(f"gripper: action={args.action} hand={args.hand}")
            print_action(action)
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
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"操作失败：{exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
