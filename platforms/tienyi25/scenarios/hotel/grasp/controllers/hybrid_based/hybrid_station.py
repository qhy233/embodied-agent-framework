#!/usr/bin/env python3
"""Unified hybrid control: MoveIt joints with Direct TCP Actions and Services.

The class owns one Station and supports pose joints, TCP reachability/motion,
robot state and grippers throughout a complete state-machine task. Dry-run is
the CLI default; pass ``--execute`` only after checking printed targets.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import yaml

from xrocs.common.data_type import Joints
from xrocs.core.config_loader import ConfigLoader
from xrocs.entity.station.TienYi2Pro.tienyi2_pro_ros2_station import (
    TienYi2ProRos2Station,
)


ROOT = Path(__file__).resolve().parent
POSES_PATH = ROOT.parent / "rule_based" / "poses" / "poses.yaml"
POSES_DIR = POSES_PATH.parent
DEFAULT_CONFIG_PATH = ROOT / "configuration.toml"
WAIST_FRAME = "waist_yaw_link"
TCP_FRAME = {"left": "left_tcp_link", "right": "right_tcp_link"}
JOINT_CONTROLLER = {
    "left": "jointspace_arm_L_controller",
    "right": "jointspace_arm_R_controller",
}
TCP_CONTROLLER = {
    "left": "endpose_single_arm_qp_L_controller",
    "right": "endpose_single_arm_qp_R_controller",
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
    """Convert pose_replay JSON, ignoring hand fields.

    The third return value is retained for compatibility.  Direct Actions do
    not accept a MoveIt velocity scale, so it is informational only.
    """
    speed = pose.get("speed", {}) or {}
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

    direct_speed = min(arm_speeds) if arm_speeds else None
    if not action and not arms:
        raise ValueError("JSON中没有可执行的head、arm、waist、leg或body位姿")
    return action, arms, direct_speed


def _feedback(feedback_msg: Any) -> None:
    print(f"[Direct feedback] {feedback_msg}", flush=True)


def _result_ok(result: Any) -> tuple[bool, str]:
    """Normalize xrocs bool or ``(success, message)`` results."""
    if isinstance(result, tuple):
        if not result:
            return False, "empty result"
        message = str(result[1]) if len(result) > 1 else repr(result)
        return bool(result[0]), message
    return bool(result), repr(result)


class HybridStation:
    """Direct-compatible API using MoveIt for joints and Direct QP for TCP."""

    def __init__(
        self,
        mode: str = "all",
        speed: float = 0.1,
        acceleration: float = 0.1,
        timeout: float = 60.0,
        config_path: Path | str = DEFAULT_CONFIG_PATH,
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
        # Public compatibility attributes: MoveIt uses these for joint motion;
        # Direct TCP keeps the controller-side QP limits configured below.
        self.speed = float(speed)
        self.acceleration = float(acceleration)
        self.timeout = float(timeout)
        self.config_path = Path(config_path).expanduser().resolve()
        self.station = self._create_station()
        self.robot = None
        self.direct = None
        self.moveit = None
        self._arm_prepared = False
        self._control_backend: str | None = None
        self._active_direct_controller: str | None = None

        if mode in {"all", "pose", "record"}:
            # Match the SDK example: allow ROS handles/services to become ready
            # before obtaining the robot and configuring Direct controllers.
            time.sleep(1.0)
            handles = self.station.get_robot_handle()
            self.robot = handles.get("robot") if isinstance(handles, dict) else None
            if self.robot is None:
                available = sorted(handles) if isinstance(handles, dict) else type(handles).__name__
                raise RuntimeError(f"Station 没有返回 robot 句柄；当前句柄：{available}")
            if mode in {"all", "pose"}:
                self.direct = self.robot.mc.direct_ctrler
                self.moveit = self.robot.mc.moveit_ctrler
                self._configure_direct_controller()

    def _create_station(self) -> TienYi2ProRos2Station:
        if not self.config_path.is_file():
            raise FileNotFoundError(f"Station配置文件不存在：{self.config_path}")
        config = ConfigLoader(self.config_path).get_config()
        # Preserve the complete TOML configuration, including all mc_* arm
        # velocity, acceleration and jerk limits.
        return TienYi2ProRos2Station(
            robot_dict=config.get("robot", {}),
            camera_dict=config.get("camera", {}),
            hand_dict=config.get("hand", {}),
            force_sensor_dict=config.get("force_sensor", {}),
            control_rate_hz=config.get("basic", {}).get("control_rate_hz", 100),
        )

    def _configure_direct_controller(self) -> None:
        """Enable the arm and apply the requested Direct QP constraints."""
        mc = self.robot.mc
        if not mc.enable_arm(timeout_sec=3.0):
            raise RuntimeError("enable_arm() 失败，Direct控制器未初始化")
        self._arm_prepared = True
        for node in ("endpose_single_arm_qp_L_controller", "endpose_single_arm_qp_R_controller"):
            mc.set_param(node_name=node, parameter_name="redundant_degrees_weight", value=0.0, timeout_sec=3.0)
        for node in ("endpose_single_arm_qp_R_controller", "endpose_single_arm_qp_L_controller"):
            mc.set_param(node_name=node, parameter_name="acc_limits", value=[10.5] * 7, timeout_sec=3.0)
        for node in ("endpose_single_arm_qp_L_controller", "endpose_single_arm_qp_R_controller"):
            mc.set_param(node_name=node, parameter_name="dis_err_bound", value=0.5, timeout_sec=3.0)

    def __enter__(self) -> "HybridStation":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        if self.station is not None:
            if self.robot is not None and self._arm_prepared:
                try:
                    self.robot.mc.deactivate_all_controllers(
                        via_http=True, timeout_sec=3.0
                    )
                except Exception as exc:
                    print(f"关闭Direct控制器失败（继续关闭Station）：{exc}", flush=True)
            time.sleep(0.5)
            self.station.shutdown()
            self.station = None

    def get_robot_state(self, timeout: float = 5.0) -> dict:
        if self.mode not in {"all", "pose", "record"}:
            raise RuntimeError("当前模式没有订阅机器人状态")
        deadline = time.monotonic() + timeout
        last_error = None
        while time.monotonic() < deadline:
            try:
                return self.station.get_robot_state()
            except (AssertionError, TypeError) as exc:
                last_error = exc
                time.sleep(0.1)
        raise RuntimeError("等待完整机器人状态超时") from last_error

    def get_end_effector_poses(self, timeout: float = 5.0) -> dict[str, list[float]]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = self.get_robot_state(timeout=timeout)
            arm_pose = state.get("arm_pose", {})
            left, right = arm_pose.get("left"), arm_pose.get("right")
            if left is not None and right is not None and len(left) == len(right) == 7:
                return {
                    "left": [float(value) for value in left],
                    "right": [float(value) for value in right],
                }
            arm_joints = state.get("arm_joints", {})
            left_joints, right_joints = arm_joints.get("left"), arm_joints.get("right")
            if left_joints is not None and right_joints is not None and len(left_joints) == len(right_joints) == 7:
                left_pose = self.robot.pin_kine.get_left_tcp_pose(np.asarray(left_joints, dtype=float))
                right_pose = self.robot.pin_kine.get_right_tcp_pose(np.asarray(right_joints, dtype=float))
                return {
                    "left": [float(v) for v in left_pose.get_xyz_m_xyzw_ndarray()],
                    "right": [float(v) for v in right_pose.get_xyz_m_xyzw_ndarray()],
                }
            time.sleep(0.1)
        raise RuntimeError("等待左右手末端七维位姿超时")

    @staticmethod
    def pose_action(pose: Mapping[str, Any]) -> dict:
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
            action["waist"] = {"position": [waist[31], waist[32]]}
        leg = pose.get("leg_joints")
        if leg:
            leg = {int(k): float(v) for k, v in leg.items()}
            action["leg"] = {"position": [leg[51], leg[52]]}
        if not action:
            raise ValueError("位姿没有完整的头部、手臂、腰部或腿部关节")
        return action

    def _prepare_arm(self) -> None:
        if self._arm_prepared:
            return
        if not self.robot.mc.enable_arm(timeout_sec=3.0):
            raise RuntimeError("enable_arm() 失败，未下发运动指令")
        self._arm_prepared = True

    def _activate(self, controller: str) -> None:
        """Switch from MoveIt when needed, then activate one Direct controller."""
        self._prepare_arm()
        if self._control_backend != "direct":
            if not self.robot.mc.deactivate_all_controllers(
                via_http=True, timeout_sec=3.0
            ):
                raise RuntimeError("切换到Direct前停用控制器失败")
            self._active_direct_controller = None
        if self._active_direct_controller != controller:
            if not self.robot.mc.activate_controllers(
                [controller], via_http=True, timeout_sec=3.0
            ):
                raise RuntimeError(f"激活控制器 {controller} 失败")
            self._active_direct_controller = controller
        self._control_backend = "direct"

    def _move_arms(
        self, arms: Mapping[str, list[float]], speed: float | None = None
    ) -> bool:
        """Execute arm joint targets through MoveIt, never Direct joint Actions."""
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

        if self.moveit is None:
            raise RuntimeError("MoveIt控制器未初始化")
        if not self.robot.mc.deactivate_all_controllers(
            via_http=True, timeout_sec=3.0
        ):
            raise RuntimeError("切换到MoveIt前停用Direct控制器失败")
        self._active_direct_controller = None
        self._control_backend = "moveit"
        self._arm_prepared = False
        if not self.robot.mc.disable_arm(timeout_sec=3.0):
            raise RuntimeError("disable_arm() 失败，未下发MoveIt运动")
        if not self.robot.mc.set_arm_mode(3, timeout_sec=3.0):
            raise RuntimeError("set_arm_mode(3) 失败，未下发MoveIt运动")
        if not self.robot.mc.enable_arm(timeout_sec=3.0):
            raise RuntimeError("enable_arm() 失败，未下发MoveIt运动")
        self._arm_prepared = True
        return bool(
            self.moveit.reach_joints_and_wait(
                motion_mode=motion_mode,
                left_target_joints=left,
                right_target_joints=right,
                vel_scale=self.speed if speed is None else float(speed),
                acc_scale=self.acceleration,
                timeout=self.timeout,
            )
        )

    def check_tcp_reachability(
        self,
        hand: str,
        target: Sequence[float],
        *,
        from_frame: str = WAIST_FRAME,
        offset: Sequence[float] = (0.0, 0.0, 0.0),
        timeout_sec: float = 3.0,
    ) -> bool:
        """Return whether a seven-value TCP target is reachable; never moves it."""
        target_values = self._validate_tcp_args(hand, target, offset, timeout_sec)
        self._activate(TCP_CONTROLLER[hand])
        service = (
            self.direct.srv_check_endpose_single_arm_qp_L_reachability
            if hand == "left"
            else self.direct.srv_check_endpose_single_arm_qp_R_reachability
        )
        # The reference SDK service has no timeout argument.
        result = service(
            from_frame=from_frame,
            to_frame=TCP_FRAME[hand],
            target=target_values,
            offset=[float(value) for value in offset],
        )
        ok, message = _result_ok(result)
        print(f"Direct reachability result ({hand}): {result}", flush=True)
        if not ok:
            print(f"TCP目标不可达（{hand}）：{message}", flush=True)
        return ok

    @staticmethod
    def _validate_tcp_args(
        hand: str,
        target: Sequence[float],
        offset: Sequence[float],
        timeout_sec: float,
    ) -> list[float]:
        if hand not in TCP_FRAME:
            raise ValueError("hand 必须是 left 或 right")
        values = [float(value) for value in target]
        if len(values) != 7:
            raise ValueError(f"TCP target需要7个数，实际{len(values)}个")
        if len(list(offset)) != 3:
            raise ValueError("offset需要3个数")
        if timeout_sec <= 0.0:
            raise ValueError("timeout_sec必须大于0")
        return values

    def move_tcp(
        self,
        hand: str,
        target: Sequence[float],
        *,
        from_frame: str = WAIST_FRAME,
        offset: Sequence[float] = (0.0, 0.0, 0.0),
        timeout_sec: float | None = None,
        check_reachability: bool = True,
    ) -> bool:
        """Move one TCP through a Direct Action after an optional IK check."""
        action_timeout = self.timeout if timeout_sec is None else float(timeout_sec)
        values = self._validate_tcp_args(hand, target, offset, action_timeout)
        if check_reachability and not self.check_tcp_reachability(
            hand, values, from_frame=from_frame, offset=offset
        ):
            return False
        self._activate(TCP_CONTROLLER[hand])
        action = (
            self.direct.act_endpose_single_arm_qp_L_controller
            if hand == "left"
            else self.direct.act_endpose_single_arm_qp_R_controller
        )
        result = action(
            from_frame=from_frame,
            to_frame=TCP_FRAME[hand],
            target=values,
            offset=[float(value) for value in offset],
            feedback_callback=_feedback,
            timeout_sec=action_timeout,
        )
        ok, message = _result_ok(result)
        print(f"Direct TCP result ({hand}): {result}", flush=True)
        if not ok:
            print(f"Direct TCP运动失败（{hand}）：{message}", flush=True)
        return ok

    def move_to_pose(self, pose: Mapping[str, Any], repeat: int = 30) -> None:
        action = self.pose_action(pose)
        arms = action.pop("arm", {}).get("position", {})
        if action:
            for index in range(repeat):
                self.station.execute_action(action)
                if index + 1 < repeat:
                    time.sleep(0.1)
        if arms and not self._move_arms(arms):
            raise RuntimeError("MoveIt机械臂关节运动失败")

    def move_to_json_pose(self, pose: Mapping[str, Any], repeat: int = 30) -> None:
        action, arms, arm_speed = json_pose_action(pose)
        if action:
            for index in range(repeat):
                self.station.execute_action(action)
                if index + 1 < repeat:
                    time.sleep(0.1)
        if arms and not self._move_arms(arms, arm_speed):
            raise RuntimeError("MoveIt机械臂关节运动失败")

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


# Compatibility aliases for code that previously accepted the Direct wrapper.
RuleBasedStation = HybridStation
DirectStation = HybridStation


def add_tcp_arguments(parser: argparse.ArgumentParser, *, execute: bool) -> None:
    parser.add_argument("--hand", choices=("left", "right"), required=True)
    parser.add_argument(
        "--target",
        type=float,
        nargs=7,
        metavar=("X", "Y", "Z", "QX", "QY", "QZ", "QW"),
        required=True,
        help="TCP target in waist_yaw_link: x y z qx qy qz qw",
    )
    parser.add_argument("--speed", type=float, default=0.05)
    parser.add_argument("--acceleration", type=float, default=0.05)
    parser.add_argument("--timeout", type=float, default=60.0)
    if execute:
        parser.add_argument("--execute", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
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
    add_tcp_arguments(commands.add_parser("tcp-check"), execute=False)
    add_tcp_arguments(commands.add_parser("tcp"), execute=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "pose":
        key, pose = load_pose(args.poses_file.expanduser().resolve(), args.name)
        action = HybridStation.pose_action(pose)
        print(f"pose: {pose.get('name', key)} ({key})")
        print_action(action)
        if "arm" in action:
            print("arm execution: MoveIt reach_joints_and_wait()")
        if not args.execute:
            print("dry-run only; add --execute to move the robot")
            return 0
        with HybridStation(
            "pose", args.speed, args.acceleration, args.timeout, args.config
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
        with HybridStation(
            "pose", arm_speed or 0.1, args.acceleration, args.timeout, args.config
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
        with HybridStation("gripper", config_path=args.config) as station:
            station.control_gripper(args.action, args.hand, args.value)
    elif args.command == "ee-pose":
        with HybridStation("record", config_path=args.config) as station:
            poses = station.get_end_effector_poses()
            print("左手:", poses["left"])
            print("右手:", poses["right"])
    elif args.command in {"tcp-check", "tcp"}:
        if not 0.0 < args.speed <= 1.0:
            raise ValueError("--speed 必须在 (0, 1] 范围内")
        if not 0.0 < args.acceleration <= 1.0:
            raise ValueError("--acceleration 必须在 (0, 1] 范围内")
        if args.timeout <= 0.0:
            raise ValueError("--timeout 必须大于 0")
        print(f"hand: {args.hand}")
        print("frame: waist_yaw_link")
        print(f"target [x,y,z,qx,qy,qz,qw]: {args.target}")
        if args.command == "tcp" and not args.execute:
            print("dry-run only; add --execute to move the robot")
            return 0
        with HybridStation(
            "pose", args.speed, args.acceleration, args.timeout, args.config
        ) as station:
            if args.command == "tcp-check":
                return 0 if station.check_tcp_reachability(args.hand, args.target) else 1
            current = station.get_end_effector_poses()[args.hand]
            print(f"Direct current TCP in waist_yaw_link: {current}")
            return 0 if station.move_tcp(args.hand, args.target) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
