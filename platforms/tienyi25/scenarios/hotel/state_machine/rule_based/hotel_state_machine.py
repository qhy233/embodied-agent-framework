#!/usr/bin/env python3
"""酒店搬运任务的顺序状态机。

默认仅 dry-run；添加 --execute 后才会真实导航、摆 pose 和控制夹爪。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any, Optional, Sequence


AGENT_ROOT = Path(__file__).resolve().parents[2]
NAV_ROOT = AGENT_ROOT / "navigation"
RULE_BASED_ROOT = AGENT_ROOT / "grasp" / "controllers" / "rule_based"
DEFAULT_SCENE = NAV_ROOT / "scenes" / "hotel" / "scene_hotel.json"

if str(NAV_ROOT) not in sys.path:
    sys.path.insert(0, str(NAV_ROOT))
if str(RULE_BASED_ROOT) not in sys.path:
    sys.path.insert(0, str(RULE_BASED_ROOT))

from agent.navigation import NavigationGraph, NavigationGraphError  # noqa: E402
from agent.navigation.data.motion_log import map_pose_from_response  # noqa: E402
from agent.navigation.knewbot_chassis_controller_http import (  # noqa: E402
    KnewbotChassisController,
)
from agent.navigation.scene_adapter import convert_scene  # noqa: E402
from pose_store import PoseStore  # noqa: E402
from rule_based_station import RuleBasedStation, print_action  # noqa: E402


@dataclass(frozen=True)
class Step:
    kind: str
    value: str = ""
    hand: str = ""
    seconds: float = 0.0


TASK: tuple[Step, ...] = (
    Step("navigate", "prepare_little_case"),
    Step("pose", "big_case"),
    Step("gripper", "open", hand="both"),
    Step("wait", seconds=15.0),
    Step("navigate", "pick_little_case"),
    Step("wait", seconds=3.0),
    Step("gripper", "close", hand="left"),
    Step("wait", seconds=2.0),
    Step("navigate", "case1"),
    Step("navigate", "case2"),
    Step("pose", "put_big_case"),
    Step("wait", seconds=15.0),
    Step("navigate", "case3"),
    Step("wait", seconds=5.0),
    Step("pose", "big_case"),
    Step("gripper", "open", hand="left"),
    Step("wait", seconds=15.0),
    Step("pose", "prepare"),
    Step("wait", seconds=10.0),
    Step("navigate", "prepare_che"),
    Step("pose", "car"),
    Step("wait", seconds=10.0),
    Step("navigate", "che"),
    Step("gripper", "close", hand="left"),
    Step("navigate", "prepare_che"),
    Step("gripper", "open", hand="left"),
    Step("pose", "prepare"),
    Step("wait", seconds=5.0),
    Step("navigate", "pick"),
    Step("wait", seconds=10.0),
    Step("gripper", "close", hand="both"),
    Step("navigate", "room"),
    Step("navigate", "bath_room"),
    Step("navigate", "in1"),
    Step("navigate", "in3"),
    Step("pose", "maojin"),
    Step("navigate", "in4"),
    Step("gripper", "open", hand="left"),
    Step("pose", "prepare"),
    Step("wait", seconds=10.0),
    Step("navigate", "in1"),
    Step("navigate", "water"),
    Step("pose", "water"),
    Step("wait", seconds=10.0),
    Step("gripper", "open", hand="right"),
    Step("pose", "prepare"),
    Step("wait", seconds=5.0),
    Step("navigate", "room"),
    Step("navigate", "pick"),
    Step("gripper", "close", hand="both"),
    Step("navigate", "room"),
    Step("navigate", "prepare_tuoxie"),
    Step("navigate", "prepare_tuoxie1"),
    Step("pose", "tuoxie"),
    Step("wait", seconds=20.0),
    Step("navigate", "tuoxie"),
    Step("gripper", "open", hand="both"),
    Step("wait", seconds=5.0),
    Step("navigate", "prepare_tuoxie"),
    Step("pose", "zero_all"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--initial-node", default="start_point")
    parser.add_argument("--linear-speed", type=float, default=0.2)
    parser.add_argument("--angular-speed", type=float, default=0.0)
    parser.add_argument("--nav-timeout", type=float, default=30.0)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.linear_speed < 0 or args.angular_speed < 0:
        parser.error("速度不能为负数")
    if args.nav_timeout <= 0:
        parser.error("--nav-timeout 必须大于 0")
    return args


def task_nodes(task: Sequence[Step]) -> set[str]:
    return {step.value for step in task if step.kind == "navigate"}


def task_poses(task: Sequence[Step]) -> set[str]:
    return {step.value for step in task if step.kind == "pose"}


def load_pose_names() -> set[str]:
    document = PoseStore().load()
    valid_aliases = {
        alias
        for alias, target in document["aliases"].items()
        if target in document["poses"]
    }
    return set(document["poses"]) | valid_aliases


def preflight(graph: NavigationGraph, task: Sequence[Step]) -> None:
    missing_nodes = sorted(task_nodes(task) - set(graph.nodes))
    if missing_nodes:
        raise RuntimeError(f"场景缺少任务节点：{', '.join(missing_nodes)}")
    missing_poses = sorted(task_poses(task) - load_pose_names())
    if missing_poses:
        raise RuntimeError(f"位姿表缺少 pose：{', '.join(missing_poses)}")
    for step in task:
        if step.kind == "gripper":
            if step.value not in {"open", "close"}:
                raise RuntimeError(f"不支持的夹爪动作：{step.value}")
            if step.hand not in {"left", "right", "both"}:
                raise RuntimeError(f"不支持的夹爪：{step.hand}")
        elif step.kind == "wait" and step.seconds < 0:
            raise RuntimeError("等待时间不能为负数")
        elif step.kind not in {"navigate", "pose", "gripper", "wait"}:
            raise RuntimeError(f"未知状态类型：{step.kind}")


def run_pose(
    name: str, execute: bool, station: Optional[RuleBasedStation]
) -> None:
    pose = PoseStore().get(name)
    action = RuleBasedStation.pose_action(pose)
    print(f"pose: {pose.get('name', name)} ({name})")
    print_action(action)
    if execute:
        if station is None:
            raise RuntimeError("实机模式未初始化 RuleBasedStation")
        station.move_to_pose(pose)


def run_gripper(
    action: str,
    hand: str,
    execute: bool,
    station: Optional[RuleBasedStation],
) -> None:
    target = 0.0 if action == "open" else 1.0
    hands = ("left", "right") if hand == "both" else (hand,)
    print(f"gripper: action={action} hand={hand}")
    print_action(
        {"hand": {"position": {name: [target] for name in hands}}}
    )
    if execute:
        if station is None:
            raise RuntimeError("实机模式未初始化 RuleBasedStation")
        station.control_gripper(action, hand)


def create_graph(args: argparse.Namespace) -> tuple[NavigationGraph, Optional[Any]]:
    controller: Optional[Any] = None
    current_map_response = None
    initial_map_pose = None
    if args.execute:
        controller = KnewbotChassisController({"nav_timeout": args.nav_timeout})
        if not controller.is_healthy():
            controller.close()
            raise RuntimeError("底盘健康检查失败")
        if not controller.is_localized():
            controller.close()
            raise RuntimeError("底盘尚未完成定位")
        current_map_response = controller.get_current_map()
        initial_map_pose = map_pose_from_response(controller.get_pose())

    try:
        route_path, _ = convert_scene(
            args.scene,
            initial_node=args.initial_node,
            current_map_response=current_map_response,
            initial_map_pose=initial_map_pose,
        )
        graph = NavigationGraph(
            route_path,
            controller=controller,
            initial_node=args.initial_node,
            navigation_mode="move_by",
            linear_speed=args.linear_speed,
            angular_speed=args.angular_speed,
            compress_path=False,
        )
        return graph, controller
    except Exception:
        if controller is not None:
            controller.close()
        raise


def describe_step(index: int, total: int, step: Step) -> str:
    if step.kind == "navigate":
        action = f"导航到 {step.value}"
    elif step.kind == "pose":
        action = f"摆 pose：{step.value}"
    elif step.kind == "gripper":
        action = f"{step.hand} 夹爪 {step.value}"
    else:
        action = f"等待 {step.seconds:g} 秒"
    return f"[{index}/{total}] {action}"


def run_task(
    graph: NavigationGraph,
    task: Sequence[Step],
    *,
    execute: bool,
    station: Optional[RuleBasedStation] = None,
) -> None:
    total = len(task)
    _, start_node = graph.getState()
    dry_current = start_node.name if start_node else None
    for index, step in enumerate(task, 1):
        print(f"\n{describe_step(index, total, step)}", flush=True)
        if step.kind == "navigate":
            if execute:
                path = graph.shortestPath(step.value)
            else:
                if dry_current is None:
                    raise RuntimeError("dry-run 当前节点未知")
                with NavigationGraph(
                    graph.route_path,
                    initial_node=dry_current,
                    navigation_mode="move_by",
                    linear_speed=graph.linear_speed,
                    angular_speed=graph.angular_speed,
                    compress_path=False,
                ) as planner:
                    path = planner.shortestPath(step.value)
            print(f"最短路径：{' -> '.join(path)}", flush=True)
            if execute:
                graph.moveTo(
                    step.value,
                    rotate=True,
                    correct=False,
                    align=False,
                )
                state, node = graph.getState()
                print(
                    f"已到达：state={state.value}, "
                    f"node={node.name if node else None}",
                    flush=True,
                )
            else:
                dry_current = step.value
        elif step.kind == "pose":
            run_pose(step.value, execute, station)
        elif step.kind == "gripper":
            run_gripper(step.value, step.hand, execute, station)
        elif step.kind == "wait":
            if execute:
                time.sleep(step.seconds)
            else:
                print(f"dry-run：跳过实际等待 {step.seconds:g} 秒")


def main() -> int:
    args = parse_args()
    graph: Optional[NavigationGraph] = None
    controller: Optional[Any] = None
    station: Optional[RuleBasedStation] = None
    try:
        graph, controller = create_graph(args)
        preflight(graph, TASK)
        if args.execute:
            station = RuleBasedStation("all")
        state, node = graph.getState()
        print(f"场景：{args.scene.expanduser().resolve()}")
        print(f"起始状态：{state.value}, node={node.name if node else None}")
        print("导航模式：move_by")
        print("路径压缩：关闭（严格逐边）")
        print(f"线速度：{args.linear_speed:g} m/s")
        print(f"执行模式：{'实机' if args.execute else 'dry-run'}")
        if not args.execute:
            print("不会移动机器人；添加 --execute 后才执行实机任务。")
        run_task(graph, TASK, execute=args.execute, station=station)
        print("\n任务状态机执行完成。")
        return 0
    except KeyboardInterrupt:
        print("\n任务被操作员中断。", file=sys.stderr)
        return 130
    except (
        NavigationGraphError,
        OSError,
        ValueError,
        RuntimeError,
    ) as exc:
        print(f"\n任务失败，已停止后续状态：{exc}", file=sys.stderr)
        if graph is not None and graph.getLastFailure():
            print(
                json.dumps(
                    graph.getLastFailure(),
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                ),
                file=sys.stderr,
            )
        return 1
    finally:
        if station is not None:
            station.close()
        if graph is not None:
            graph.close()
        if controller is not None:
            controller.close()


if __name__ == "__main__":
    raise SystemExit(main())
