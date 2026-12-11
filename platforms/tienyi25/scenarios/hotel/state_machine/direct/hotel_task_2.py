#!/usr/bin/env python3
"""使用 Direct 执行机械臂位姿的酒店搬运顺序状态机。

默认仅 dry-run；添加 --execute 后才会真实导航、摆 pose 和控制夹爪。
实机模式在整个状态机中只创建一个 DirectStation，并在退出时统一关闭。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Optional, Sequence


AGENT_ROOT = Path(__file__).resolve().parents[2]
NAV_ROOT = AGENT_ROOT / "navigation"
RULE_BASED_ROOT = AGENT_ROOT / "grasp" / "controllers" / "rule_based"
DIRECT_BASED_ROOT = AGENT_ROOT / "grasp" / "controllers" / "direct_based"
DEFAULT_SCENE = NAV_ROOT / "scenes" / "hotel_task2" / "map.json"

if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))
if str(NAV_ROOT) not in sys.path:
    sys.path.insert(0, str(NAV_ROOT))
if str(RULE_BASED_ROOT) not in sys.path:
    sys.path.insert(0, str(RULE_BASED_ROOT))
if str(DIRECT_BASED_ROOT) not in sys.path:
    sys.path.insert(0, str(DIRECT_BASED_ROOT))

from agent.navigation import NavigationGraph, NavigationGraphError  # noqa: E402
from agent.navigation.data.motion_log import map_pose_from_response  # noqa: E402
from agent.navigation.knewbot_chassis_controller_http import (  # noqa: E402
    KnewbotChassisController,
)
from agent.navigation.scene_adapter import convert_scene  # noqa: E402
from pose_store import PoseStore  # noqa: E402
from direct_station import (  # noqa: E402
    DirectStation,
    json_pose_action,
    load_json_pose,
    print_action,
    resolve_json_pose_path,
)
from state_machine.direct.tcp_utils import wait_for_target
from grasp.grasp_pipeline.direct.raise_current_ee_search_x_direct import (  # noqa: E402
    main as run_raise_search_x_pipeline,
)
from grasp.grasp_pipeline.vlm_direct_hotel.blue_bag_handle_grasp_direct import (  # noqa: E402
    main as run_blue_bag_handle_grasp_pipeline,
)
from grasp.grasp_pipeline.vlm_direct_hotel.yellow_bag_handle_grasp_direct import (  # noqa: E402
    main as run_yellow_bag_handle_grasp_pipeline,
)
from grasp.grasp_pipeline.vlm_direct_hotel.rod_top_grasp_direct import (  # noqa: E402
    main as run_rod_top_grasp_pipeline,
)


GRASP_PIPELINES = {
    "blue_bag_handle": run_blue_bag_handle_grasp_pipeline,
    "yellow_bag_handle": run_yellow_bag_handle_grasp_pipeline,
    "rod_top": run_rod_top_grasp_pipeline,
}

# 当前机器人使用的相机外参编号。更换机器人时只修改这一处。
MACHINE_ID = 36


@dataclass(frozen=True)
class Step:
    kind: str
    value: str = ""
    name: str = ""
    hand: str = ""
    seconds: float = 0.0
    meters: float = 0.0
    speed: Optional[float] = None
    gripper_length_m: Optional[float] = None
    camera: str = ""
    min_points: Optional[int] = None
    max_points: Optional[int] = None
    machine_id: int = MACHINE_ID
    motion_order: str = "yz-x"
    gripper_ratio: Optional[float] = None
    use_delta_align: bool = False
    z_offset_m: float = 0.10
    x_range_m: float = 0.20
    x_step_m: float = 0.02
    x_min: Optional[float] = None
    x_max: Optional[float] = None


TASK: tuple[Step, ...] = (
    Step("json-pose", "task2", name = "all_prepare_low"),
    Step("json-pose", "task2", name = "all_prepare_high"),
    Step("wait", seconds=3.0),
    Step("gripper", "open", hand="both"),
    Step("navigate", "center_1"),
    Step("navigate", "left_water_1"),

    #拿水
    Step("json-pose", "task2", name = "left_put_water_test"),
    Step("wait", seconds=3.0),
    Step("json-pose", "task2", name = "left_catch_water_1"),
    Step("wait", seconds=3.0),

    Step("gripper", "close", hand="left", gripper_ratio=0.7),  
    #Step()
    Step("json-pose", "task2", name = "left_put_water_test"),
    Step("wait", seconds=3.0),
    Step("json-pose", "task2", name = "right_catch_water_1"),
    Step("wait", seconds=7.0),
    Step("json-pose", "task2", name = "right_catch_water_2"),
    Step("wait", seconds=10.0),
    Step("json-pose", "task2", name = "right_catch_water_3"),
    Step("wait", seconds=3.0),
    Step("gripper", "close", hand="right", gripper_ratio=0.7), 
    Step("wait", seconds=3.0),
    Step("json-pose", "task2", name = "right_catch_water_4"),
    #Step()
    Step("navigate", "center_1"),
    Step("json-pose", "task2", name = "all_prepare_low"),
    Step("wait", seconds=7.0),
    Step("json-pose", "task2", name = "all_prepare_high"),
    Step("navigate", "start_point"),

#放水
    Step("navigate", "put_maojin_1"),
    Step("navigate", "put_water_1"),
    Step("navigate", "put_water_2"),
    Step("json-pose", "task2", name = "left_put_water_1"),
    Step("wait", seconds=3.0),
    Step("json-pose", "task2", name = "left_put_water_2"),
    Step("wait", seconds=3.0),
    Step("gripper", "open", hand="left"),
    Step("wait", seconds=3.0),

    Step("json-pose", "task2", name = "left_put_water_1"),
    Step("wait", seconds=3.0),
    Step("json-pose", "task2", name = "all_prepare_high"),
    Step("wait", seconds=3.0),
    Step("json-pose", "task2", name = "right_put_water_1"),
    Step("wait", seconds=7.0),
    Step("json-pose", "task2", name = "right_put_water_2"),
    Step("wait", seconds=7.0),
    Step("gripper", "open", hand="right"),
    Step("wait", seconds=3.0),
    Step("navigate", "put_water_1"),
    Step("wait", seconds=3.0),
    Step("json-pose", "task2", name = "all_prepare_low"),
    Step("wait", seconds=7.0),
    Step("json-pose", "task2", name = "all_prepare_high"),
    Step("wait", seconds=7.0),
    Step("navigate", "prepare_2"),
    Step("navigate", "put_maojin_1"),
    Step("navigate", "start_point"),


#拿拖鞋
    Step("navigate", "start_point"),
    Step("navigate", "center_3"),
    Step("json-pose", "task2", name = "left_catch_tuoxie_high"),
    Step("wait", seconds=3.0),
    Step("navigate", "left_tuoxie"),   
    Step("json-pose", "task2", name = "left_catch_tuoxie_low"),
    Step("wait", seconds=3.0),
    Step("gripper", "close", hand="left"),
    Step("wait", seconds=3.0),
    #这里预期把下一步变成TCP抬升
    Step("json-pose", "task2", name = "left_catch_tuoxie_high"),
    Step("wait", seconds=3.0),    
    Step("navigate", "center_3"),
    Step("json-pose", "task2", name = "all_prepare_high"),
    Step("json-pose", "task2", name = "right_catch_tuoxie_high"),
    Step("wait", seconds=3.0),
    Step("navigate", "left_tuoxie"),   
    Step("json-pose", "task2", name = "right_catch_tuoxie_low"),
    Step("wait", seconds=3.0),
    Step("gripper", "close", hand="right"),
    Step("wait", seconds=3.0),
    Step("json-pose", "task2", name = "right_catch_tuoxie_high"),
    Step("wait", seconds=3.0),
    Step("navigate", "center_3"),
    Step("json-pose", "task2", name = "all_prepare_high"),
    Step("wait", seconds=3.0),
    Step("navigate", "start_point"),

#放拖鞋
    Step("navigate", "put_maojin_1"),
    Step("navigate", "prepare_2"),
    Step("navigate", "put_tuoxie_1"), 
    Step("json-pose", "task2", name = "all_put_tuoxie1"),
    Step("wait", seconds=5.0),
    Step("json-pose", "task2", name = "all_put_tuoxie2"),
    Step("wait", seconds=5.0),
    Step("navigate", "put_tuoxie_2"),
    Step("wait", seconds=3.0),
    Step("gripper", "open", hand="both"),  
    Step("navigate", "put_tuoxie_1"),
    Step("json-pose", "task2", name = "all_prepare_low"),
    Step("wait", seconds=5.0),
    Step("json-pose", "task2", name = "all_prepare_high"),
    Step("wait", seconds=5.0),
    Step("navigate", "prepare_2"),
    Step("navigate", "put_maojin_1"),
    Step("navigate", "start_point"),

#拿毛巾
    Step("navigate", "center_4"),
    Step("json-pose", "task2", name = "left_catch_maojin_high"),
    Step("wait", seconds=3.0),
    Step("navigate", "left_maojin_1"),
    Step("json-pose", "task2", name = "left_catch_maojin_low"),
    Step("wait", seconds=3.0),
    Step("gripper", "close", hand="left"),
    Step("wait", seconds=3.0),
    Step("json-pose", "task2", name = "left_catch_maojin_high"),
    Step("wait", seconds=3.0),
    Step("navigate", "center_4"),
    Step("json-pose", "task2", name = "all_prepare_high"),
    Step("wait", seconds=3.0),
    Step("navigate", "start_point"),


#放毛巾
    Step("navigate", "put_maojin_1"),
    Step("wait", seconds=3.0),
    Step("navigate", "put_maojin_2"),
    Step("json-pose", "task2", name = "left_put_maojin_1"),
    Step("wait", seconds=3.0),
    Step("json-pose", "task2", name = "left_put_maojin_2"),
    Step("wait", seconds=3.0),
    Step("gripper", "open", hand="left"),
    Step("wait", seconds=3.0),
    Step("json-pose", "task2", name = "all_prepare_high"),
    Step("navigate", "put_maojin_1"),
    Step("navigate", "start_point"),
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
        if step.speed is not None and not 0.0 < step.speed <= 1.0:
            raise RuntimeError(f"pose速度必须在(0,1]范围内：{step.speed}")
        if step.kind == "json-pose":
            json_path = resolve_json_pose_path((step.value, step.name))
            if not json_path.is_file():
                raise RuntimeError(f"JSON位姿文件不存在：{json_path}")
            json_pose_action(load_json_pose(json_path))
        elif step.kind == "gripper":
            if step.value not in {"open", "close"}:
                raise RuntimeError(f"不支持的夹爪动作：{step.value}")
            if step.hand not in {"left", "right", "both"}:
                raise RuntimeError(f"不支持的夹爪：{step.hand}")
            if step.gripper_ratio is not None and (
                not math.isfinite(step.gripper_ratio)
                or not 0.0 <= step.gripper_ratio <= 1.0
            ):
                raise RuntimeError(
                    "gripper_ratio 必须在 [0.0, 1.0] 范围内"
                )
        elif step.kind == "wait" and step.seconds < 0:
            raise RuntimeError("等待时间不能为负数")
        elif step.kind == "cartesian":
            if step.value not in {"x", "y", "z"}:
                raise RuntimeError(f"不支持的 Cartesian 轴：{step.value}")
            if step.hand not in {"left", "right"}:
                raise RuntimeError(f"Cartesian 动作必须指定 left/right：{step.hand}")
            if not math.isfinite(step.meters):
                raise RuntimeError("Cartesian 相对位移必须是有限数值")
        elif step.kind == "raise-search-x":
            if step.hand not in {"left", "right"}:
                raise RuntimeError("raise-search-x 必须指定 left/right")
            if not math.isfinite(step.z_offset_m):
                raise RuntimeError("z_offset_m 必须是有限数值")
            if not math.isfinite(step.x_range_m) or step.x_range_m < 0.0:
                raise RuntimeError("x_range_m 必须是非负有限数值")
            if not math.isfinite(step.x_step_m) or step.x_step_m <= 0.0:
                raise RuntimeError("x_step_m 必须是正有限数值")
            if step.x_min is not None and not math.isfinite(step.x_min):
                raise RuntimeError("x_min 必须是有限数值")
            if step.x_max is not None and not math.isfinite(step.x_max):
                raise RuntimeError("x_max 必须是有限数值")
            if step.x_min is not None and step.x_max is not None and step.x_min > step.x_max:
                raise RuntimeError("x_min 不能大于 x_max")
        elif step.kind == "grasp":
            if step.value not in GRASP_PIPELINES:
                raise RuntimeError(f"不支持的视觉抓取：{step.value}")
            if step.value.startswith("task2_"):
                if step.hand:
                    raise RuntimeError(
                        f"Task 2 Pipeline内部固定用手，不应指定hand：{step.value}"
                    )
                if step.use_delta_align and step.value not in {
                    "task2_pick_slippers", "task2_pick_towel"
                }:
                    raise RuntimeError(
                        f"该Task 2 Pipeline不支持delta对齐：{step.value}"
                    )
            elif step.hand not in {"auto", "left", "right"}:
                raise RuntimeError(
                    f"视觉抓取必须指定 auto/left/right：{step.hand}"
                )
            if step.value in {"blue_bag_handle", "yellow_bag_handle", "rod_top"}:
                if step.machine_id <= 0:
                    raise RuntimeError("machine_id 必须是正整数")
                if step.camera not in {"left", "right", "head"}:
                    raise RuntimeError(
                        "VLM视觉抓取必须指定 camera=left/right/head"
                    )
                min_points = 5 if step.min_points is None else step.min_points
                max_points = 10 if step.max_points is None else step.max_points
                if not 1 <= min_points <= max_points <= 10:
                    raise RuntimeError(
                        "VLM候选点必须满足 1 <= min_points <= max_points <= 10"
                    )
            if step.value == "blue_bag_handle" and step.motion_order not in {
                "yz-x", "xy-z"
            }:
                raise RuntimeError(
                    "蓝包抓取 motion_order 必须是 yz-x 或 xy-z"
                )
            if step.gripper_length_m is not None and (
                not math.isfinite(step.gripper_length_m)
                or step.gripper_length_m < 0.0
            ):
                raise RuntimeError(
                    "夹爪长度 gripper_length_m 必须是非负有限数值"
                )
        elif step.kind not in {
            "navigate", "pose", "json-pose", "gripper", "cartesian", "raise-search-x", "grasp", "wait"
        }:
            raise RuntimeError(f"未知状态类型：{step.kind}")


def run_pose(
    name: str,
    execute: bool,
    station: Optional[DirectStation],
    speed: Optional[float] = None,
) -> None:
    pose = PoseStore().get(name)
    action = DirectStation.pose_action(pose)
    print(f"pose: {pose.get('name', name)} ({name})")
    if speed is not None:
        print(f"Direct pose speed: {speed:.3f}")
    print_action(action)
    if execute:
        if station is None:
            raise RuntimeError("实机模式未初始化 DirectStation")
        # Direct Actions do not expose a per-action speed scale.
        station.move_to_pose(pose)


def run_json_pose(
    task: str,
    name: str,
    execute: bool,
    station: Optional[DirectStation],
) -> None:
    json_path = resolve_json_pose_path((task, name))
    pose = load_json_pose(json_path)
    action, arms, arm_speed = json_pose_action(pose)
    display = dict(action)
    if arms:
        display["arm"] = {"position": arms, "configured_speed": arm_speed}
    print(f"json-pose: {json_path}")
    print("ignored fields: left_hand, right_hand")
    print_action(display)
    if execute:
        if station is None:
            raise RuntimeError("实机模式未初始化 DirectStation")
        station.move_to_json_pose(pose)


def run_gripper(
    action: str,
    hand: str,
    execute: bool,
    station: Optional[DirectStation],
    gripper_ratio: Optional[float] = None,
) -> None:
    target = gripper_ratio if gripper_ratio is not None else (
        0.0 if action == "open" else 1.0
    )
    hands = ("left", "right") if hand == "both" else (hand,)
    print(f"gripper: action={action} hand={hand} ratio={target:.2f}")
    print_action(
        {"hand": {"position": {name: [target] for name in hands}}}
    )
    if execute:
        if station is None:
            raise RuntimeError("实机模式未初始化 DirectStation")
        if gripper_ratio is not None:
            station.control_gripper("set", hand, value=gripper_ratio)
        else:
            station.control_gripper(action, hand)


def move_cartesian_relative_direct(
    station: DirectStation,
    hand: str,
    axis: str,
    meters: float,
    *,
    tolerance_m: float = 0.01,
) -> None:
    """Move one TCP axis relative to its measured Direct pose."""
    current = station.get_end_effector_poses()[hand]
    target = [float(value) for value in current]
    target["xyz".index(axis)] += float(meters)
    if not station.move_tcp(hand, target):
        raise RuntimeError(
            f"Direct Cartesian {axis.upper()} {meters:+.3f}m failed"
        )
    wait_for_target(
        station,
        hand,
        target,
        axes="xyz",
        tolerance_m=tolerance_m,
        timeout_s=station.timeout,
    )


def run_grasp(
    target: str,
    hand: str,
    execute: bool,
    station: Optional[DirectStation],
    gripper_length_m: Optional[float] = None,
    camera: str = "",
    min_points: Optional[int] = None,
    max_points: Optional[int] = None,
    machine_id: int = MACHINE_ID,
    use_delta_align: bool = False,
    motion_order: str = "yz-x",
) -> None:
    hand_text = f" hand={hand}" if hand else ""
    print(f"grasp pipeline: target={target}{hand_text}", flush=True)
    if not execute:
        print("dry-run：跳过相机识别和实际抓取", flush=True)
        return
    if station is None:
        raise RuntimeError("实机模式未初始化 DirectStation")
    pipeline = GRASP_PIPELINES[target]
    old_motion_settings = (station.speed, station.acceleration, station.timeout)
    station.speed = 0.03
    station.acceleration = 0.03
    station.timeout = 60.0
    try:
        pipeline_args = ["--execute"]
        if use_delta_align:
            pipeline_args.append("--use-delta-align")
        if hand:
            pipeline_args[0:0] = ["--hand", hand]
        if gripper_length_m is not None:
            pipeline_args.extend(
                ("--gripper-length-m", str(gripper_length_m))
            )
        if target in {"blue_bag_handle", "yellow_bag_handle", "rod_top"}:
            pipeline_args.extend(("--camera", camera, "--machine-id", str(machine_id)))
            if target in {"blue_bag_handle", "yellow_bag_handle"} and min_points is not None:
                pipeline_args.extend(("--min-points", str(min_points)))
            if target in {"blue_bag_handle", "yellow_bag_handle"} and max_points is not None:
                pipeline_args.extend(("--max-points", str(max_points)))
            if target == "blue_bag_handle":
                pipeline_args.extend(("--motion-order", motion_order))
        exit_code = pipeline(
            pipeline_args,
            station=station,
        )
    finally:
        station.speed, station.acceleration, station.timeout = old_motion_settings
    if exit_code != 0:
        raise RuntimeError(
            f"视觉抓取 {target!r} 失败，退出码：{exit_code}"
        )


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
        if step.speed is not None:
            action += f"（Direct速度 {step.speed:.3f}）"
    elif step.kind == "json-pose":
        suffix = "" if step.name.endswith(".json") else ".json"
        action = f"摆 JSON pose：{step.value}/{step.name}{suffix}"
    elif step.kind == "gripper":
        action = f"{step.hand} 夹爪 {step.value}"
        if step.gripper_ratio is not None:
            action += f"（闭合度 {step.gripper_ratio:.0%}）"
    elif step.kind == "cartesian":
        action = (
            f"{step.hand} 手 Cartesian {step.value.upper()}轴 "
            f"{step.meters:+.3f} m"
        )
    elif step.kind == "raise-search-x":
        action = (
            f"{step.hand} 手 Z轴 {step.z_offset_m:+.3f} m，"
            f"搜索可达 X（范围 ±{step.x_range_m:.3f} m，步长 {step.x_step_m:.3f} m）"
        )
    elif step.kind == "grasp":
        action = f"抓取 Pipeline：{step.value}"
        if step.hand:
            action += f"（{step.hand} 手）"
        if step.camera:
            action += f"（{step.camera} 相机）"
        if step.gripper_length_m is not None:
            action += f"（夹爪长度 {step.gripper_length_m:.3f} m）"
    else:
        action = f"等待 {step.seconds:g} 秒"
    return f"[{index}/{total}] {action}"


def run_task(
    graph: NavigationGraph,
    task: Sequence[Step],
    *,
    execute: bool,
    station: Optional[DirectStation] = None,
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
                    correct=True,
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
            run_pose(step.value, execute, station, step.speed)
        elif step.kind == "json-pose":
            run_json_pose(step.value, step.name, execute, station)
        elif step.kind == "gripper":
            run_gripper(
                step.value,
                step.hand,
                execute,
                station,
                step.gripper_ratio,
            )
        elif step.kind == "cartesian":
            if execute:
                if station is None:
                    raise RuntimeError("实机模式未初始化 DirectStation")
                move_cartesian_relative_direct(
                    station,
                    step.hand,
                    step.value,
                    step.meters,
                )
            else:
                print(
                    f"dry-run：跳过实际 Cartesian 运动；"
                    f"{step.hand}手 {step.value.upper()}轴 "
                    f"{step.meters:+.3f} m"
                )
        elif step.kind == "raise-search-x":
            if execute:
                if station is None:
                    raise RuntimeError("实机模式未初始化 DirectStation")
                pipeline_args = [
                    "--hand", step.hand,
                    "--z-offset-m", str(step.z_offset_m),
                    "--x-range-m", str(step.x_range_m),
                    "--x-step-m", str(step.x_step_m),
                    "--execute",
                ]
                if step.x_min is not None:
                    pipeline_args.extend(("--x-min", str(step.x_min)))
                if step.x_max is not None:
                    pipeline_args.extend(("--x-max", str(step.x_max)))
                exit_code = run_raise_search_x_pipeline(
                    pipeline_args,
                    station=station,
                )
                if exit_code != 0:
                    raise RuntimeError(
                        f"Z抬升并搜索X失败，退出码：{exit_code}"
                    )
            else:
                print("dry-run：跳过 Z 抬升和 X 可达搜索", flush=True)
        elif step.kind == "grasp":
            run_grasp(
                step.value,
                step.hand,
                execute,
                station,
                step.gripper_length_m,
                step.camera,
                step.min_points,
                step.max_points,
                step.machine_id,
                step.use_delta_align,
                step.motion_order,
            )
        elif step.kind == "wait":
            if execute:
                time.sleep(step.seconds)
            else:
                print(f"dry-run：跳过实际等待 {step.seconds:g} 秒")


def main() -> int:
    args = parse_args()
    graph: Optional[NavigationGraph] = None
    controller: Optional[Any] = None
    station: Optional[DirectStation] = None
    try:
        graph, controller = create_graph(args)
        preflight(graph, TASK)
        if args.execute:
            # One Station owns the Direct controller and both grippers for the
            # full state-machine run. Individual steps only reuse this object.
            station = DirectStation("all")
        state, node = graph.getState()
        print(f"场景：{args.scene.expanduser().resolve()}")
        print(f"起始状态：{state.value}, node={node.name if node else None}")
        print("导航模式：move_by")
        print("路径压缩：关闭（严格逐边）")
        print(f"线速度：{args.linear_speed:g} m/s")
        print(f"执行模式：{'实机' if args.execute else 'dry-run'}")
        print("机械臂控制：Direct（全状态机复用单个 Station）")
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
