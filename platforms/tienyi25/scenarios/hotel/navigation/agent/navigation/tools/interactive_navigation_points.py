#!/usr/bin/env python3
"""遥控机器人到现场位置后，交互式读取 SLAM pose 并记录逻辑场景点。"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, Iterable, Mapping, Optional

try:
    from ..data.motion_log import (
        json_safe,
        map_pose_from_response,
        normalize_degrees,
        validate_point_name,
    )
except ImportError:
    from agent.navigation.data.motion_log import (
        json_safe,
        map_pose_from_response,
        normalize_degrees,
        validate_point_name,
    )


def parse_pose(value: str) -> Dict[str, float]:
    try:
        x, y, yaw = (float(part.strip()) for part in value.split(","))
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("pose 必须为 x,y,yaw_rad") from exc
    if not all(math.isfinite(number) for number in (x, y, yaw)):
        raise argparse.ArgumentTypeError("pose 必须使用有限数值")
    return {"x_m": x, "y_m": y, "yaw_rad": yaw}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scene", nargs="?", type=Path, default=Path("hotel.json"), help="GUI 场景 JSON"
    )
    parser.add_argument("--host", default="127.0.0.1", help="底盘地址")
    parser.add_argument("--port", type=int, default=9090, help="底盘端口")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="备份并清空已有点位/连接，从新的 start_point 开始",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="不连接底盘，使用 --pose 模拟 SLAM pose"
    )
    parser.add_argument(
        "--pose",
        action="append",
        type=parse_pose,
        default=[],
        metavar="X,Y,YAW_RAD",
        help="dry-run 模拟位姿，可重复指定",
    )
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port 必须处于 1～65535")
    if args.pose and not args.dry_run:
        parser.error("--pose 只能与 --dry-run 一起使用")
    return args


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def new_scene() -> Dict[str, Any]:
    return {
        "sceneW": 10,
        "sceneH": 10,
        "originXOffset": 0,
        "obstacles": [],
        "robots": [],
        "connections": [],
        "nextRobotId": 1,
    }


def new_records(scene_path: Path) -> Dict[str, Any]:
    return {
        "kind": "agent.navigation.scene_point_record",
        "scene_file": str(scene_path),
        "origin_slam_pose": None,
        "current_map_response": None,
        "points": {},
        "updated_at": utc_now(),
    }


def sidecar_path(scene_path: Path) -> Path:
    return scene_path.with_name(f"{scene_path.stem}.points.json")


def read_object(path: Path, default: Dict[str, Any]) -> Dict[str, Any]:
    if not path.exists():
        return default
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"JSON 根节点必须为对象：{path}")
    return document


def backup(path: Path) -> Optional[Path]:
    if not path.exists():
        return None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    destination = path.with_name(f"{path.stem}.backup_{stamp}{path.suffix}")
    shutil.copy2(path, destination)
    return destination


def write_json_atomic(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(document, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def save_documents(
    scene_path: Path, scene: Dict[str, Any], records: Dict[str, Any]
) -> None:
    records["updated_at"] = utc_now()
    write_json_atomic(scene_path, scene)
    write_json_atomic(sidecar_path(scene_path), records)


def logical_pose(
    slam_pose: Mapping[str, float], origin: Mapping[str, float]
) -> Dict[str, float]:
    """把 SLAM map pose 变换到以 o 命令所建原点为基准的逻辑坐标系。"""
    dx = float(slam_pose["x_m"]) - float(origin["x_m"])
    dy = float(slam_pose["y_m"]) - float(origin["y_m"])
    yaw0 = float(origin["yaw_rad"])
    return {
        "x_m": math.cos(yaw0) * dx + math.sin(yaw0) * dy,
        "y_m": -math.sin(yaw0) * dx + math.cos(yaw0) * dy,
        "theta_deg": normalize_degrees(
            math.degrees(float(slam_pose["yaw_rad"]) - yaw0)
        ),
    }


def next_id(scene: Dict[str, Any]) -> int:
    used = {int(item["id"]) for item in scene["robots"]}
    candidate = max([0, *used]) + 1
    while candidate in used:
        candidate += 1
    scene["nextRobotId"] = candidate + 1
    return candidate


def node_by_name(scene: Dict[str, Any], name: str) -> Optional[Dict[str, Any]]:
    return next((item for item in scene["robots"] if item["name"] == name), None)


def print_points(scene: Dict[str, Any]) -> None:
    if not scene["robots"]:
        print("尚未记录点位。")
        return
    degree = {item["id"]: 0 for item in scene["robots"]}
    for edge in scene["connections"]:
        degree[edge["fromId"]] += 1
        degree[edge["toId"]] += 1
    print("已记录点位：")
    for item in scene["robots"]:
        print(
            f"  id={item['id']} {item['name']}: x={float(item['x']):.3f} m, "
            f"y={float(item['y']):.3f} m, angle={float(item['angle']):.1f}°, "
            f"边数={degree[item['id']]}"
        )


def print_connections(scene: Dict[str, Any]) -> None:
    names = {item["id"]: item["name"] for item in scene["robots"]}
    if not scene["connections"]:
        print("尚未连接边。")
        return
    print("双向连接：")
    for edge in scene["connections"]:
        print(f"  {names[edge['fromId']]} <-> {names[edge['toId']]}")


def add_connection(scene: Dict[str, Any], first: str, second: str) -> None:
    if first == second:
        raise ValueError("不能连接点位自身")
    node_a = node_by_name(scene, first)
    node_b = node_by_name(scene, second)
    if node_a is None or node_b is None:
        raise ValueError("连接中的点位不存在")
    key = frozenset((node_a["id"], node_b["id"]))
    for edge in scene["connections"]:
        if frozenset((edge["fromId"], edge["toId"])) == key:
            raise ValueError("该连接已经存在")
    scene["connections"].append({"fromId": node_a["id"], "toId": node_b["id"]})


def delete_connection(scene: Dict[str, Any], first: str, second: str) -> None:
    node_a = node_by_name(scene, first)
    node_b = node_by_name(scene, second)
    if node_a is None or node_b is None:
        raise ValueError("连接中的点位不存在")
    key = frozenset((node_a["id"], node_b["id"]))
    before = len(scene["connections"])
    scene["connections"] = [
        edge
        for edge in scene["connections"]
        if frozenset((edge["fromId"], edge["toId"])) != key
    ]
    if len(scene["connections"]) == before:
        raise ValueError("该连接不存在")


def delete_point(scene: Dict[str, Any], records: Dict[str, Any], name: str) -> None:
    node = node_by_name(scene, name)
    if node is None:
        raise ValueError("点位不存在")
    scene["robots"].remove(node)
    scene["connections"] = [
        edge
        for edge in scene["connections"]
        if node["id"] not in (edge["fromId"], edge["toId"])
    ]
    records["points"].pop(name, None)


def ask_yes_no(prompt: str, default: bool) -> bool:
    hint = "Y/n" if default else "y/N"
    while True:
        answer = input(f"{prompt}[{hint}]：").strip().lower()
        if not answer:
            return default
        if answer in {"y", "yes"}:
            return True
        if answer in {"n", "no"}:
            return False
        print("请输入 y 或 n。")


def pose_getter(
    controller: Optional[Any], poses: Iterable[Dict[str, float]]
) -> Any:
    iterator = iter(poses)

    def get_pose() -> Dict[str, float]:
        if controller is not None:
            return map_pose_from_response(controller.get_pose())
        try:
            return dict(next(iterator))
        except StopIteration:
            raw = input("模拟 SLAM pose（x y yaw_rad）：").split()
            if len(raw) != 3:
                raise ValueError("请输入三个数值")
            values = [float(value) for value in raw]
            if not all(math.isfinite(value) for value in values):
                raise ValueError("pose 必须使用有限数值")
            return {"x_m": values[0], "y_m": values[1], "yaw_rad": values[2]}

    return get_pose


def main() -> int:
    args = parse_args()
    scene_path = args.scene.expanduser().resolve()
    records_path = sidecar_path(scene_path)
    try:
        if args.reset:
            for path in (scene_path, records_path):
                destination = backup(path)
                if destination:
                    print(f"已备份：{destination}")
            scene = new_scene()
            records = new_records(scene_path)
        else:
            scene = read_object(scene_path, new_scene())
            records = read_object(records_path, new_records(scene_path))
        if not isinstance(scene.get("robots"), list) or not isinstance(
            scene.get("connections"), list
        ):
            raise ValueError("场景必须包含 robots 和 connections 数组")
        if not isinstance(records.get("points"), dict):
            raise ValueError("pose sidecar 的 points 必须为对象")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"无法读取场景：{exc}")
        return 2

    controller = None
    current_map_response: Optional[Mapping[str, Any]] = None
    if not args.dry_run:
        try:
            try:
                from ..knewbot_chassis_controller_http import (
                    KnewbotChassisController,
                )
            except ImportError:
                from agent.navigation.knewbot_chassis_controller_http import (
                    KnewbotChassisController,
                )
            controller = KnewbotChassisController(
                {"host": args.host, "rest_port": args.port}
            )
            if not controller.is_healthy():
                raise RuntimeError("底盘健康检查失败")
            if not controller.is_localized():
                raise RuntimeError("底盘尚未完成定位")
            current_map_response = controller.get_current_map()
        except Exception as exc:
            if controller is not None:
                controller.close()
            print(f"无法连接已定位底盘：{exc}")
            return 2

    get_pose = pose_getter(controller, args.pose)
    dirty = False
    print(f"场景文件：{scene_path}")
    print(f"原始 pose：{records_path}")
    print("命令：[o]建原点/[p]打点/[c]连边/[d]删边/[x]删点/[l]列表/[v]看 pose/[s]保存/[q]退出")
    if args.dry_run:
        print("当前为 dry-run，不连接或移动底盘。")
    if records.get("origin_slam_pose") is None:
        print("尚未建立逻辑原点：请把机器人放到起点并输入 o。")
    else:
        print("已加载逻辑原点，可以继续打点。")

    try:
        while True:
            command = input("\n请选择 [o/p/c/d/x/l/v/s/q]：").strip().lower()
            try:
                if command == "o":
                    if records.get("origin_slam_pose") is not None and not ask_yes_no(
                        "重建原点会清空全部点位和边，继续？", False
                    ):
                        print("已取消。")
                        continue
                    pose = get_pose()
                    scene = new_scene()
                    records = new_records(scene_path)
                    records["origin_slam_pose"] = dict(pose)
                    records["current_map_response"] = json_safe(current_map_response)
                    scene["robots"].append(
                        {"id": 1, "name": "start_point", "x": 0.0, "y": 0.0, "angle": 0.0}
                    )
                    scene["nextRobotId"] = 2
                    records["points"]["start_point"] = {
                        "slam_pose": dict(pose),
                        "logical_pose": {
                            "x_m": 0.0,
                            "y_m": 0.0,
                            "theta_deg": 0.0,
                        },
                        "recorded_at": utc_now(),
                    }
                    dirty = True
                    print(
                        f"已建立 start_point：SLAM x={pose['x_m']:.3f}, "
                        f"y={pose['y_m']:.3f}, yaw={math.degrees(pose['yaw_rad']):.1f}°"
                    )
                elif command == "p":
                    origin = records.get("origin_slam_pose")
                    if not isinstance(origin, Mapping):
                        print("请先把机器人放到起点并输入 o。")
                        continue
                    name = validate_point_name(input("点位名称：").strip())
                    pose = get_pose()
                    logical = logical_pose(pose, origin)
                    node = node_by_name(scene, name)
                    if node is None:
                        node = {"id": next_id(scene), "name": name}
                        scene["robots"].append(node)
                    elif not ask_yes_no(f"{name} 已存在，覆盖坐标？", False):
                        print("已取消。")
                        continue
                    node.update(
                        {
                            "x": round(logical["x_m"], 6),
                            "y": round(logical["y_m"], 6),
                            "angle": round(logical["theta_deg"], 6),
                        }
                    )
                    records["points"][name] = {
                        "slam_pose": dict(pose),
                        "logical_pose": logical,
                        "recorded_at": utc_now(),
                    }
                    dirty = True
                    print(
                        f"已记录 {name}：逻辑 ({logical['x_m']:.3f}, "
                        f"{logical['y_m']:.3f}, {logical['theta_deg']:.1f}°)"
                    )
                    print("未自动连边；确认两点间可直线通行后使用 c。")
                elif command in {"c", "d"}:
                    first = input("第一个点名：").strip()
                    second = input("第二个点名：").strip()
                    if command == "c":
                        add_connection(scene, first, second)
                        print(f"已添加双向连接：{first} <-> {second}")
                    else:
                        delete_connection(scene, first, second)
                        print(f"已删除双向连接：{first} <-> {second}")
                    dirty = True
                elif command == "x":
                    name = input("要删除的点名：").strip()
                    delete_point(scene, records, name)
                    dirty = True
                    print(f"已删除点位及关联边：{name}")
                elif command == "l":
                    print_points(scene)
                    print_connections(scene)
                elif command == "v":
                    pose = get_pose()
                    print(
                        f"SLAM pose：x={pose['x_m']:.3f} m, y={pose['y_m']:.3f} m, "
                        f"yaw={math.degrees(pose['yaw_rad']):.1f}°"
                    )
                    origin = records.get("origin_slam_pose")
                    if isinstance(origin, Mapping):
                        logical = logical_pose(pose, origin)
                        print(
                            f"逻辑 pose：x={logical['x_m']:.3f} m, "
                            f"y={logical['y_m']:.3f} m, "
                            f"angle={logical['theta_deg']:.1f}°"
                        )
                elif command in {"s", "q"}:
                    save_documents(scene_path, scene, records)
                    dirty = False
                    print(f"已保存场景：{scene_path}")
                    print(f"已保存原始 pose：{records_path}")
                    if command == "q":
                        return 0
                elif command:
                    print("未知命令，请输入 o/p/c/d/x/l/v/s/q。")
            except (ValueError, KeyError, TypeError) as exc:
                print(f"操作失败：{exc}")
    except (EOFError, KeyboardInterrupt):
        print("\n操作中断。")
        if dirty and ask_yes_no("保存当前修改？", True):
            save_documents(scene_path, scene, records)
            print("已保存。")
        return 130
    finally:
        if controller is not None:
            controller.close()


if __name__ == "__main__":
    raise SystemExit(main())
