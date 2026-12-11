#!/usr/bin/env python3
"""Load, resolve and interactively record rule-based poses."""

from __future__ import annotations

import argparse
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import yaml


ROOT = Path(__file__).resolve().parent
POSES_PATH = ROOT / "poses" / "poses.yaml"
KEY_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")


class PoseStore:
    """Small YAML store for named poses and aliases."""

    def __init__(self, path: Path | str = POSES_PATH) -> None:
        self.path = Path(path).expanduser().resolve()

    def load(self) -> dict:
        data = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
        data.setdefault("poses", {})
        data.setdefault("aliases", {})
        return data

    def get(self, name: str) -> dict:
        data = self.load()
        key = data["aliases"].get(name, name)
        if key not in data["poses"]:
            names = sorted(set(data["poses"]) | set(data["aliases"]))
            raise ValueError(f"未知位姿 {name!r}；可用位姿：{', '.join(names)}")
        return dict(data["poses"][key])

    def save(self, data: Mapping[str, Any]) -> None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = self.path.with_name(
            f"{self.path.stem}.backup_{stamp}{self.path.suffix}"
        )
        shutil.copy2(self.path, backup)
        self.path.write_text(
            yaml.safe_dump(
                dict(data), allow_unicode=True, sort_keys=False
            ),
            encoding="utf-8",
        )
        print(f"旧位姿表备份：{backup}")
        print(f"已保存：{self.path}")

    @staticmethod
    def parse_parts(text: str) -> tuple[str, ...]:
        parts = tuple(
            part.strip().lower()
            for part in text.replace("+", ",").split(",")
            if part.strip()
        )
        allowed = {"head", "left", "right", "both", "waist", "leg", "all"}
        if not parts or any(part not in allowed for part in parts):
            raise ValueError("部位可选 head/left/right/both/waist/leg/all")
        if "all" in parts:
            return ("head", "both", "waist", "leg")
        return parts

    @staticmethod
    def pose_from_state(state: Mapping[str, Any], parts: tuple[str, ...]) -> dict:
        pose: dict[str, Any] = {}

        if "head" in parts:
            head = state.get("head_joints")
            if head is None:
                raise RuntimeError("没有收到头部状态")
            pose["head_joints"] = {
                joint: float(value) for joint, value in zip((1, 2, 3), head)
            }

        arm_joints = state.get("arm_joints", {})

        if "left" in parts or "both" in parts:
            left = arm_joints.get("left")
            if left is None:
                raise RuntimeError("没有收到左臂状态")
            pose.setdefault("joints", {}).update(
                {joint: float(value) for joint, value in zip(range(11, 18), left)}
            )

        if "right" in parts or "both" in parts:
            right = arm_joints.get("right")
            if right is None:
                raise RuntimeError("没有收到右臂状态")
            pose.setdefault("joints", {}).update(
                {joint: float(value) for joint, value in zip(range(21, 28), right)}
            )

        if "waist" in parts:
            waist = state.get("waist_joints")
            if waist is None:
                raise RuntimeError("没有收到腰部状态")
            pose["waist_joints"] = {
                joint: float(value) for joint, value in zip((31, 32), waist)
            }

        if "leg" in parts:
            leg = state.get("leg_joints")
            if leg is None:
                raise RuntimeError("没有收到腿部状态")
            pose["leg_joints"] = {
                joint: float(value) for joint, value in zip((51, 52), leg)
            }

        arm_parts = set(parts) & {"left", "right", "both"}
        if "both" in arm_parts or arm_parts == {"left", "right"}:
            pose["arm"] = "both"
        elif arm_parts:
            pose["arm"] = next(iter(arm_parts))
        return pose

    def list_poses(self, data: Mapping[str, Any]) -> None:
        print("已有位姿：")
        for key, pose in data["poses"].items():
            print(f"  {key}: {pose.get('name', key)}")

    def record(self, station: Any, default_parts: str | None = None) -> int:
        """Record poses using RuleBasedStation.get_robot_state()."""
        data = self.load()
        changed = False
        print(f"位姿表：{self.path}")
        print("只读取机器人状态，不发送运动命令。")
        print("命令：p记录，l查看，s保存，q保存退出")

        while True:
            try:
                command = input("\n请选择 [p/l/s/q]：").strip().lower()
                if command == "p":
                    parts = self.parse_parts(
                        default_parts
                        or input(
                            "部位 [head/left/right/both/waist/leg/all]："
                        )
                    )
                    key = input("英文 key：").strip()
                    if not KEY_PATTERN.fullmatch(key):
                        print("key 只能使用小写字母、数字和下划线。")
                        continue
                    name = input("显示名称：").strip() or key
                    if key in data["poses"]:
                        if input(f"{key} 已存在，覆盖？[y/N]：").lower() != "y":
                            continue

                    state = station.get_robot_state()
                    pose = self.pose_from_state(state, parts)
                    pose["name"] = name
                    pose["description"] = f"由机器人状态记录：{key}"
                    data["poses"][key] = pose
                    data["aliases"][key] = key
                    data["aliases"][name] = key
                    changed = True
                    print(f"已暂存：{key} ({name})")

                elif command == "l":
                    self.list_poses(data)
                elif command in {"s", "q"}:
                    if changed:
                        self.save(data)
                        changed = False
                    else:
                        print("没有未保存修改。")
                    if command == "q":
                        return 0
                else:
                    print("请输入 p、l、s 或 q。")
            except (ValueError, RuntimeError) as exc:
                print(f"操作失败：{exc}")
            except (EOFError, KeyboardInterrupt):
                print("\n已中断；未保存的修改不会写入文件。")
                return 130


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("record",))
    parser.add_argument("--poses-file", type=Path, default=POSES_PATH)
    parser.add_argument("--parts")
    args = parser.parse_args()

    try:
        from rule_based_station import RuleBasedStation

        store = PoseStore(args.poses_file)
        with RuleBasedStation("record") as station:
            return store.record(station, args.parts)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"操作失败：{exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
