#!/usr/bin/env python3
"""使用Task6相对场景图单独导航到一个节点。

与 ``navigate_to_start.py`` 不同，本工具接收 graphGUI 的 ``scene_*.json``，
不要求文件内包含绝对 ``slam_pose``。实机模式会读取底盘当前SLAM位姿，并把它
视为 ``--initial-node``（默认 ``start_point``）的真实位置，然后使用与Task6
完全相同的场景转换和相对导航逻辑。

因此，执行前必须先把机器人实际对齐到 ``--initial-node``。若机器人没有停在
该点，整张相对地图都会跟随当前位姿产生同样的平移/旋转偏差。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shop_runtime_6 import (  # noqa: E402
    DEFAULT_SCENE,
    create_graph,
    read_json,
    runtime_scene_document,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scene",
        nargs="?",
        type=Path,
        default=DEFAULT_SCENE,
        help="graphGUI场景JSON；默认使用Task6地图",
    )
    parser.add_argument("--point", required=True, help="目标节点名称，例如prepare_ocr")
    parser.add_argument(
        "--initial-node",
        default="start_point",
        help="当前机器人实际对齐的场景节点，默认start_point",
    )
    parser.add_argument("--linear-speed", type=float, default=0.2)
    parser.add_argument("--angular-speed", type=float, default=0.0)
    parser.add_argument("--nav-timeout", type=float, default=300.0)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="读取当前SLAM位姿作为锚点并实际导航；省略时只检查和打印路径",
    )
    args = parser.parse_args()
    if args.linear_speed < 0.0 or args.angular_speed < 0.0:
        parser.error("导航速度不能为负数")
    if args.nav_timeout <= 0.0:
        parser.error("--nav-timeout必须大于0")
    return args


def main() -> int:
    args = parse_args()
    scene = args.scene.expanduser().resolve()
    graph = None
    controller = None
    try:
        source_document = read_json(scene)
        runtime_document, ignored_nodes = runtime_scene_document(
            source_document,
            protected_nodes=(args.initial_node, args.point),
        )
        if ignored_nodes:
            print(
                "[WARN] 已忽略无连边孤点：" + "、".join(sorted(ignored_nodes)),
                flush=True,
            )

        # create_graph只读取以下字段。使用Task6同一入口，不初始化机械臂、夹爪、
        # OCR或视觉服务。
        runtime_args = SimpleNamespace(
            scene=scene,
            initial_node=args.initial_node,
            linear_speed=args.linear_speed,
            angular_speed=args.angular_speed,
            nav_timeout=args.nav_timeout,
            execute=args.execute,
        )

        # 场景转换会生成临时route/graph；源地图不会被覆盖或写入派生文件。
        with tempfile.TemporaryDirectory(prefix="shop_single_navigation_") as temp_dir:
            temporary_scene = Path(temp_dir) / scene.name
            temporary_scene.write_text(
                json.dumps(runtime_document, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            graph, controller = create_graph(runtime_args, temporary_scene)
            path = graph.shortestPath(args.point)

            print(f"使用场景地图：{scene}")
            print(f"当前锚点：{args.initial_node}")
            print(f"目标节点：{args.point}")
            print(f"规划路径：{' -> '.join(path)}")

            if not args.execute:
                print("dry-run：未发送底盘指令；加--execute后实际导航")
                return 0

            print(
                f"开始导航：请确认机器人启动时实际位于{args.initial_node}。",
                flush=True,
            )
            executed_path = graph.moveTo(
                args.point,
                rotate=True,
                correct=False,
                align=False,
            )
            state, node = graph.getState()
            print(f"实际路径：{' -> '.join(executed_path)}")
            print(
                f"已到达：state={state.value}, "
                f"node={node.name if node else None}",
                flush=True,
            )
            return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"单点导航失败：{exc}", flush=True)
        return 1
    finally:
        if graph is not None:
            graph.close()
        if controller is not None:
            controller.close()


if __name__ == "__main__":
    raise SystemExit(main())
