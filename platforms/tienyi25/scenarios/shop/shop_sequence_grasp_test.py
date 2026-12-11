#!/usr/bin/env python3
"""按商品ID顺序执行“导航抓取、原地松爪”的独立调试入口。

本脚本不导入 shop_task_11/12/13 或对应 Runtime；每个商品使用一个独立
Python子进程，前一个退回货架prepare并收回手臂后才启动下一个。默认调用当前
Task13，但可通过--task-script指向兼容该测试开关的以后版本。
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Sequence


ROOT = Path(__file__).resolve().parent
DEFAULT_TASK_SCRIPT = ROOT / "shop_task_13.py"
DEFAULT_MAX_PRODUCT_ID = 107
SEQUENCE_MODE_ENV = "SHOP_SEQUENCE_GRASP_RELEASE_IN_PLACE"
ROBOT_PYTHON = Path("/home/robot/eai/env/bin/python3")
DEFAULT_TASK_PYTHON = ROBOT_PYTHON if ROBOT_PYTHON.is_file() else Path(sys.executable)
DEFAULT_ROS_SETUP = Path("/opt/ros/jazzy/setup.bash")


def environment_after_source(
    setup_file: Path,
    base_environment: dict[str, str],
) -> dict[str, str]:
    """在独立bash中source ROS setup，并返回可直接传给子进程的环境。"""

    completed = subprocess.run(
        [
            "bash",
            "-c",
            'source "$1" && env -0',
            "shop-sequence-env",
            str(setup_file),
        ],
        check=True,
        env=base_environment,
        stdout=subprocess.PIPE,
    )
    sourced: dict[str, str] = {}
    for entry in completed.stdout.split(b"\0"):
        if not entry or b"=" not in entry:
            continue
        key, value = entry.split(b"=", 1)
        sourced[key.decode(errors="surrogateescape")] = value.decode(
            errors="surrogateescape"
        )
    return sourced


def product_shelf(product_id: int) -> int:
    """当前商品表的四个连续货架区间，用于衔接子进程导航初始节点。"""

    if 1 <= product_id <= 35:
        return 1
    if 36 <= product_id <= 66:
        return 2
    if 67 <= product_id <= 89:
        return 3
    if 90 <= product_id <= 107:
        return 4
    raise ValueError(f"商品ID没有货架映射：{product_id}")


def parse_product_selector(
    raw: str,
    *,
    maximum_id: int,
    end_id: int | None,
) -> list[int]:
    """单个ID表示从该ID连续运行；列表/逗号格式表示只运行指定ID。"""

    text = str(raw).strip()
    explicit_list = text.startswith("[")
    if explicit_list:
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"商品ID列表不是合法JSON：{exc}") from exc
        if not isinstance(parsed, list) or not parsed:
            raise ValueError("商品ID列表必须是非空数组，例如[1,3,5]")
        raw_values: Sequence[object] = parsed
    elif "," in text:
        raw_values = [item.strip() for item in text.split(",") if item.strip()]
        explicit_list = True
    else:
        try:
            start_id = int(text)
        except ValueError as exc:
            raise ValueError("单个参数必须是起始ID，例如1") from exc
        stop_id = maximum_id if end_id is None else int(end_id)
        if stop_id < start_id:
            raise ValueError(f"结束ID不能小于起始ID：{stop_id} < {start_id}")
        raw_values = list(range(start_id, stop_id + 1))

    result: list[int] = []
    seen: set[int] = set()
    for value in raw_values:
        try:
            product_id = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"商品ID必须是整数：{value!r}") from exc
        if not 1 <= product_id <= maximum_id:
            raise ValueError(
                f"商品ID超出范围[1,{maximum_id}]：{product_id}"
            )
        if product_id not in seen:
            seen.add(product_id)
            result.append(product_id)
    if explicit_list and end_id is not None:
        raise ValueError("--end-id只适用于单个起始ID模式")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="逐个商品导航抓取并原地松爪；不去放货区、不回起点。"
    )
    parser.add_argument(
        "products",
        help='单个起始ID（如1）或显式列表（如"[1,3,5]"、1,3,5）',
    )
    parser.add_argument(
        "--end-id",
        type=int,
        help="单个起始ID模式的结束ID；默认一直运行到--max-id",
    )
    parser.add_argument(
        "--max-id",
        type=int,
        default=DEFAULT_MAX_PRODUCT_ID,
        help=f"最大合法商品ID，默认{DEFAULT_MAX_PRODUCT_ID}",
    )
    parser.add_argument(
        "--task-script",
        type=Path,
        default=DEFAULT_TASK_SCRIPT,
        help=f"每个商品调用的任务脚本，默认{DEFAULT_TASK_SCRIPT}",
    )
    parser.add_argument(
        "--initial-node",
        default="start_point",
        help="第一个商品开始时机器人所在导航节点，默认start_point",
    )
    parser.add_argument(
        "--python",
        type=Path,
        default=DEFAULT_TASK_PYTHON,
        help=f"运行任务脚本的Python，机器人默认{DEFAULT_TASK_PYTHON}",
    )
    parser.add_argument(
        "--ros-setup",
        type=Path,
        default=DEFAULT_ROS_SETUP,
        help=f"子进程启动前加载的ROS环境，默认{DEFAULT_ROS_SETUP}",
    )
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=1.0,
        help="一个商品完整结束后、下一个开始前的等待时间，默认1秒",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="允许实机动作；不传时每个商品都只执行dry-run",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="仅dry-run允许失败后继续；实机失败始终立即停止",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_id < 1:
        raise SystemExit("--max-id必须大于0")
    if args.delay_seconds < 0.0:
        raise SystemExit("--delay-seconds不能为负数")
    task_script = args.task_script.expanduser().resolve()
    # 不得resolve虚拟环境解释器：eai/bin/python3最终链接到系统Python，
    # resolve后会绕过虚拟环境入口及其site-packages判定。
    python = args.python.expanduser()
    if not python.is_absolute():
        python = (Path.cwd() / python).absolute()
    ros_setup = args.ros_setup.expanduser().resolve()
    if not task_script.is_file():
        raise SystemExit(f"任务脚本不存在：{task_script}")
    if not python.is_file():
        raise SystemExit(f"Python解释器不存在：{python}")
    if not ros_setup.is_file():
        raise SystemExit(f"ROS setup不存在：{ros_setup}")
    try:
        product_ids = parse_product_selector(
            args.products,
            maximum_id=args.max_id,
            end_id=args.end_id,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    mode = "EXECUTE" if args.execute else "DRY-RUN"
    print(
        f"顺序原地松爪测试：mode={mode}, task={task_script}, "
        f"python={python}, ros_setup={ros_setup}, 初始节点={args.initial_node}, "
        f"商品数={len(product_ids)}, IDs={product_ids}",
        flush=True,
    )
    try:
        child_environment = environment_after_source(
            ros_setup,
            dict(os.environ),
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"加载ROS环境失败：{ros_setup}：{exc}") from exc
    child_environment[SEQUENCE_MODE_ENV] = "1"
    failures: list[tuple[int, int]] = []
    current_node = str(args.initial_node)
    for index, product_id in enumerate(product_ids, 1):
        command = [
            str(python),
            str(task_script),
            "--initial-node",
            current_node,
            "--product-id",
            str(product_id),
        ]
        if args.execute:
            command.append("--execute")
        print(
            f"\n========== BATCH {index}/{len(product_ids)}: "
            f"product_id={product_id} ==========",
            flush=True,
        )
        print("命令：" + " ".join(command), flush=True)
        try:
            completed = subprocess.run(command, check=False, env=child_environment)
        except KeyboardInterrupt:
            print("\n收到Ctrl-C，已停止批量测试。", file=sys.stderr, flush=True)
            return 130
        if completed.returncode != 0:
            failures.append((product_id, completed.returncode))
            print(
                f"商品{product_id}流程失败：exit={completed.returncode}",
                file=sys.stderr,
                flush=True,
            )
            if args.execute or not args.continue_on_error:
                print("默认策略为失败即停，不会启动下一个商品。", flush=True)
                return completed.returncode or 1
            print(
                "dry-run模式按--continue-on-error继续；实机模式始终失败即停。",
                flush=True,
            )
        else:
            current_node = f"f{product_shelf(product_id)}_prepare"
            print(
                f"商品{product_id}已原地松爪并安全退出货架；"
                f"当前导航节点={current_node}",
                flush=True,
            )
        if index < len(product_ids) and args.delay_seconds:
            time.sleep(args.delay_seconds)

    if failures:
        print(f"批量测试完成，但存在失败：{failures}", file=sys.stderr, flush=True)
        return 1
    print(
        f"批量测试全部完成；机器人停留在{current_node}，未去放货区、未回起点。",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
