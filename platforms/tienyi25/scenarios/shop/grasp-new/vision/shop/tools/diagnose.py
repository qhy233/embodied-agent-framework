#!/usr/bin/env python3
"""腕部相机商品识别测试；默认绝不发送机械臂或夹爪命令。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

VISION_DIR = Path(__file__).resolve().parent
AGENT_ROOT = VISION_DIR.parents[3]
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

from grasp.vision.shop import (
    RosWristCamera,
    ShopVision,
    aliases_from_mapping,
    camera_config_from_mapping,
    load_vision_config,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="识别腕部相机中的商品并输出 optical-frame 三维点")
    parser.add_argument("target", help="商品 ID、中文名或 config.json 中的任务别名")
    parser.add_argument("--arm", choices=("left", "right"), default="right")
    parser.add_argument("--config", type=Path, default=VISION_DIR.parent / "config.json")
    parser.add_argument(
        "--save-best-image",
        nargs="?",
        type=Path,
        const=VISION_DIR.parent / "runs" / "best_detection.jpg",
        help="保存20帧中最终入选的画框图；可选参数为输出路径",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    document = load_vision_config(args.config)
    vision = ShopVision(
        RosWristCamera(camera_config_from_mapping(document, args.arm)),
        arm=args.arm,
        aliases=aliases_from_mapping(document),
    )
    observation = vision.detect(
        args.target,
        annotated_output=args.save_best_image,
    )
    result = observation.as_dict()
    if args.save_best_image is not None:
        result["annotated_image_path"] = str(
            args.save_best_image.expanduser().resolve()
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
