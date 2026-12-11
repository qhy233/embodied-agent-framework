#!/usr/bin/env python3
"""仅测试左腕相机与 OCR；不导航、不摆位姿、不控制夹爪。"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

# 支持直接运行本文件，不要求预先手动设置 PYTHONPATH。
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ocr.ocr_runtime import (  # noqa: E402
    DEFAULT_API_URL,
    DEFAULT_CAMERA_TOPIC,
    OcrApiError,
    OcrClient,
    capture_jpeg,
)


HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default=DEFAULT_API_URL)
    parser.add_argument("--camera-topic", default=DEFAULT_CAMERA_TOPIC)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--capture-timeout", type=float, default=10.0)
    parser.add_argument("--output", type=Path, default=HERE / "receipt_ocr_test.jpg")
    parser.add_argument("--request-id")
    parser.add_argument("--health-only", action="store_true")
    parser.add_argument("--capture-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.timeout <= 0 or args.capture_timeout <= 0:
            raise ValueError("timeout和capture-timeout必须大于0")
        client = OcrClient(args.api_url, args.timeout)
        health = client.health()
        print("OCR健康状态：")
        print(json.dumps(health, ensure_ascii=False, indent=2))
        if args.health_only:
            return 0

        image_path = capture_jpeg(
            args.camera_topic,
            args.output,
            args.capture_timeout,
        )
        print(f"相机图片：{image_path}")
        if args.capture_only:
            return 0

        request_id = args.request_id or datetime.now().strftime(
            "camera_ocr_%Y%m%d_%H%M%S"
        )
        result = client.infer(image_path, request_id)
        print("OCR识别结果：")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, OcrApiError, RuntimeError, TimeoutError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
