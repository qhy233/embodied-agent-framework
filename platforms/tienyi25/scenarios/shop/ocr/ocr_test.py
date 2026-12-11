#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OCR 独立诊断脚本。

网络请求和相机采集统一复用 :mod:`ocr_runtime`，因此测试脚本与正式流程使用
完全相同的 multipart/form-data 协议。脚本只展示 OCR 的真实响应和
``result[].type``，不会替换或伪造交给后续流程的商品。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
from typing import Any


def _runtime_module():
    """同时支持模块导入和 ``python3 ocr/ocr_test.py`` 直接执行。"""

    try:
        from . import ocr_runtime
    except ImportError:
        import ocr_runtime
    return ocr_runtime


def call_health(api_url: str, timeout: float = 5.0) -> dict[str, Any] | None:
    try:
        data = _runtime_module().OcrClient(api_url, timeout).health()
    except Exception as exc:
        print(f"[ERROR] OCR health失败: {exc}")
        return None

    print("\n========== OCR HEALTH ==========")
    print(json.dumps(data, ensure_ascii=False, indent=2))
    print("================================")
    return data


def call_ocr(
    api_url: str,
    image_path: str | None = None,
    camera_topic: str | None = None,
    *,
    timeout: float = 30.0,
    capture_timeout: float = 10.0,
    request_id: str | None = None,
) -> dict[str, Any] | None:
    """使用正式客户端识别图片；相机模式先采集 JPEG 再上传。"""

    runtime = _runtime_module()
    client = runtime.OcrClient(api_url, timeout)
    print(f"\n[OCR] 请求: {client.api_url}/infer")

    try:
        if image_path:
            data = client.infer(Path(image_path).expanduser().resolve(), request_id)
        elif camera_topic:
            with tempfile.TemporaryDirectory(prefix="shop_ocr_test_") as temp_dir:
                captured = runtime.capture_jpeg(
                    camera_topic,
                    Path(temp_dir) / "receipt.jpg",
                    capture_timeout,
                )
                print(f"[OCR] 相机图片: {captured}")
                data = client.infer(captured, request_id)
        else:
            raise ValueError("必须提供 --image 或 --camera-topic")
    except Exception as exc:
        print(f"[ERROR] OCR调用失败: {exc}")
        return None

    print("\n========== OCR 原始返回 ==========")
    print(json.dumps(data, ensure_ascii=False, indent=2))
    print("==================================")
    return data


def result_product_ids(data: dict[str, Any] | None) -> list[str]:
    """按原顺序提取真实 ``result[].type``，仅用于诊断展示。"""

    if not data:
        return []
    result = data.get("result")
    if not isinstance(result, list):
        return []
    return [str(item["type"]) for item in result if isinstance(item, dict) and "type" in item]


def analyze_ocr(data: dict[str, Any] | None) -> list[dict[str, Any]]:
    """打印真实 OCR 商品，不添加默认商品。"""

    if not data:
        print("[WARN] OCR没有返回数据")
        return []

    result = data.get("result", [])
    if not isinstance(result, list):
        print("[WARN] OCR响应缺少result数组")
        return []

    print("\n========== OCR识别商品 ==========")
    if not result:
        print("未识别到商品")
    else:
        for item in result:
            if isinstance(item, dict):
                print("商品ID:", item.get("type"), "数量:", item.get("num"))
            else:
                print("无效结果项:", item)
    print("================================")
    print("实际 result[].type:", result_product_ids(data))
    return result


def main() -> int:
    runtime = _runtime_module()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default=runtime.DEFAULT_API_URL)
    parser.add_argument("--health", action="store_true", help="先检查 OCR 健康状态")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--image", help="上传已有图片")
    source.add_argument("--camera-topic", help="从 ROS 相机拍照后上传")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--capture-timeout", type=float, default=10.0)
    parser.add_argument("--request-id")
    args = parser.parse_args()

    if args.timeout <= 0 or args.capture_timeout <= 0:
        parser.error("timeout和capture-timeout必须大于0")

    if args.health and call_health(args.api_url, min(args.timeout, 5.0)) is None:
        return 1
    if not args.image and not args.camera_topic:
        if args.health:
            return 0
        parser.error("必须提供 --image 或 --camera-topic")

    data = call_ocr(
        args.api_url,
        args.image,
        args.camera_topic,
        timeout=args.timeout,
        capture_timeout=args.capture_timeout,
        request_id=args.request_id,
    )
    if data is None:
        return 1
    analyze_ocr(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
