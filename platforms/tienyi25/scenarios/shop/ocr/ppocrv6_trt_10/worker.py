#!/usr/bin/env python3
"""JSON-lines worker: load TensorRT once, recognize all Task8 batches."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import traceback

from ppocrv6_trt import PPOCRv6TensorRT
from receipt_matcher import ReceiptProductMatcher


def emit(data: dict) -> None:
    print(json.dumps(data, ensure_ascii=False), flush=True)


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: worker.py PRODUCT_CATALOG.json")
    matcher = ReceiptProductMatcher(Path(sys.argv[1]))
    with PPOCRv6TensorRT() as recognizer:
        accumulated_frames = []
        emit({"status": "ready"})
        for line in sys.stdin:
            try:
                request = json.loads(line)
                frames = [recognizer.recognize(path) for path in request["images"]]
                if request.get("reset"):
                    accumulated_frames.clear()
                if request.get("accumulate"):
                    accumulated_frames.extend(frames)
                    matching_frames = accumulated_frames
                else:
                    matching_frames = frames
                emit({
                    "status": "success",
                    "frames": frames,
                    # Task10 local-image用逐帧白名单候选筛选代表图。只要某帧
                    # 命中商品相关文字，才值得交给视觉大模型。
                    "frame_candidates": [matcher.match_frame(frame) for frame in frames],
                    "accumulated_frame_count": len(matching_frames),
                    "candidates": matcher.aggregate(matching_frames),
                })
            except BaseException as exc:
                emit({
                    "status": "error",
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
