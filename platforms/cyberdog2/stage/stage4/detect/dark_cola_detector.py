#!/usr/bin/env python3
"""Standalone TensorRT YOLO cola-bottle detector."""

from yolo_target_detector import run_target


if __name__ == "__main__":
    raise SystemExit(run_target("cola_bottle"))
