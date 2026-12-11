#!/usr/bin/env python3
"""Standalone TensorRT YOLO football detector."""

from yolo_target_detector import run_target


if __name__ == "__main__":
    raise SystemExit(run_target("football"))
