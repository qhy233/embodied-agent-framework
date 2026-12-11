#!/usr/bin/env python3
"""Locate the nearest hotel bottle from the head RGB-D camera; never moves the robot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from grasp.vision.hotel import HotelVision, RosHeadCamera


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("/tmp/hotel_bottle_detection.jpg"))
    args = parser.parse_args()
    observation = HotelVision(
        RosHeadCamera(),
        detection_frame_count=args.frames,
    ).detect(annotated_output=args.output)
    print(json.dumps(observation.as_dict(), ensure_ascii=False, indent=2))
    print(f"annotated_image: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
