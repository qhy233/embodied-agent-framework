#!/usr/bin/env python3
import csv
import glob
import json
import os
import re
import sys

import cv2


STAGE4 = "/home/mi/codex_work/stage4"
sys.path.insert(0, STAGE4)
from detect.red_height_bar_detector import detect_red_height_bar, draw_result


def natural_key(path):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", os.path.basename(path))]


def main():
    input_glob = "/home/mi/codex_work/sensor_tools/captures/限高杆*.jpg"
    output_dir = "/home/mi/codex_work/stage4/offline_height_bar_results"
    os.makedirs(output_dir, exist_ok=True)
    rows = []
    for path in sorted(glob.glob(input_glob), key=natural_key):
        image = cv2.imread(path)
        detected, details, mask = detect_red_height_bar(image)
        annotated = image.copy()
        draw_result(annotated, detected, details)
        stem = os.path.splitext(os.path.basename(path))[0]
        cv2.imwrite(os.path.join(output_dir, stem + "_annotated.jpg"), annotated)
        cv2.imwrite(os.path.join(output_dir, stem + "_mask.png"), mask)
        row = {"file": os.path.basename(path), "width": image.shape[1], "height": image.shape[0],
               "detected": bool(detected), "best_band_x0": details["x0"],
               "best_band_x1": details["x1"], "best_band_y0": details["y0"],
               "best_band_y1": details["y1"], "red_pixels": details["red_pixels"],
               "total_pixels": details["total_pixels"],
               "red_ratio": round(details["red_ratio"], 6), "threshold": 0.45}
        rows.append(row)
    with open(os.path.join(output_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    with open(os.path.join(output_dir, "results.csv"), "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["file"])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
