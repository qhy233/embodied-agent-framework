#!/usr/bin/env python3
import argparse
import csv
import glob
import json
import os
import re

import cv2
import numpy as np


def natural_key(path):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", os.path.basename(path))]


def contours(mask):
    result = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return result[0] if len(result) == 2 else result[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_glob")
    parser.add_argument("output_dir")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    rows = []

    for path in sorted(glob.glob(args.input_glob), key=natural_key):
        image = cv2.imread(path)
        if image is None:
            continue
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = (cv2.inRange(hsv, np.array([0, 100, 100]), np.array([22, 255, 255])) |
                cv2.inRange(hsv, np.array([170, 100, 100]), np.array([179, 255, 255])))
        mask = cv2.medianBlur(mask, 5)
        found = contours(mask)
        height, width = image.shape[:2]
        left = width * (0.5 - 0.125 / 2.0)
        right = width * (0.5 + 0.125 / 2.0)
        area = 0.0
        cx = cy = radius = None
        detected = False
        reason = "no_contour"
        largest = None
        if found:
            largest = max(found, key=cv2.contourArea)
            area = float(cv2.contourArea(largest))
            (cx, cy), radius = cv2.minEnclosingCircle(largest)
            if area < 100.0:
                reason = "area_below_100"
            elif not (left <= cx <= right):
                reason = "outside_center_band"
            else:
                detected = True
                reason = "accepted"

        annotated = image.copy()
        overlay = annotated.copy()
        cv2.rectangle(overlay, (int(left), 0), (int(right), height - 1), (80, 180, 80), -1)
        cv2.addWeighted(overlay, 0.16, annotated, 0.84, 0, annotated)
        cv2.line(annotated, (int(left), 0), (int(left), height - 1), (0, 255, 0), 2)
        cv2.line(annotated, (int(right), 0), (int(right), height - 1), (0, 255, 0), 2)
        if largest is not None:
            color = (0, 255, 0) if detected else (0, 0, 255)
            cv2.drawContours(annotated, [largest], -1, color, 3)
            cv2.circle(annotated, (int(cx), int(cy)), max(2, int(radius)), color, 2)
            cv2.circle(annotated, (int(cx), int(cy)), 5, color, -1)
        label = "DETECTED" if detected else "REJECTED"
        cv2.rectangle(annotated, (0, 0), (width, 64), (0, 0, 0), -1)
        cv2.putText(annotated, "%s  area=%.1f  center=(%s,%s)  %s" % (
            label, area, "-" if cx is None else "%.1f" % cx,
            "-" if cy is None else "%.1f" % cy, reason),
            (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
            (0, 255, 0) if detected else (0, 0, 255), 2, cv2.LINE_AA)
        out_name = os.path.splitext(os.path.basename(path))[0] + "_annotated.jpg"
        cv2.imwrite(os.path.join(args.output_dir, out_name), annotated)
        cv2.imwrite(os.path.join(args.output_dir, os.path.splitext(out_name)[0] + "_mask.png"), mask)
        rows.append({"file": os.path.basename(path), "width": width, "height": height,
                     "area_px": round(area, 2), "center_x": None if cx is None else round(cx, 2),
                     "center_y": None if cy is None else round(cy, 2),
                     "radius_px": None if radius is None else round(radius, 2),
                     "center_band_left": round(left, 2), "center_band_right": round(right, 2),
                     "detected": detected, "reason": reason})

    with open(os.path.join(args.output_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.output_dir, "results.csv"), "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["file"])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
