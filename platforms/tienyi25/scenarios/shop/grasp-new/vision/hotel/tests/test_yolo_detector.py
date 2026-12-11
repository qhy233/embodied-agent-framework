from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from grasp.vision.hotel.yolo_detector import (
    CLASS_NAMES,
    detect_hotel_objects,
    model_path,
)


class HotelYoloTests(unittest.TestCase):
    def test_class_mapping_and_weight_path(self) -> None:
        self.assertEqual(CLASS_NAMES, {0: "橙色包", 1: "杆"})
        self.assertEqual(model_path().name, "hotel_luggage_yolo_best.pt")

    @patch("grasp.vision.hotel.yolo_detector._run_yolo")
    def test_returns_both_classes_and_keeps_sparse_rod_depth(self, run) -> None:
        run.return_value = [
            {"class_id": 0, "bbox": (1, 1, 7, 7), "confidence": 0.8},
            {"class_id": 1, "bbox": (2, 2, 6, 6), "confidence": 0.9},
        ]
        rgb = np.zeros((10, 10, 3), dtype=np.uint8)
        depth = np.zeros((10, 10), dtype=np.float32)
        depth[2:6, 2:6] = 0.7
        result = detect_hotel_objects(rgb, depth, nearest_only=False)
        self.assertEqual(result["橙色包"][0]["class_id"], 0)
        self.assertEqual(result["杆"][0]["class_id"], 1)
        self.assertAlmostEqual(result["杆"][0]["average_depth"], 0.7)

    @patch("grasp.vision.hotel.yolo_detector._run_yolo", return_value=[])
    def test_confidence_reaches_inference(self, run) -> None:
        rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        depth = np.ones((8, 8), dtype=np.float32)
        self.assertEqual(
            detect_hotel_objects(rgb, depth, confidence_threshold=0.18),
            {"橙色包": [], "杆": []},
        )
        self.assertEqual(run.call_args.args[1], 0.18)


if __name__ == "__main__":
    unittest.main()
