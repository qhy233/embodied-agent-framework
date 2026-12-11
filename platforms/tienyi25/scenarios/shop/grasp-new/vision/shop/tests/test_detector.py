"""YOLO参数传递测试，不加载模型或连接相机。"""

from __future__ import annotations

import unittest
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

AGENT_ROOT = Path(__file__).resolve().parents[4]
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

from grasp.vision.shop.detector import detect_products


class ProductYoloTests(unittest.TestCase):
    @patch("grasp.vision.shop.detector._run_yolo", return_value=[])
    def test_configurable_confidence_reaches_inference(self, run_yolo) -> None:
        rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        depth = np.ones((8, 8), dtype=np.float32)
        result = detect_products(
            rgb,
            depth,
            [82],
            confidence_threshold=0.18,
        )
        self.assertEqual(result, {"82": []})
        self.assertEqual(run_yolo.call_args.args[2], 0.18)

    def test_invalid_confidence_is_rejected(self) -> None:
        rgb = np.zeros((8, 8, 3), dtype=np.uint8)
        depth = np.ones((8, 8), dtype=np.float32)
        with self.assertRaises(ValueError):
            detect_products(rgb, depth, [82], confidence_threshold=1.1)


if __name__ == "__main__":
    unittest.main()
