from __future__ import annotations

import unittest

import cv2
import numpy as np

from grasp.vision.common import CameraIntrinsics
from grasp.vision.hotel import detect_bottle_caps


class BottleDetectorTests(unittest.TestCase):
    def test_white_cap_returns_camera_point(self) -> None:
        rgb = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.circle(rgb, (180, 100), 18, (245, 245, 245), -1)
        cv2.circle(rgb, (180, 100), 5, (30, 80, 180), -1)
        depth = np.zeros((240, 320), dtype=np.float32)
        cv2.circle(depth, (180, 100), 20, 0.8, -1)
        intrinsics = CameraIntrinsics(320, 240, 300.0, 300.0, 160.0, 120.0, "head")

        candidates = detect_bottle_caps(rgb, depth, intrinsics)

        self.assertEqual(len(candidates), 1)
        self.assertAlmostEqual(candidates[0].depth_m, 0.8, places=5)
        self.assertAlmostEqual(candidates[0].camera_point_m[0], 0.053333, places=4)

    def test_rejects_unaligned_depth(self) -> None:
        intrinsics = CameraIntrinsics(20, 20, 10.0, 10.0, 10.0, 10.0)
        with self.assertRaises(ValueError):
            detect_bottle_caps(
                np.zeros((20, 20, 3), dtype=np.uint8),
                np.zeros((10, 20), dtype=np.float32),
                intrinsics,
            )


if __name__ == "__main__":
    unittest.main()
