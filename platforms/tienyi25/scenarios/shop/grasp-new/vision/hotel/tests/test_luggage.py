from __future__ import annotations

import unittest
from pathlib import Path
import tempfile

import cv2
import numpy as np

from grasp.vision.common import CameraIntrinsics, ProductNotDetectedError
from grasp.vision.hotel.luggage import LuggageVision, detect_luggage_handle


class _FakeCamera:
    def __init__(self, frames):
        self._frames = frames

    def snapshots(self, count):
        return self._frames[:count]


class LuggageDetectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.intrinsics = CameraIntrinsics(
            width=640, height=480, fx=500.0, fy=500.0, cx=320.0, cy=240.0,
            frame_id="camera_color_optical_frame",
        )

    def test_detects_middle_of_one_selected_rail(self) -> None:
        rgb = np.full((480, 640, 3), 210, dtype=np.uint8)
        depth = np.full((480, 640), 1.8, dtype=np.float32)
        cv2.rectangle(rgb, (230, 80), (245, 310), (15, 15, 15), -1)
        cv2.rectangle(rgb, (390, 90), (405, 320), (20, 20, 20), -1)
        depth[80:311, 230:246] = 0.82
        depth[90:321, 390:406] = 0.84

        result = detect_luggage_handle(
            rgb, depth, self.intrinsics, selection="right"
        )

        self.assertAlmostEqual(result.center_px[0], 398, delta=2)
        self.assertAlmostEqual(result.center_px[1], 205, delta=2)
        self.assertAlmostEqual(result.depth_m, 0.84, places=2)
        self.assertGreater(result.score, 0.7)

    def test_nearest_selects_smallest_rail_depth(self) -> None:
        rgb = np.full((480, 640, 3), 210, dtype=np.uint8)
        depth = np.full((480, 640), 1.8, dtype=np.float32)
        cv2.rectangle(rgb, (230, 80), (245, 310), (15, 15, 15), -1)
        cv2.rectangle(rgb, (390, 90), (405, 320), (20, 20, 20), -1)
        depth[80:311, 230:246] = 0.72
        depth[90:321, 390:406] = 0.84

        result = detect_luggage_handle(rgb, depth, self.intrinsics)

        self.assertAlmostEqual(result.center_px[0], 238, delta=4)
        self.assertAlmostEqual(result.depth_m, 0.72, places=2)

    def test_detects_one_rail_without_pair_or_crossbar(self) -> None:
        rgb = np.full((480, 640, 3), 210, dtype=np.uint8)
        depth = np.full((480, 640), 0.9, dtype=np.float32)
        cv2.rectangle(rgb, (230, 80), (245, 310), (15, 15, 15), -1)
        result = detect_luggage_handle(rgb, depth, self.intrinsics)
        self.assertAlmostEqual(result.center_px[0], 238, delta=4)
        self.assertAlmostEqual(result.depth_m, 0.9, places=2)

    def test_detects_single_visible_rail_connected_to_crossbar(self) -> None:
        rgb = np.full((480, 640, 3), 210, dtype=np.uint8)
        depth = np.full((480, 640), 1.8, dtype=np.float32)
        # Wrist-camera crop: the left upright is visible and the other upright
        # lies beyond the right edge of the image.
        cv2.rectangle(rgb, (250, 55), (285, 430), (15, 15, 15), -1)
        cv2.rectangle(rgb, (250, 55), (639, 125), (15, 15, 15), -1)
        depth[55:431, 250:286] = 0.78
        depth[55:126, 250:640] = 0.78

        result = detect_luggage_handle(rgb, depth, self.intrinsics)

        self.assertAlmostEqual(result.center_px[0], 268, delta=3)
        self.assertAlmostEqual(result.center_px[1], 243, delta=4)
        self.assertAlmostEqual(result.depth_m, 0.78, places=2)

    def test_rejects_wide_horizontal_bar_without_a_narrow_upright(self) -> None:
        rgb = np.full((480, 640, 3), 210, dtype=np.uint8)
        depth = np.full((480, 640), 0.9, dtype=np.float32)
        cv2.rectangle(rgb, (80, 60), (639, 190), (15, 15, 15), -1)

        with self.assertRaises(ProductNotDetectedError):
            detect_luggage_handle(rgb, depth, self.intrinsics)

    def test_background_upright_cannot_beat_luggage_pair(self) -> None:
        rgb = np.full((480, 640, 3), 210, dtype=np.uint8)
        depth = np.full((480, 640), 1.8, dtype=np.float32)
        cv2.rectangle(rgb, (230, 60), (245, 310), (15, 15, 15), -1)
        cv2.rectangle(rgb, (390, 70), (405, 320), (20, 20, 20), -1)
        depth[60:311, 230:246] = 0.72
        depth[70:321, 390:406] = 0.74

        # A closer isolated rack upright at the right image edge. The old
        # nearest-candidate logic incorrectly selected this line.
        cv2.rectangle(rgb, (615, 175), (630, 320), (80, 58, 13), -1)
        depth[175:321, 615:631] = 0.35

        result = detect_luggage_handle(rgb, depth, self.intrinsics)

        self.assertAlmostEqual(result.center_px[0], 238, delta=4)
        self.assertAlmostEqual(result.depth_m, 0.72, places=2)

    def test_narrow_luggage_pair_beats_connected_edge_upright(self) -> None:
        intrinsics = CameraIntrinsics(
            width=1280, height=720, fx=900.0, fy=900.0, cx=640.0, cy=360.0,
            frame_id="camera_color_optical_frame",
        )
        rgb = np.full((720, 1280, 3), 210, dtype=np.uint8)
        depth = np.full((720, 1280), 1.8, dtype=np.float32)

        # The real handle rails are only 80 px apart (6.25% of image width),
        # matching the failed 20260807_162104 sample.
        cv2.rectangle(rgb, (570, 20), (585, 390), (15, 15, 15), -1)
        cv2.rectangle(rgb, (650, 25), (665, 395), (20, 20, 20), -1)
        depth[20:391, 570:586] = 0.78
        depth[25:396, 650:666] = 0.80

        # A closer wooden/rack upright at the extreme right has a connected
        # horizontal brace and used to win the single-rail fallback.
        cv2.rectangle(rgb, (1144, 265), (1155, 495), (80, 58, 13), -1)
        cv2.rectangle(rgb, (970, 265), (1279, 285), (80, 58, 13), -1)
        depth[265:496, 1144:1156] = 0.47
        depth[265:286, 970:1280] = 0.47

        result = detect_luggage_handle(rgb, depth, intrinsics)

        self.assertAlmostEqual(result.center_px[0], 578, delta=4)
        self.assertAlmostEqual(result.depth_m, 0.78, places=2)

    def test_rejects_dark_brown_upright_even_with_crossbar(self) -> None:
        rgb = np.full((480, 640, 3), 210, dtype=np.uint8)
        depth = np.full((480, 640), 0.47, dtype=np.float32)
        cv2.rectangle(rgb, (575, 120), (590, 360), (80, 58, 13), -1)
        cv2.rectangle(rgb, (470, 120), (639, 145), (80, 58, 13), -1)

        with self.assertRaises(ProductNotDetectedError):
            detect_luggage_handle(rgb, depth, self.intrinsics)

    def test_rejects_nearer_short_edge_on_suitcase_body(self) -> None:
        rgb = np.full((480, 640, 3), 210, dtype=np.uint8)
        depth = np.full((480, 640), 1.8, dtype=np.float32)
        cv2.rectangle(rgb, (230, 40), (245, 280), (15, 15, 15), -1)
        cv2.rectangle(rgb, (390, 50), (405, 290), (20, 20, 20), -1)
        depth[40:281, 230:246] = 0.72
        depth[50:291, 390:406] = 0.74
        # This distraction is closer, but too short and too low to be a rail.
        cv2.rectangle(rgb, (500, 325), (515, 395), (10, 10, 10), -1)
        depth[325:396, 500:516] = 0.35

        result = detect_luggage_handle(rgb, depth, self.intrinsics)

        self.assertAlmostEqual(result.center_px[0], 238, delta=4)
        self.assertAlmostEqual(result.depth_m, 0.72, places=2)

    def test_failed_detection_still_saves_diagnostic_image(self) -> None:
        rgb = np.full((480, 640, 3), 210, dtype=np.uint8)
        depth = np.full((480, 640), 0.9, dtype=np.float32)
        camera = _FakeCamera([(rgb, depth, self.intrinsics)] * 3)
        vision = LuggageVision(camera, detection_frame_count=3)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "detection.jpg"
            with self.assertRaises(ProductNotDetectedError):
                vision.detect(annotated_output=output)
            self.assertTrue(output.is_file())
            self.assertGreater(output.stat().st_size, 0)

    def test_two_consistent_frames_are_enough(self) -> None:
        frames = []
        for x, depth_m in ((230, 0.80), (238, 0.82)):
            rgb = np.full((480, 640, 3), 210, dtype=np.uint8)
            depth = np.full((480, 640), 1.8, dtype=np.float32)
            cv2.rectangle(rgb, (x, 80), (x + 15, 280), (15, 15, 15), -1)
            depth[80:281, x:x + 16] = depth_m
            frames.append((rgb, depth, self.intrinsics))

        result = LuggageVision(
            _FakeCamera(frames), detection_frame_count=2
        ).detect()

        self.assertAlmostEqual(result.center_px[0], 242, delta=5)
        self.assertAlmostEqual(result.depth_m, 0.81, places=2)

    def test_two_inconsistent_frames_are_rejected(self) -> None:
        frames = []
        for x in (180, 360):
            rgb = np.full((480, 640, 3), 210, dtype=np.uint8)
            depth = np.full((480, 640), 1.8, dtype=np.float32)
            cv2.rectangle(rgb, (x, 80), (x + 15, 280), (15, 15, 15), -1)
            depth[80:281, x:x + 16] = 0.8
            frames.append((rgb, depth, self.intrinsics))

        with self.assertRaisesRegex(ProductNotDetectedError, "consistent"):
            LuggageVision(_FakeCamera(frames), detection_frame_count=2).detect()

    def test_accepts_rail_with_height_of_100_pixels(self) -> None:
        rgb = np.full((480, 640, 3), 210, dtype=np.uint8)
        depth = np.full((480, 640), 0.9, dtype=np.float32)
        cv2.rectangle(rgb, (230, 80), (245, 179), (15, 15, 15), -1)

        result = detect_luggage_handle(rgb, depth, self.intrinsics)

        self.assertAlmostEqual(result.center_px[0], 238, delta=4)


if __name__ == "__main__":
    unittest.main()
