from __future__ import annotations

import unittest

import numpy as np

from grasp.grasp_pipeline.hotel.bag_grasp_pipeline import select_best_bag
from grasp.grasp_pipeline.hotel.luggage_grasp_pipeline import (
    compensate_gripper_length,
    validate_post_grasp_pose,
    z_search_offsets,
)


class BagGraspPipelineTests(unittest.TestCase):
    def test_z_search_offsets_try_center_then_alternating_directions(self) -> None:
        self.assertEqual(
            z_search_offsets(0.10, 0.05),
            [0.0, 0.05, -0.05, 0.1, -0.1],
        )

    def test_zero_z_search_range_only_tries_center(self) -> None:
        self.assertEqual(z_search_offsets(0.0, 0.05), [0.0])

    def test_post_grasp_pose_requires_right_arm_waist_and_legs(self) -> None:
        validate_post_grasp_pose(
            {
                "joints": {joint: 0.0 for joint in range(21, 28)},
                "waist_joints": {31: 0.0, 32: 0.0},
                "leg_joints": {51: 0.0, 52: 0.0},
            },
            "complete",
        )
        with self.assertRaisesRegex(ValueError, "waist joints"):
            validate_post_grasp_pose(
                {
                    "joints": {joint: 0.0 for joint in range(21, 28)},
                    "leg_joints": {51: 0.0, 52: 0.0},
                },
                "missing_waist",
            )

    def test_gripper_extending_along_minus_z_moves_endpoint_along_plus_z(self) -> None:
        target, axis = compensate_gripper_length(
            [1.0, 2.0, 3.0],
            [0.0, 0.0, 0.0, 1.0],
            0.175,
        )
        self.assertEqual(axis, [0.0, 0.0, 1.0])
        self.assertEqual(target, [1.0, 2.0, 3.175])

    def test_real_right_hand_orientation_reduces_waist_x(self) -> None:
        target, _axis = compensate_gripper_length(
            [0.7784929499972496, -0.3426003423743187, -0.11373524737727952],
            [
                0.5016288757324219,
                0.5157698392868042,
                -0.5067739486694336,
                -0.4749000668525696,
            ],
            0.175,
        )
        self.assertAlmostEqual(target[0], 0.6037898917707633)
        self.assertAlmostEqual(target[1], -0.35070463866475584)
        self.assertAlmostEqual(target[2], -0.11991277341524628)

    def test_selects_highest_confidence_valid_depth(self) -> None:
        frame_a = np.zeros((2, 2, 3), dtype=np.uint8)
        frame_b = np.ones((2, 2, 3), dtype=np.uint8)
        selected = select_best_bag(
            [
                (frame_a, {"confidence": 0.28, "average_depth": 0.4}),
                (frame_b, {"confidence": 0.31, "average_depth": 0.6}),
            ]
        )
        self.assertIs(selected[0], frame_b)

    def test_ignores_detection_without_depth(self) -> None:
        frame = np.zeros((2, 2, 3), dtype=np.uint8)
        self.assertIsNone(
            select_best_bag(
                [(frame, {"confidence": 0.9, "average_depth": None})]
            )
        )


if __name__ == "__main__":
    unittest.main()
