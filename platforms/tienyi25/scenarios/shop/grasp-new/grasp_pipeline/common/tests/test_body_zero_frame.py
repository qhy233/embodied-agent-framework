from __future__ import annotations

import unittest

import numpy as np

from grasp.grasp_pipeline.common.body_zero_frame import (
    body_zero_to_waist_yaw,
    current_waist_to_body_zero_transform,
    waist_yaw_to_body_zero,
)


class BodyZeroFrameTests(unittest.TestCase):
    def test_all_zero_joints_are_identity(self) -> None:
        transform = current_waist_to_body_zero_transform(
            {31: 0.0, 32: 0.0}, {51: 0.0, 52: 0.0}
        )
        np.testing.assert_allclose(transform, np.eye(4), atol=1e-12)

    def test_yaw_rotates_current_x_into_zero_y(self) -> None:
        result = waist_yaw_to_body_zero(
            [1.0, 0.0, 0.0], [0.0, np.pi / 2], [0.0, 0.0]
        )
        np.testing.assert_allclose(result, [0.0, 1.0, 0.0], atol=1e-12)

    def test_full_pose_round_trip_with_all_four_joints(self) -> None:
        pose = [0.32, -0.18, 0.45, 0.1, -0.2, 0.3, 0.9]
        waist = {31: 0.42, 32: -0.73}
        legs = {51: 0.31, 52: -0.86}
        zero_pose = waist_yaw_to_body_zero(pose, waist, legs)
        recovered = body_zero_to_waist_yaw(zero_pose, waist, legs)
        np.testing.assert_allclose(recovered, np.asarray(pose) / np.r_[np.ones(3), np.repeat(np.linalg.norm(pose[3:]), 4)], atol=1e-10)

    def test_string_joint_keys_are_supported(self) -> None:
        result = waist_yaw_to_body_zero(
            [0.1, 0.2, 0.3], {"31": 0.0, "32": 0.0}, {"51": 0.0, "52": 0.0}
        )
        np.testing.assert_allclose(result, [0.1, 0.2, 0.3], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
