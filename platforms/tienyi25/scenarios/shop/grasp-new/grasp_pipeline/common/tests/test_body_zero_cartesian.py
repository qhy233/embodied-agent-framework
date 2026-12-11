from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from grasp.grasp_pipeline.common.body_zero_cartesian import (
    move_cartesian_relative_body_zero,
)


class _Controller:
    speed = 0.05
    acceleration = 0.05
    timeout = 60.0

    def __init__(self, waist=(0.0, 0.0), legs=(0.0, 0.0)) -> None:
        self.pose = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        self.waist = list(waist)
        self.legs = list(legs)

    def get_robot_state(self):
        return {"waist_joints": self.waist, "leg_joints": self.legs}

    def get_end_effector_poses(self):
        return {"left": self.pose.copy(), "right": self.pose.copy()}


class BodyZeroCartesianTests(unittest.TestCase):
    @patch("grasp.grasp_pipeline.common.body_zero_cartesian._execute_cartesian_pose")
    def test_zero_body_z_move_at_zero_configuration(self, execute) -> None:
        controller = _Controller()
        execute.side_effect = lambda ctl, _hand, target, _motion_id: setattr(
            ctl, "pose", list(target)
        )
        next_id = move_cartesian_relative_body_zero(
            controller, "left", "z", 0.02
        )
        np.testing.assert_allclose(controller.pose[:3], [0.0, 0.0, 0.02])
        self.assertEqual(next_id, 2)

    @patch("grasp.grasp_pipeline.common.body_zero_cartesian._execute_cartesian_pose")
    def test_zero_body_x_maps_to_live_negative_y_at_positive_90_yaw(self, execute) -> None:
        controller = _Controller(waist=(0.0, np.pi / 2))
        execute.side_effect = lambda ctl, _hand, target, _motion_id: setattr(
            ctl, "pose", list(target)
        )
        move_cartesian_relative_body_zero(
            controller, "right", "x", 0.02
        )
        np.testing.assert_allclose(
            controller.pose[:3], [0.0, -0.02, 0.0], atol=1e-10
        )

    @patch("grasp.grasp_pipeline.common.body_zero_cartesian._execute_cartesian_pose")
    def test_long_move_is_segmented_in_zero_frame(self, execute) -> None:
        controller = _Controller(waist=(0.3, -0.4), legs=(0.2, -0.6))
        execute.side_effect = lambda ctl, _hand, target, _motion_id: setattr(
            ctl, "pose", list(target)
        )
        next_id = move_cartesian_relative_body_zero(
            controller,
            "left",
            "y",
            0.18,
            max_segment_m=0.08,
        )
        self.assertEqual(execute.call_count, 3)
        self.assertEqual(next_id, 4)


if __name__ == "__main__":
    unittest.main()
