from __future__ import annotations

import unittest

import numpy as np

from grasp.grasp_pipeline.common.body_zero_frame import (
    body_zero_to_waist_yaw,
    waist_yaw_to_body_zero,
)
from grasp.perception.body_zero_deprojector import BodyZeroDeprojector


class _Station:
    def __init__(self) -> None:
        self.calls = 0
        self.state = {
            "waist_joints": [0.31, -0.72],
            "leg_joints": [0.26, -0.81],
            "arm_joints": {"left": [0.0] * 7, "right": [0.0] * 7},
        }

    def get_robot_state(self):
        self.calls += 1
        return self.state


class _Deprojector:
    image_size = (640, 480)

    def __init__(self) -> None:
        self.received_state = None

    def deproject(self, _sample, face_target=True, *, robot_state=None):
        self.received_state = robot_state
        return np.asarray([0.4, -0.2, 0.5, 0.0, 0.0, 0.0, 1.0])

    def deproject_many(self, samples, face_target=True, *, robot_state=None):
        self.received_state = robot_state
        pose = np.asarray([0.4, -0.2, 0.5, 0.0, 0.0, 0.0, 1.0])
        return np.tile(pose, (len(samples), 1))


def _wrapper(station: _Station) -> tuple[BodyZeroDeprojector, _Deprojector]:
    wrapper = BodyZeroDeprojector.__new__(BodyZeroDeprojector)
    inner = _Deprojector()
    wrapper._station = station
    wrapper._deprojector = inner
    wrapper.image_size = inner.image_size
    return wrapper, inner


class BodyZeroDeprojectorTests(unittest.TestCase):
    def test_deproject_uses_one_shared_state_snapshot(self) -> None:
        station = _Station()
        wrapper, inner = _wrapper(station)
        result = wrapper.deproject([100.0, 200.0, 1.0], face_target=False)
        expected = waist_yaw_to_body_zero(
            [0.4, -0.2, 0.5, 0.0, 0.0, 0.0, 1.0],
            station.state["waist_joints"],
            station.state["leg_joints"],
        )
        self.assertEqual(station.calls, 1)
        self.assertIs(inner.received_state, station.state)
        np.testing.assert_allclose(result, expected)

    def test_zero_target_converts_back_to_live_waist(self) -> None:
        station = _Station()
        wrapper, _ = _wrapper(station)
        pose_zero = [0.1, 0.2, 0.3]
        result = wrapper.to_live_waist(pose_zero)
        expected = body_zero_to_waist_yaw(
            pose_zero,
            station.state["waist_joints"],
            station.state["leg_joints"],
        )
        self.assertEqual(station.calls, 1)
        np.testing.assert_allclose(result, expected)


if __name__ == "__main__":
    unittest.main()
