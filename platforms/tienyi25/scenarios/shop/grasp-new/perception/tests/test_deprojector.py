"""Deprojector 离线接口测试，不连接 xrocs 或真实硬件。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import sys
from unittest.mock import patch

import numpy as np

AGENT_ROOT = Path(__file__).resolve().parents[3]
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

from grasp.perception import Deprojector


class _Pose:
    def __init__(self, matrix: np.ndarray) -> None:
        self._matrix = matrix

    def get_affine_matrix_m_ndarray(self) -> np.ndarray:
        return self._matrix


class _Kinematics:
    def __init__(
        self,
        head: np.ndarray,
        left: np.ndarray,
        right: np.ndarray,
    ) -> None:
        self._head = head
        self._left = left
        self._right = right
        self.head_calls = 0
        self.left_calls = 0
        self.right_calls = 0

    def get_head_pose(self, joints: np.ndarray) -> _Pose:
        self.head_calls += 1
        np.testing.assert_array_equal(joints, np.arange(3, dtype=np.float64))
        return _Pose(self._head)

    def get_left_tcp_pose(self, joints: np.ndarray) -> _Pose:
        self.left_calls += 1
        np.testing.assert_array_equal(joints, np.arange(7, dtype=np.float64))
        return _Pose(self._left)

    def get_right_tcp_pose(self, joints: np.ndarray) -> _Pose:
        self.right_calls += 1
        np.testing.assert_array_equal(joints, np.arange(7, 14, dtype=np.float64))
        return _Pose(self._right)


class _Robot:
    def __init__(self, kinematics: _Kinematics) -> None:
        self.pin_kine = kinematics


class _Station:
    def __init__(self, left: np.ndarray, right: np.ndarray) -> None:
        head = np.eye(4)
        head[:3, 3] = [0.5, 0.0, 1.0]
        self.kinematics = _Kinematics(head, left, right)
        self._robot = _Robot(self.kinematics)
        self.state_calls = 0

    def get_robot_handle(self) -> dict[str, _Robot]:
        return {"robot": self._robot}

    def get_robot_state(self) -> dict[str, dict[str, np.ndarray]]:
        self.state_calls += 1
        return {
            "head_joints": np.arange(3, dtype=np.float64),
            "arm_joints": {
                "left": np.arange(7, dtype=np.float64),
                "right": np.arange(7, 14, dtype=np.float64),
            },
        }


class DeprojectorTests(unittest.TestCase):
    def test_wrist_falls_back_when_full_state_lacks_head_joint(self) -> None:
        T_waist_right_tcp = np.eye(4)
        T_waist_right_tcp[:3, 3] = [-1.0, -2.0, -3.0]
        station = _Station(np.eye(4), T_waist_right_tcp)
        station.get_robot_state = lambda: (_ for _ in ()).throw(KeyError(1))
        with tempfile.TemporaryDirectory() as directory:
            deprojector = Deprojector(
                station,
                self._write_calibration(directory),
                "right",
            )
            with patch.object(
                deprojector,
                "_read_wrist_joints",
                return_value=np.arange(7, 14, dtype=np.float64),
            ) as read_joints:
                pose = deprojector.deproject(
                    [420.0, 290.0, 2.0],
                    face_target=False,
                )

        read_joints.assert_called_once_with()
        np.testing.assert_allclose(
            pose,
            [0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0],
        )

    @staticmethod
    def _rotation_from_xyzw(quaternion: np.ndarray) -> np.ndarray:
        x, y, z, w = quaternion
        return np.asarray(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )

    @staticmethod
    def _write_calibration(directory: str) -> Path:
        path = Path(directory) / "calibration.json"
        path.write_text(
            json.dumps(
                {
                    "cameras": {
                        "head": {
                            "image_size": [640, 480],
                            "camera_matrix": [
                                [100.0, 0.0, 320.0],
                                [0.0, 100.0, 240.0],
                                [0.0, 0.0, 1.0],
                            ],
                            "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
                            "T_mount_camera": np.eye(4).tolist(),
                        },
                        "left": {
                            "image_size": [640, 480],
                            "camera_matrix": [
                                [100.0, 0.0, 320.0],
                                [0.0, 100.0, 240.0],
                                [0.0, 0.0, 1.0],
                            ],
                            "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
                            "T_mount_camera": [
                                [1.0, 0.0, 0.0, 0.1],
                                [0.0, 1.0, 0.0, 0.2],
                                [0.0, 0.0, 1.0, 0.3],
                                [0.0, 0.0, 0.0, 1.0],
                            ],
                        },
                        "right": {
                            "image_size": [640, 480],
                            "camera_matrix": [
                                [200.0, 0.0, 320.0],
                                [0.0, 100.0, 240.0],
                                [0.0, 0.0, 1.0],
                            ],
                            "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
                            "T_mount_camera": np.eye(4).tolist(),
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
        return path

    def test_left_center_pixel_uses_left_tcp_chain(self) -> None:
        T_waist_left_tcp = np.eye(4)
        T_waist_left_tcp[:3, 3] = [1.0, 2.0, 3.0]
        station = _Station(T_waist_left_tcp, np.eye(4))
        with tempfile.TemporaryDirectory() as directory:
            pose = Deprojector(
                station,
                self._write_calibration(directory),
                "left",
            ).deproject([320.0, 240.0, 2.0])

        np.testing.assert_allclose(pose[:3], [1.1, 2.2, 5.3])
        rotation = self._rotation_from_xyzw(pose[3:])
        direction = pose[:3] - T_waist_left_tcp[:3, 3]
        np.testing.assert_allclose(
            rotation[:, 0], direction / np.linalg.norm(direction), atol=1e-7
        )
        self.assertGreater(rotation[:, 2] @ np.asarray([0.0, 0.0, 1.0]), 0.0)

    def test_right_off_center_pixel_uses_right_tcp_chain(self) -> None:
        T_waist_right_tcp = np.eye(4)
        T_waist_right_tcp[:3, 3] = [-1.0, -2.0, -3.0]
        station = _Station(np.eye(4), T_waist_right_tcp)
        with tempfile.TemporaryDirectory() as directory:
            pose = Deprojector(
                station,
                self._write_calibration(directory),
                "right",
            ).deproject([420.0, 290.0, 2.0], face_target=False)

        np.testing.assert_allclose(pose, [0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0])

    def test_batch_uses_one_robot_state_and_one_fk(self) -> None:
        T_waist_left_tcp = np.eye(4)
        T_waist_left_tcp[:3, 3] = [1.0, 2.0, 3.0]
        station = _Station(T_waist_left_tcp, np.eye(4))
        samples = np.asarray(
            [[320.0, 240.0, 2.0], [420.0, 240.0, 2.0], [320.0, 340.0, 1.0]]
        )
        with tempfile.TemporaryDirectory() as directory:
            poses = Deprojector(
                station,
                self._write_calibration(directory),
                "left",
            ).deproject_many(samples)

        np.testing.assert_allclose(
            poses[:, :3],
            [[1.1, 2.2, 5.3], [3.1, 2.2, 5.3], [1.1, 3.2, 4.3]],
        )
        np.testing.assert_allclose(np.linalg.norm(poses[:, 3:], axis=1), 1.0)
        self.assertEqual(station.state_calls, 1)
        self.assertEqual(station.kinematics.left_calls, 1)

    def test_head_projection_uses_head_fk(self) -> None:
        station = _Station(np.eye(4), np.eye(4))
        with tempfile.TemporaryDirectory() as directory:
            pose = Deprojector(
                station,
                self._write_calibration(directory),
                "head",
            ).deproject([320.0, 240.0, 2.0])

        np.testing.assert_allclose(pose[:3], [0.5, 0.0, 3.0])
        direction = pose[:3] - np.asarray([0.5, 0.0, 1.0])
        rotation = self._rotation_from_xyzw(pose[3:])
        np.testing.assert_allclose(
            rotation[:, 0], direction / np.linalg.norm(direction), atol=1e-12
        )
        self.assertEqual(station.state_calls, 1)
        self.assertEqual(station.kinematics.head_calls, 1)
        self.assertEqual(station.kinematics.left_calls, 0)


if __name__ == "__main__":
    unittest.main()
