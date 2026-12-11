from __future__ import annotations

import math
import unittest

import numpy as np

import shop_runtime as runtime
import agent


pipeline_agent = str(runtime.PIPELINE_ROOT / "agent")
if pipeline_agent not in agent.__path__:
    agent.__path__.append(pipeline_agent)

from agent.tcp_forward import (  # noqa: E402
    build_grasp_waypoints,
    build_linear_waypoints,
    forward_axis_in_waist,
    plan_grasp_geometry,
)


class TcpForwardGeometryTest(unittest.TestCase):
    def test_identity_tcp_uses_local_minus_z(self):
        pose = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        np.testing.assert_allclose(
            forward_axis_in_waist(pose),
            [0.0, 0.0, -1.0],
            atol=1e-12,
        )

    def test_rotated_tcp_maps_local_minus_z_into_waist(self):
        half = math.sqrt(0.5)
        pose = [0.0, 0.0, 0.0, 0.0, -half, 0.0, half]
        np.testing.assert_allclose(
            forward_axis_in_waist(pose),
            [1.0, 0.0, 0.0],
            atol=1e-12,
        )

    def test_geometry_reconstructs_standoff_target(self):
        pose = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        geometry = plan_grasp_geometry(
            pose,
            [0.10, 0.20, -0.50],
            0.10,
        )
        np.testing.assert_allclose(geometry.desired_tcp_xyz, [0.10, 0.20, -0.40])
        np.testing.assert_allclose(geometry.lateral_delta, [0.10, 0.20, 0.0])
        self.assertAlmostEqual(geometry.forward_distance_m, 0.40)
        reconstructed = (
            geometry.lateral_target_xyz
            + geometry.forward_waist * geometry.forward_distance_m
        )
        np.testing.assert_allclose(reconstructed, geometry.desired_tcp_xyz)

    def test_waypoints_are_five_mm_and_preserve_orientation(self):
        pose = [0.1, 0.2, 0.3, 0.1, 0.2, 0.3, 0.9]
        waypoints = build_linear_waypoints(pose, [0.012, 0.0, 0.0], 0.005)
        self.assertEqual(len(waypoints), 3)
        np.testing.assert_allclose(waypoints[-1][:3], [0.112, 0.2, 0.3])
        for waypoint in waypoints:
            np.testing.assert_allclose(waypoint[3:], pose[3:])

    def test_combined_path_ends_at_desired_tcp(self):
        pose = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        geometry = plan_grasp_geometry(pose, [0.01, 0.02, -0.08], 0.02)
        waypoints = build_grasp_waypoints(pose, geometry, 0.005)
        self.assertGreater(len(waypoints), 1)
        np.testing.assert_allclose(waypoints[-1][:3], geometry.desired_tcp_xyz)


if __name__ == "__main__":
    unittest.main()
