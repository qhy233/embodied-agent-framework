"""抓取流水线纯逻辑测试，不连接相机或机器人。"""

from __future__ import annotations

import unittest
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

AGENT_ROOT = Path(__file__).resolve().parents[4]
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

from grasp.grasp_pipeline.shop.grasp_pipeline import (
    execute_prepare_pose,
    validate_pose_hand,
    validate_prepare_pose_if_enabled,
)
from grasp.grasp_pipeline.common.cartesian import (
    axis_targets,
    move_cartesian_axis,
    move_cartesian_axis_segmented,
    move_cartesian_relative,
    next_axis_segment_value,
    validate_axis_steps,
)


class _MoveIt:
    def __init__(self, result):
        self.result = result

    def reach_cartesian_and_wait(self, **_kwargs):
        return self.result


class _Controller:
    speed = 0.03
    acceleration = 0.03
    timeout = 60.0

    def __init__(self, result):
        self.moveit = _MoveIt(result)

    def get_end_effector_poses(self):
        pose = [0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0]
        return {"left": pose, "right": pose}


class _RetryMoveIt:
    def __init__(self):
        self.calls = 0

    def reach_cartesian_and_wait(self, **_kwargs):
        self.calls += 1
        return (False, (0, None)) if self.calls == 1 else (True, (1, None))


class _RecordingFailedMoveIt:
    def __init__(self):
        self.cartesian_flags = []

    def reach_cartesian_and_wait(self, **kwargs):
        self.cartesian_flags.append(kwargs["use_cartesian_path"])
        return False, (0, None)


class GraspPipelineTests(unittest.TestCase):
    @patch(
        "grasp.grasp_pipeline.common.cartesian.move_cartesian_axis_segmented",
        return_value=9,
    )
    def test_relative_cartesian_uses_live_pose_and_signed_delta(self, move) -> None:
        controller = _Controller((True, (1, None)))
        next_motion_id = move_cartesian_relative(
            controller,
            "left",
            "z",
            0.02,
            motion_id=7,
            max_segment_m=0.01,
        )
        move.assert_called_once_with(
            controller,
            "left",
            "z",
            0.32,
            [0.0, 0.0, 0.0, 1.0],
            7,
            0.01,
        )
        self.assertEqual(next_motion_id, 9)

    @patch(
        "grasp.grasp_pipeline.common.cartesian.move_cartesian_axis_segmented",
        return_value=2,
    )
    def test_relative_cartesian_supports_negative_delta(self, move) -> None:
        controller = _Controller((True, (1, None)))
        move_cartesian_relative(controller, "right", "x", -0.02)
        self.assertAlmostEqual(move.call_args.args[3], 0.08)

    @patch("grasp.grasp_pipeline.shop.grasp_pipeline.load_pose")
    def test_skip_prepare_does_not_load_named_pose(self, load_pose_mock) -> None:
        validate_prepare_pose_if_enabled(True, "/missing/poses.yaml", "2", "left")
        load_pose_mock.assert_not_called()

    def test_failed_cartesian_segment_is_retried_at_shorter_distance(self) -> None:
        controller = _Controller((True, (1, None)))
        controller.moveit = _RetryMoveIt()
        tracked_pose = [0.1, 0.247, 0.3, 0.0, 0.0, 0.0, 1.0]
        controller.get_end_effector_poses = lambda: {
            "left": tracked_pose,
            "right": tracked_pose,
        }
        next_motion_id = move_cartesian_axis_segmented(
            controller,
            "left",
            "y",
            0.25,
            [0.0, 0.0, 0.0, 1.0],
            1,
            0.08,
        )
        self.assertEqual(controller.moveit.calls, 2)
        self.assertEqual(next_motion_id, 3)

    def test_fallback_order_is_segmented_then_direct_then_pose(self) -> None:
        controller = _Controller((False, (0, None)))
        controller.moveit = _RecordingFailedMoveIt()
        with self.assertRaisesRegex(
            RuntimeError,
            "segmented Cartesian, direct Cartesian and pose planning",
        ):
            move_cartesian_axis_segmented(
                controller,
                "left",
                "x",
                0.13,
                [0.0, 0.0, 0.0, 1.0],
                1,
                0.01,
                allow_pose_fallback=True,
            )
        self.assertEqual(
            controller.moveit.cartesian_flags,
            [True, True, False],
        )

    def test_final_segment_accepts_moveit_success_despite_tcp_tracking_error(self) -> None:
        controller = _Controller((True, (1, None)))
        tracked_pose = [0.1, 0.247, 0.3, 0.0, 0.0, 0.0, 1.0]
        controller.get_end_effector_poses = lambda: {
            "left": tracked_pose,
            "right": tracked_pose,
        }
        next_motion_id = move_cartesian_axis_segmented(
            controller,
            "left",
            "y",
            0.25,
            [0.0, 0.0, 0.0, 1.0],
            1,
            0.08,
        )
        self.assertEqual(next_motion_id, 2)

    def test_long_positive_axis_move_is_limited_to_eight_centimeters(self) -> None:
        self.assertAlmostEqual(next_axis_segment_value(0.204, 0.467, 0.08), 0.284)

    def test_short_final_axis_move_reaches_exact_target(self) -> None:
        self.assertAlmostEqual(next_axis_segment_value(0.444, 0.467, 0.08), 0.467)

    def test_reverse_axis_move_is_also_segmented(self) -> None:
        self.assertAlmostEqual(next_axis_segment_value(0.467, 0.204, 0.08), 0.387)

    def test_axis_targets_preserve_quaternion_and_order(self) -> None:
        current = [0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0]
        target = [0.4, 0.5, 0.6]
        self.assertEqual(
            axis_targets(current, target),
            [
                ("z", [0.1, 0.2, 0.6, 0.0, 0.0, 0.0, 1.0]),
                ("y", [0.1, 0.5, 0.6, 0.0, 0.0, 0.0, 1.0]),
                ("x", [0.4, 0.5, 0.6, 0.0, 0.0, 0.0, 1.0]),
            ],
        )

    def test_axis_limit_accepts_safe_target(self) -> None:
        validate_axis_steps([0.1, 0.2, 0.3], [0.4, 0.5, 0.6], 0.4)

    def test_axis_limit_rejects_large_target(self) -> None:
        with self.assertRaises(RuntimeError):
            validate_axis_steps([0.1, 0.2, 0.3], [0.4, 0.5, 0.6], 0.2)

    def test_pose_hand_accepts_matching_arm(self) -> None:
        validate_pose_hand(
            {"joints": {joint: 0.0 for joint in range(11, 18)}},
            "left",
            "脉动",
        )

    def test_pose_hand_rejects_wrong_arm(self) -> None:
        pose = {"joints": {joint: 0.0 for joint in range(11, 18)}}
        with self.assertRaises(RuntimeError):
            validate_pose_hand(pose, "right", "脉动")

    @patch("grasp.grasp_pipeline.shop.grasp_pipeline.subprocess.run")
    def test_prepare_uses_verified_cli(self, run) -> None:
        run.return_value.returncode = 0
        args = SimpleNamespace(speed=0.03, acceleration=0.03, timeout=60.0)
        execute_prepare_pose("脉动", "/tmp/poses.yaml", args)
        command = run.call_args.args[0]
        self.assertIn("rule_based_moveit_station.py", command[1])
        self.assertEqual(command[2:6], ["--poses-file", "/tmp/poses.yaml", "pose", "脉动"])
        self.assertEqual(command[-1], "--execute")

    def test_cartesian_accepts_integer_success_code(self) -> None:
        target = move_cartesian_axis(
            _Controller((True, (1, None))),
            "left",
            "z",
            0.25,
            [0.0, 0.0, 0.0, 1.0],
            1,
        )
        self.assertEqual(target[2], 0.25)

    def test_cartesian_rejects_integer_failure_code(self) -> None:
        with self.assertRaises(RuntimeError):
            move_cartesian_axis(
                _Controller((True, (0, None))),
                "left",
                "z",
                0.25,
                [0.0, 0.0, 0.0, 1.0],
                1,
            )


if __name__ == "__main__":
    unittest.main()
