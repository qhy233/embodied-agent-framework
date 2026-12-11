"""Real ROS transform/time types; controlled clock and TF buffer, no ROS IO."""
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from geometry_msgs.msg import TransformStamped
from rclpy.time import Time

from shop_grasp.robot import MoveItRobot


class TFFeedbackTests(unittest.TestCase):
    def setUp(self):
        config=json.loads((Path(__file__).resolve().parents[1]/'config.json').read_text())
        self.robot=MoveItRobot('right',config)
        self.robot.node=Mock()
        self.robot.node.get_clock.return_value.now.return_value=Time(seconds=100)
        self.robot.buffer=Mock()

    def sample(self,stamp_ns):
        result=TransformStamped()
        result.header.stamp=Time(nanoseconds=stamp_ns).to_msg()
        result.transform.rotation.w=1.
        return result

    def test_reported_1_point_223_seconds_is_now_accepted(self):
        self.robot.buffer.lookup_transform.return_value=self.sample(98_777_000_000)
        result=self.robot.matrix_sample('base_footprint','waist_pitch_link')
        self.assertAlmostEqual(result['age_seconds'],1.223)

    def test_stale_sample_waits_for_refresh(self):
        self.robot.buffer.lookup_transform.side_effect=[self.sample(96_000_000_000),self.sample(99_900_000_000)]
        with patch('shop_grasp.robot.time.sleep') as sleep, \
             patch('shop_grasp.robot.time.monotonic',side_effect=[0.,0.]):
            result=self.robot.matrix_sample('base_footprint','waist_pitch_link')
        sleep.assert_called_once()
        self.assertAlmostEqual(result['age_seconds'],.1)

    def test_permanently_stale_data_still_times_out(self):
        self.robot.buffer.lookup_transform.return_value=self.sample(96_000_000_000)
        with patch('shop_grasp.robot.time.monotonic',side_effect=[0.,6.]):
            with self.assertRaisesRegex(TimeoutError,'等待刷新超时'):
                self.robot.matrix_sample('base_footprint','waist_pitch_link')
