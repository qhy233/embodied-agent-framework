import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leg_coordinates import motors_to_model, model_to_motors, validate_model, describe, preview_raw_step


class LegCoordinateTests(unittest.TestCase):
    def test_real_feedback_maps_inside_model_limits(self):
        raw = list(map(math.radians, [-39.245, 38.876]))
        q = validate_model(motors_to_model(raw))
        self.assertAlmostEqual(math.degrees(q[0]), 38.876)
        self.assertAlmostEqual(math.degrees(q[1]), -78.121)
        for a, b in zip(raw, model_to_motors(q)):
            self.assertAlmostEqual(a, b)

    def test_independent_old_limits_miss_coupled_violation(self):
        # Both raw values fit the old per-ID table, but second = 70 deg.
        raw = list(map(math.radians, [50., -20.]))
        with self.assertRaisesRegex(ValueError, 'second_leg'):
            validate_model(motors_to_model(raw))

    def test_model_limit_corners_round_trip(self):
        for first in [-24., 52.]:
            for second in [-100., 29.]:
                q = tuple(map(math.radians, [first, second]))
                raw = model_to_motors(q)
                got = validate_model(motors_to_model(raw))
                for a, b in zip(q, got):
                    self.assertAlmostEqual(a, b)

    def test_motor52_changes_both_model_joints(self):
        result = preview_raw_step(list(map(math.radians, [-39., 39.])), 52, .1)
        self.assertFalse(result['sent'])
        self.assertAlmostEqual(result['model_delta_deg'][0], .1)
        self.assertAlmostEqual(result['model_delta_deg'][1], -.1)
        self.assertEqual(result['upper_body_pitch_change_deg_if_waist_fixed'], 0.)

    def test_conditional_limits_and_outward_step(self):
        raw = model_to_motors(tuple(map(math.radians, [52., -78.])))
        report = describe(raw)
        self.assertAlmostEqual(report['conditional_motor_ranges_deg']['52_with_51_fixed'][1], 52.)
        with self.assertRaisesRegex(ValueError, 'first_leg'):
            preview_raw_step(raw, 52, .1)

    def test_invalid_or_large_previews_are_rejected(self):
        for value in [True, float('nan'), float('inf')]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                motors_to_model([value, 0.])
        for delta in [.2, 0., True, float('nan')]:
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                preview_raw_step([0., 0.], 51, delta)


if __name__ == '__main__':
    unittest.main()
