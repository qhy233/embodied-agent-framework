"""Real URDF FK/IK checks, no ROS connection or hardware publishers."""
import math
import unittest

import numpy as np
import pinocchio as pin
from kinematics import Kinematics


class KinematicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.np, cls.pin, cls.kin = np, pin, Kinematics()

    def test_both_frames_and_arms_reach_small_xyz_offsets(self):
        np = self.np
        for side in ['left', 'right']:
            start = [0., .1 if side == 'left' else -.1, 0., -.3, 0., .15, 0.]
            p0, r0 = self.kin.frame(side, start)
            for frame in ['waist', 'tcp']:
                for delta in [[1.,0.,0.], [0.,1.,0.], [0.,0.,1.]]:
                    with self.subTest(side=side, frame=frame, delta=delta):
                        target, residual = self.kin.solve(side, start, delta, frame)
                        p1, r1 = self.kin.frame(side, target)
                        expected = np.array(delta)/1000
                        if frame == 'tcp': expected = r0 @ expected
                        self.assertLessEqual(np.linalg.norm((p1-p0)-expected)*1000, .101)
                        self.assertLessEqual(np.linalg.norm(self.pin.log3(r0 @ r1.T)), math.radians(.2))

    def test_tcp_solution_can_exceed_five_degrees(self):
        start = [0., .1, 0., -.3, 0., .15, 0.]
        p0, r0 = self.kin.frame('left', start)
        target, residual = self.kin.solve('left', start, [0., -20., 0.], 'waist')
        p1, r1 = self.kin.frame('left', target)
        self.assertGreater(max(abs(a-b) for a,b in zip(start, target)), math.radians(5))
        self.assertLessEqual(self.np.linalg.norm(p1-p0-self.np.array([0., -.020, 0.])), .0002)
        self.assertLessEqual(self.np.linalg.norm(self.pin.log3(r0 @ r1.T)), math.radians(.2))

    def test_oversized_and_out_of_bounds_requests_are_rejected(self):
        with self.assertRaises(ValueError):
            self.kin.solve('left', [0.]*7, [21.,0.,0.], 'waist')
        with self.assertRaises(ValueError):
            self.kin.solve('left', [0.,0.,0.,0.,0.,0.,math.radians(90)], [1.,0.,0.], 'waist')


if __name__ == '__main__':
    unittest.main()
