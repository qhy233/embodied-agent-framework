"""Pose preserving IK using the actual robot's 2.0 URDF and body_yaw_link."""
from pathlib import Path
import math
import numpy as np
import pinocchio as pin
from core import GROUPS

class Kinematics:
    def __init__(self):
        self.model = pin.buildModelFromUrdf(str(Path(__file__).with_name('tianyi2.0_urdf_with_hands.urdf')))
        self.base = self.model.getFrameId('body_yaw_link')
        self.ends = {s: self.model.getFrameId(s + '_tcp_link') for s in ('left', 'right')}
        self.indices = {}
        for side, suffix in [('left', 'l'), ('right', 'r')]:
            names = [f'{part}_{suffix}_joint' for part in ['shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow_pitch', 'elbow_yaw', 'wrist_pitch', 'wrist_roll']]
            self.indices[side] = [self.model.joints[self.model.getJointId(n)].idx_q for n in names]
        if self.base >= self.model.nframes or any(i >= self.model.nframes for i in self.ends.values()):
            raise ValueError('2.0 URDF 缺少 body_yaw_link 或 TCP frame')

    def frame(self, side, values):
        q = pin.neutral(self.model)
        q[self.indices[side]] = values
        data = self.model.createData()
        pin.forwardKinematics(self.model, data, q)
        pin.updateFramePlacements(self.model, data)
        placement = data.oMf[self.base].inverse() * data.oMf[self.ends[side]]
        return np.array(placement.translation).copy(), np.array(placement.rotation).copy()

    def pose(self, side, values):
        p, r = self.frame(side, values)
        return {'xyz_mm': (p * 1000).tolist(), 'quaternion': pin.Quaternion(r).coeffs().tolist(), 'frame': 'body_yaw_link'}

    def solve(self, side, values, delta_mm, frame):
        if side not in self.indices or frame not in ('waist', 'tcp'):
            raise ValueError('无效 TCP 侧别或坐标系')
        delta = np.array(delta_mm, dtype=float) / 1000
        if not np.isfinite(delta).all() or np.linalg.norm(delta) > .020:
            raise ValueError('单次 TCP 位移不得超过 20 mm')
        start = np.array(values, dtype=float)
        p0, r0 = self.frame(side, start)
        target = p0 + (r0 @ delta if frame == 'tcp' else delta)
        idx = self.indices[side]
        specs = GROUPS[side + '_arm']['joints']
        lo = np.maximum(self.model.lowerPositionLimit[idx], np.radians([j[2] for j in specs]))
        hi = np.minimum(self.model.upperPositionLimit[idx], np.radians([j[3] for j in specs]))
        if np.any(start < lo) or np.any(start > hi):
            raise ValueError('当前关节角超出 SDK 与 URDF 的共同限位')
        lo = np.minimum(lo + math.radians(.5), start)
        hi = np.maximum(hi - math.radians(.5), start)
        q = start.copy()
        tolerance = min(.0002, max(np.linalg.norm(delta) * .1, .000001))
        for _ in range(80):
            p, r = self.frame(side, q)
            er = np.asarray(pin.log3(r0 @ r.T))
            if np.linalg.norm(target - p) <= tolerance and np.linalg.norm(er) <= math.radians(.2):
                return q.tolist(), {'position_error_mm': float(np.linalg.norm(target-p)*1000), 'orientation_error_deg': float(np.linalg.norm(er)*180/math.pi)}
            jac = np.zeros((6, 7))
            for j in range(7):
                trial = q.copy(); trial[j] += 1e-6
                pp, rr = self.frame(side, trial)
                jac[:3, j] = (pp - p) / 1e-6
                jac[3:, j] = np.asarray(pin.log3(rr @ r.T)) / 1e-6 * .2
            err = np.r_[target - p, er * .2]
            dq = .7 * jac.T @ np.linalg.solve(jac @ jac.T + .0001 * np.eye(6), err)
            q = np.clip(q + dq, lo, hi)
        raise ValueError('TCP 逆解未满足位置/姿态误差阈值，请缩小步长或更换方向')
