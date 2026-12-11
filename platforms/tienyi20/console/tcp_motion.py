"""TCP targets in SDK waist_pitch_link coordinates; no inverse kinematics.

Translations are metres, quaternion order XYZW. The SDK supplies current TF;
MoveIt owns Cartesian interpolation, IK, trajectory timing and execution.
"""
import math

import numpy as np

from core import number


def tcp_request(side, delta_mm, coordinate_frame, settings, current_pose=None):
    if side not in ('left', 'right') or coordinate_frame not in ('waist', 'tcp'):
        raise ValueError('TCP侧别或坐标系无效')
    delta = np.asarray([number(v, 'TCP位移') / 1000 for v in delta_mm])
    if len(delta) != 3:
        raise ValueError('TCP位移需要XYZ三个分量')
    scale = float(settings['speed_scale'])
    if not math.isfinite(scale) or not 0 < scale <= 1:
        raise ValueError('MoveIt速度比例须在 (0,1] 内')
    request = {'kind': 'tcp', 'backend': 'xrocs_moveit', 'side': side,
               'group': side + '_arm', 'coordinate_frame': coordinate_frame,
               'reference_frame': 'waist_pitch_link', 'quaternion_order': 'XYZW',
               'delta_mm': (delta * 1000).tolist(), 'use_cartesian_path': True,
               'vel_scale': scale, 'acc_scale': scale * scale,
               'timeout': settings['moveit_timeout_s'], 'target_xyzw_m': None,
               'planning_checked': False}
    if current_pose is not None:
        matrix = current_pose.get_affine_matrix_m_ndarray()
        xyz_quat = current_pose.get_xyz_m_xyzw_ndarray().copy()
        offset = matrix[:3, :3] @ delta if coordinate_frame == 'tcp' else delta
        xyz_quat[:3] += offset
        if not np.isfinite(xyz_quat).all():
            raise ValueError('官方TCP反馈含无效数值')
        request['target_xyzw_m'] = xyz_quat.tolist()
    return request
