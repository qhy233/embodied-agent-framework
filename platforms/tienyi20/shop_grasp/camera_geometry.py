"""Bind a water/product camera result to the transform recorded at image capture."""
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import observation


def check_capture_stationary(before, after, settings):
    """Water workflow's stationary bracket, for sensors with a different clock."""
    delta = np.linalg.inv(np.asarray(before)) @ np.asarray(after)
    distance = float(np.linalg.norm(delta[:3,3]))
    angle = math.degrees(Rotation.from_matrix(delta[:3,:3]).magnitude())
    if distance > settings['capture_translation_change_m'] or angle > settings['capture_rotation_change_deg']:
        raise RuntimeError(f'采图期间相机安装位姿变化: {distance*1000:.1f} mm, {angle:.2f}°；请静止后重新采集')
    return {'translation_change_m':distance,'rotation_change_deg':angle}


def camera_result_to_base(result, *, base_mount_at_capture, calibration, base_frame='base_footprint'):
    """Use T_base_mount and that camera's existing T_mount_camera, both in metres.

    The caller records base_mount_at_capture with the image, before slow detection.
    This function neither reads current TF nor invokes recognition or robot motion.
    """
    if result.get('camera_frame') != calibration['camera_frame']:
        raise ValueError('识别结果 camera_frame 与所用手眼标定不一致')
    base_mount = np.asarray(base_mount_at_capture, dtype=float)
    mount_camera = np.asarray(calibration['T_mount_camera'], dtype=float)
    for matrix in (base_mount, mount_camera):
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError('采图位姿与手眼外参必须为有限 4×4 齐次矩阵')
    payload = {**result, 'base_frame':base_frame,
               'T_base_camera_at_capture':(base_mount @ mount_camera).tolist()}
    target = observation({'status':result['status'], 'camera_xyz_m':result['camera_xyz_m'],
                          'T_base_camera_at_capture':payload['T_base_camera_at_capture'],
                          'base_frame':base_frame, 'point_kind':result.get('point_kind','object_surface')})
    return {**payload, 'wall_base_xyz_m':target['point_xyz_m']}
