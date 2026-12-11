"""Pure 2.0 grasp geometry. Metres, XYZW, T_target_source transforms."""
import math

import numpy as np
from scipy.spatial.transform import Rotation


def transform(xyz, quaternion):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
    matrix[:3, 3] = xyz
    return matrix


def pose(matrix):
    return [*matrix[:3, 3].tolist(), *Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist()]


def observation(data):
    """Water converted point first; raw camera point requires capture-time extrinsic."""
    if 'status' in data and data['status'] not in ('ok', 'detected'):
        raise ValueError('感知未返回有效目标: '+str(data['status']))
    if 'wall_base_xyz_m' in data:
        xyz, frame = data['wall_base_xyz_m'], data.get('base_frame', 'base_footprint')
    elif 'point_xyz_m' in data:
        xyz, frame = data['point_xyz_m'], data['frame_id']
    elif 'raw_target_waist_xyz' in data:
        xyz, frame = data['raw_target_waist_xyz'], 'waist_yaw_link'
    elif 'camera_xyz_m' in data:
        if 'T_base_camera_at_capture' not in data:
            raise ValueError('camera_xyz_m 是相机点；请提供 wall_base_xyz_m，或采图时的 T_base_camera_at_capture')
        matrix = np.asarray(data['T_base_camera_at_capture'], dtype=float)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError('采图变换必须为有限 4×4 齐次矩阵')
        xyz = (matrix @ np.r_[data['camera_xyz_m'], 1.])[:3]
        frame = data.get('base_frame', 'base_footprint')
    else:
        raise ValueError('缺少物品点；water: wall_base_xyz_m，通用: point_xyz_m + frame_id')
    xyz = np.asarray(xyz, dtype=float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError('物品点必须包含三个有限米制坐标')
    kind = data.get('point_kind', 'object_surface')
    if kind not in ('object_surface', 'tcp_target'):
        raise ValueError('point_kind 必须为 object_surface 或 tcp_target')
    return {'point_xyz_m': xyz.tolist(), 'frame_id': frame, 'point_kind': kind}


def approach_geometry(target, snapshot, settings):
    current = np.asarray(snapshot['base_tcp'], dtype=float)
    point = (np.asarray(snapshot['base_input']) @ np.r_[target['point_xyz_m'], 1.])[:3]
    forward = current[:3, :3] @ np.asarray(settings['tcp_forward_local'], dtype=float)
    norm = np.linalg.norm(forward)
    if not math.isfinite(norm) or norm < 1e-8:
        raise ValueError('TCP前向向量无效')
    forward /= norm
    offset = settings['surface_to_tcp_offset_m'] if target['point_kind'] == 'object_surface' else 0.
    if not math.isfinite(offset) or offset < 0:
        raise ValueError('物品表面到TCP偏置必须为非负米制数值')
    goal = point - forward * offset
    distance = float((goal-current[:3, 3]) @ forward)
    if distance <= 0:
        raise ValueError('目标不在当前夹爪前方；请先调整预备抓取姿态或核对点含义/工具偏置')
    aligned = current.copy()
    aligned[:3, 3] = goal - distance * forward
    grasp = current.copy()
    grasp[:3, 3] = goal
    return {'align': aligned, 'grasp': grasp, 'forward_distance_m': distance,
            'surface_to_tcp_offset_m':offset,
            'object_base_xyz_m': point.tolist(), 'forward_base': forward.tolist()}


def withdrawal_geometry(base_tcp, settings):
    start = np.asarray(base_tcp, dtype=float)
    up = np.asarray(settings['up_axis_base'], dtype=float)
    norm_up = np.linalg.norm(up)
    if not math.isfinite(norm_up) or norm_up < 1e-8:
        raise ValueError('上方向量无效')
    up /= norm_up
    if any(not math.isfinite(settings[k]) or settings[k] <= 0 for k in ('lift_m','retreat_m')):
        raise ValueError('抬升及退出距离必须为正米制数值')
    forward = start[:3, :3] @ np.asarray(settings['tcp_forward_local'], dtype=float)
    horizontal = forward - float(forward @ up) * up
    norm = np.linalg.norm(horizontal)
    if norm < 1e-8:
        raise ValueError('夹爪前向与竖直方向平行，无法定义水平退出方向；请调整预备抓取姿态')
    lifted = start.copy()
    lifted[:3, 3] += settings['lift_m'] * up
    retreated = lifted.copy()
    retreated[:3, 3] -= settings['retreat_m'] * horizontal / norm
    return {'lift': lifted, 'retreat': retreated, 'retreat_axis_base': (-horizontal/norm).tolist()}


def check_arrival(expected, actual, settings):
    expected, actual = np.asarray(expected), np.asarray(actual)
    error_m = float(np.linalg.norm(expected[:3, 3]-actual[:3, 3]))
    error_deg = math.degrees(Rotation.from_matrix(expected[:3, :3].T @ actual[:3, :3]).magnitude())
    if error_m > settings['arrival_position_m'] or error_deg > settings['arrival_rotation_deg']:
        raise RuntimeError(f'实际 TCP 未满足到位要求: {error_m*1000:.1f} mm, {error_deg:.2f}°')
    return {'position_error_m': error_m, 'rotation_error_deg': error_deg}


def check_body_fixed(before, after, settings):
    delta = np.linalg.inv(np.asarray(before)) @ np.asarray(after)
    distance = float(np.linalg.norm(delta[:3, 3]))
    angle = math.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude())
    if distance > settings['body_drift_m'] or angle > settings['body_drift_deg']:
        raise RuntimeError('腰腿基准在目标锁定后发生变化；停止后续阶段并重新感知')
