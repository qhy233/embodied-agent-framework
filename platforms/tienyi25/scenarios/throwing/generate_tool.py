import numpy as np
import os
import sys
import time
from typing import Dict
import copy
import cv2

from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline
from scipy.spatial.transform import Rotation as scipy_R


def pose_to_homogeneous(pose):
    homogeneous_pose = np.eye(4)
    t = np.array(pose[:3])      # x, y, z
    quat = np.array(pose[3:])      # qx, qy, qz, qw
    rotation = scipy_R.from_quat(quat).as_matrix()
    homogeneous_pose[:3, :3] = rotation
    homogeneous_pose[:3, 3] = t
    return homogeneous_pose


def homogeneous_to_pose(pose_matrix):
    t = np.asarray(pose_matrix[:3, 3], dtype=float)
    quat = scipy_R.from_matrix(pose_matrix[:3, :3]).as_quat()
    return np.concatenate([t, quat])


def create_rotation_matrix(axis, angle_radians):
    axis = str(axis).lower()
    if axis not in ("x", "y", "z"):
        raise ValueError("Axis must be 'x', 'y', or 'z'")
    return scipy_R.from_euler(axis, angle_radians).as_matrix()


def generate_trajectory(
    start_pose,
    end_pose,
    waypoints=None,
    total_time=3.0,
    dt=0.01,
):
    """
    pose格式：[x, y, z, qx, qy, qz, qw]
    waypoints:
        None或[]：没有途径点
        [pose1]：一个途径点
        [pose1, pose2, ...]：多个途径点
    """
    if waypoints is None:
        waypoints = []
    # 合并所有位姿
    all_poses = [start_pose] + waypoints + [end_pose]
    all_poses = np.array(all_poses, dtype=float)
    xyz_points = all_poses[:, :3]
    quat_points = all_poses[:, 3:]
    segment_count = len(all_poses) - 1
    # 保证生成的轨迹包含每个途径点
    steps_per_segment = max(
        1,
        int(np.ceil(total_time / dt / segment_count)),
    )
    total_steps = steps_per_segment * segment_count + 1
    # 每个位姿对应的轨迹进度
    raw_key_times = np.linspace(0, 1, len(all_poses))
    # 平滑进度，保证起点和终点速度为0
    key_times = (
        3 * raw_key_times**2
        - 2 * raw_key_times**3
    )
    # XYZ平滑曲线
    xyz_spline = CubicSpline(
        key_times,
        xyz_points,
        bc_type="natural",
    )
    # 四元数平滑曲线
    rotations = Rotation.from_quat(quat_points)
    rotation_spline = RotationSpline(key_times, rotations)
    trajectory = []
    for progress in np.linspace(0, 1, total_steps):
        smooth_progress = (
            3 * progress**2
            - 2 * progress**3
        )
        xyz = xyz_spline(smooth_progress)
        quat = rotation_spline(smooth_progress).as_quat()
        pose = np.concatenate([xyz, quat])
        trajectory.append(pose)
    return trajectory


def move_along_axis(pose, axis, distance):
    if len(pose) == 7:
        pose_matrix = pose_to_homogeneous(pose)
    elif len(pose) == 4:
        pose_matrix = pose
    else:
        raise ValueError("Pose must be an arrow, homogeneous pose")
    # pose_matrix = pose_to_homogeneous(pose)
    # 提取旋转矩阵部分（3x3），表示物品姿态
    R = pose_matrix[:3, :3]

    # 根据选择的轴，提取相应的方向向量
    if axis == 'x':
        direction_vector = R[:, 0]  # 物品自身坐标系的x轴
    elif axis == 'y':
        direction_vector = R[:, 1]  # 物品自身坐标系的y轴
    elif axis == 'z':
        direction_vector = R[:, 2]  # 物品自身坐标系的z轴
    else:
        raise ValueError("Axis must be 'x', 'y', or 'z'")

    # 计算移动向量，沿着指定轴的反方向移动
    translation_vector = distance * direction_vector

    # 更新位姿矩阵中的平移部分
    new_pose_matrix = pose_matrix.copy()
    new_pose_matrix[:3, 3] += translation_vector  # 更新平移部分

    return new_pose_matrix

def move_along_axis_in_base(pose_in_base, axis, distance):
    if len(pose_in_base) == 7:
        pose_in_base = pose_to_homogeneous(pose_in_base)
    elif len(pose_in_base) == 4:
        pose_in_base = pose_in_base
    else:
        raise ValueError("Pose must be an arrow, homogeneous pose")
    axis_map = {'x': np.array([1, 0, 0]),
                'y': np.array([0, 1, 0]),
                'z': np.array([0, 0, 1])}
    translation = pose_in_base[:3, 3]

    move_vector = axis_map[axis] * distance
    new_translation = translation + move_vector
    new_pose_in_base = np.eye(4)
    new_pose_in_base[:3, 3] = new_translation
    new_pose_in_base[:3, :3] = pose_in_base[:3, :3]
    return new_pose_in_base


def rotate_pose(pose, axis, angle_degrees):
    if len(pose) == 7:
        pose = pose_to_homogeneous(pose)
    elif len(pose) == 4:
        pose = pose
    else:
        raise ValueError("Pose must be an arrow, homogeneous pose")
    # Extract rotation and translation components
    angle_radians = np.deg2rad(angle_degrees)

    R = pose[:3, :3]
    t = pose[:3, 3]

    # Create the rotation matrix
    R_new = create_rotation_matrix(axis, angle_radians)

    # Rotate the original rotation matrix
    R_rotated = R @ R_new

    # Construct the new pose matrix
    new_pose = np.eye(4)
    new_pose[:3, :3] = R_rotated
    new_pose[:3, 3] = t

    return new_pose

def rotate_pose_in_base(base_pose, axis, angle_degrees):
    if len(base_pose) == 7:
        base_pose = pose_to_homogeneous(base_pose)
    elif len(base_pose) == 4:
        base_pose = base_pose
    else:
        raise ValueError("Pose must be an arrow, homogeneous pose")
    pose_r = base_pose[:3, :3]
    pose_t = base_pose[:3, 3]

    angle_degrees = np.radians(angle_degrees)
    c, s = np.cos(angle_degrees), np.sin(angle_degrees)
    if axis == 'x':
         R_axis = np.array([[1, 0, 0],
                            [0, c, -s],
                            [0, s, c]])
    elif axis == 'y':
        R_axis = np.array([[c, 0, s],
                           [0, 1, 0],
                           [-s, 0, c]])
    elif axis == 'z':
        R_axis = np.array([[c, -s, 0],
                           [s, c, 0],
                           [0, 0, 1]])
    else:
        raise ValueError("Axis must be 'x', 'y', or 'z'.")
        # Update the gripper's pose
    new_pose_r = np.dot(R_axis, pose_r)
    new_pose = np.eye(4)
    new_pose[:3, :3] = new_pose_r
    new_pose[:3, 3] = pose_t
    return new_pose


def send_hand(robot_station, joints, delay=1):
    robot_station.execute_action({
        "hand": {
            "position": {
                "left": joints.copy(), "right": [0, 1000, 49, 1000, 149, 1000]
            }
        }
    })
    time.sleep(delay)

def straighten_arrow(robot_station, repeat=3):
    pose = [0, 780, 49, 49, 49, 1000]
    send_hand(robot_station, pose, 1)

    for _ in range(repeat):

        # 捏住
        pose[0] = 1000
        pose[1] = 1000
        send_hand(robot_station, pose, 1)

        # 滑动
        pose[0] = 1000
        pose[1] = 500
        send_hand(robot_station, pose, 1)

        # 复位
        pose[0] = 300 #
        pose[1] = 1000 #
        send_hand(robot_station, pose, 1)

        # 小指捏紧
        pose[5] = 1000
        send_hand(robot_station, pose, 0.3)

        for _ in range(1):
            pose[2] = 1000
            send_hand(robot_station, pose, 1)
            pose[2] = 500
            send_hand(robot_station, pose, 1)

            pose[4] = 1000
            send_hand(robot_station, pose, 1)
            pose[4] = 500
            send_hand(robot_station, pose, 1)

        pose[2] = 49
        pose[4] = 49
        send_hand(robot_station, pose, 1)

    # 8. 大拇指离开并复位
    pose[0] = 0
    pose[1] = 780
    pose[5] = 1000
    send_hand(robot_station, pose)


def get_limit_action(current_state, predicted_action, max_degree=5.0):
    """
    Clamp per-step arm joint motion so no single joint moves more than ``max_degree``.

    Args:
        current_state: Current 26-D state; first 14 dims are arm joint angles (rad).
        predicted_action: Network-predicted 26-D action.
        max_degree: Maximum allowed per-step joint change (degrees).

    Returns:
        limited_action: Action after clamping arm joint deltas.
    """
    # Convert degree limit to radians
    max_radians = np.deg2rad(max_degree)

    deta_all_state = predicted_action - current_state

    # Arm joint deltas only (first 14 dims)
    required_deltas = deta_all_state[:14]

    max_deta_joint = np.max(np.abs(required_deltas))
    if max_deta_joint < max_radians:
        return predicted_action
    else:
        ratio = max_radians / max_deta_joint

        output_sates = current_state + ratio * deta_all_state
        return output_sates


def slow_motion(station, data, step=50):
    obs = station.get_obs()
    for slow_num in range(step):
        data_limited=copy.deepcopy(data)
        arm_pose_limit_left = get_limit_action(obs['arm_joints']['left'], data['arm']['position']['left'], max_degree=0.5+slow_num*0.15)
        arm_pose_limit_right = get_limit_action(obs['arm_joints']['right'], data['arm']['position']['right'], max_degree=0.5+slow_num*0.15)

        data_limited['arm']['position']['left'] = arm_pose_limit_left
        data_limited['arm']['position']['right'] = arm_pose_limit_right

        obs = station.step(data_limited)
        time.sleep(0.05)

def slow_motion_single(station, left_joints=None, right_joints=None, step=50):
    if left_joints is None and right_joints is not None:
        data = {'arm': {'position': {'right': right_joints}}}
        obs = station.get_obs()
        for slow_num in range(step):
            data_limited=copy.deepcopy(data)
            arm_pose_limit_right = get_limit_action(obs['arm_joints']['right'],
                                                    data['arm']['position']['right'],
                                                    max_degree=0.5+slow_num*0.15)

            data_limited['arm']['position']['right'] = arm_pose_limit_right

            obs = station.step(data_limited)
            time.sleep(0.05)
    elif left_joints is not None and right_joints is None:
        data = {'arm': {'position': {'left': left_joints}}}
        obs = station.get_obs()
        for slow_num in range(step):
            data_limited = copy.deepcopy(data)
            arm_pose_limit_left = get_limit_action(obs['arm_joints']['left'],
                                                    data['arm']['position']['left'],
                                                    max_degree=0.5 + slow_num * 0.15)

            data_limited['arm']['position']['left'] = arm_pose_limit_left

            obs = station.step(data_limited)
            time.sleep(0.05)
    else:
        raise ValueError("left_joints and right_joints must both be None.")

if __name__ == '__main__':

    start_pose = [0.3494625985622406, -0.17097972333431244, 0.2980950176715851,
                  0.45288243889808655, -0.5577709078788757, 0.39504680037498474, 0.5724745392799377]
    end_pose = [0.39361265301704407, -0.10862784832715988, 0.37606343626976013,
                0.4530283510684967, -0.5421789288520813, 0.3894188106060028, 0.5908978581428528]

    pose_out_1 = move_along_axis(
        start_pose,
        axis='x',
        distance=0.02,
    )

    pose_out_2 = rotate_pose(start_pose, axis='x',
                angle_degrees=10)


    trajectory = generate_trajectory(
        start_pose,
        end_pose,
        waypoints=[],
        total_time=3.0, # 越大点越多
        dt=0.01,
    )

    # trajectory = generate_trajectory(
    #     start_pose,
    #     end_pose,
    #     waypoints=[middle_pose],
    #     total_time=3.0,
    #     dt=0.01,
    # )

    # trajectory = generate_trajectory(
    #     start_pose,
    #     end_pose,
    #     waypoints=[
    #         waypoint_1,
    #         waypoint_2,
    #         waypoint_3,
    #     ],
    #     total_time=5.0,
    #     dt=0.01,
    # )

    # for target_pose in trajectory:
    #     send_command(qp_result)
    #     time.sleep(dt)


