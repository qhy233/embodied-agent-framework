from pathlib import Path
from feather_vision import get_feather_uvd
import time
from arm_motion import direct_act_tcp, direct_act_joints
from generate_tool import homogeneous_to_pose, move_along_axis, move_along_axis_in_base, rotate_pose, straighten_arrow, rotate_pose_in_base, \
    generate_trajectory, slow_motion
from deproject import deproject_uvd
import numpy as np
import settings
init_pose_xyzw = [-0.06529764, -0.7558975 , -0.14029339, 0.6361391]
# 识别不到箭羽时的兜底抓取点（腰系 XYZ）
_FALLBACK_ARROW = np.array([0.49221, 0.22884, 0.41424])


def detect_feather_arrow(robot_station, output_dir: Path, det_num: int = 4) -> list:
    """准备左手姿态，视觉识别箭羽位置。返回箭XYZ坐标。

    识别失败时退回固定兜底点，保证流程不中断。
    """
    robot_station.execute_action(
        {"hand": {"position": {"left": [120, 780, 49, 49, 0, 0]}}})
    time.sleep(2)

    print("STATE Grasp", flush=True)
    print('******detection******')
    try:
        uvd = get_feather_uvd(
            robot_station, output_dir=output_dir / f"feather", count=det_num
        )
        arrow = deproject_uvd(robot_station, uvd)[:3]
    except RuntimeError as error:
        arrow = _FALLBACK_ARROW.copy()
        print(f'箭羽识别失败，使用兜底抓取点：{error}', flush=True)
    print('arrow:', arrow)
    return arrow


def do_grasp(robot_station, arrow: list) -> None:
    direct_act_joints(robot_station, "left", settings.PRESETS["ready"]["left_arm"])

    observations = robot_station.get_obs()
    left_tcp_pose = observations['arm_pose']['left']

    # motion_controller.activate_controllers(["endpose_single_arm_qp_L_controller"], via_http=True, timeout_sec=3.0)
    # input("Execute approach waypoint 1")

    arrow[2] = arrow[2] - 0.085
    grasp_pose = [arrow[0], arrow[1], arrow[2],
                  init_pose_xyzw[0], init_pose_xyzw[1],
                  init_pose_xyzw[2], init_pose_xyzw[3]]

    # grasp_pose_pre = rotate_pose_in_base(np.asarray(grasp_pose), axis='x', angle_degrees=-20)
    # grasp_pose_pre = rotate_pose(np.asarray(grasp_pose_pre), axis='y', angle_degrees=20)
    #
    grasp_pose = move_along_axis(grasp_pose, axis='z', distance=0.07)
    grasp_pose = move_along_axis(grasp_pose, axis='y', distance=0.055)
    grasp_pose = homogeneous_to_pose(grasp_pose)

    grasp_pose_pre = move_along_axis(grasp_pose, axis='z', distance=0.15)
    grasp_pose_pre = move_along_axis(grasp_pose_pre, axis='y', distance=0.05)
    grasp_pose_pre = homogeneous_to_pose(grasp_pose_pre)

    grasp_pose_wait = move_along_axis(grasp_pose, axis='z', distance=0.02)
    grasp_pose_wait = move_along_axis(grasp_pose_wait, axis='y', distance=0.0)
    grasp_pose_wait = homogeneous_to_pose(grasp_pose_wait)

    print('grasp_pose_pre:', grasp_pose_pre, type(grasp_pose_pre))
    # input("grasp_pose_pre")

    dt = 0.05
    trajectory = generate_trajectory(
        left_tcp_pose,
        grasp_pose_wait.tolist(),
        waypoints=[grasp_pose_pre.tolist()],
        total_time=2.5,
        dt=dt,
    )

    direct_act_tcp(robot_station, "left", trajectory, offset=[0.0, 0.0, 0.0], timeout_s=20.0)

    time.sleep(0.1)

    dt = 0.05
    trajectory = generate_trajectory(
        grasp_pose_wait.tolist(),
        grasp_pose.tolist(),
        waypoints=[],
        total_time=2.0,
        dt=dt,
    )
    direct_act_tcp(robot_station, "left", trajectory, offset=[0.0, 0.0, 0.0], timeout_s=20.0)
    time.sleep(0.5)

    # 执行抓取
    # robot_station.execute_action(
    #     {"hand": {"position": {"left": [0, 780, 49, 49, 0, 0], "right": [0, 1000, 49, 1000, 149, 1000]}}})
    # time.sleep(1.0)

    robot_station.execute_action(
        {"hand": {"position": {"left": [1000, 780, 49, 49, 0, 0]}}})
    time.sleep(1.0)


    observations = robot_station.get_obs()
    left_tcp_pose = observations['arm_pose']['left']

    grasp_pose_back1 = move_along_axis_in_base(grasp_pose, axis='z', distance=0.3)
    grasp_pose_back1 = move_along_axis_in_base(grasp_pose_back1, axis='x', distance=0.01)

    grasp_pose_back1 = homogeneous_to_pose(grasp_pose_back1)

    grasp_pose_back2 = move_along_axis_in_base(grasp_pose_back1, axis='x', distance=-0.1)
    grasp_pose_back2 = homogeneous_to_pose(grasp_pose_back2)

    # input('抬')

    dt = 0.05
    trajectory = generate_trajectory(
        left_tcp_pose,
        grasp_pose_back2.tolist(),
        waypoints=[grasp_pose_back1.tolist()],
        total_time=2.0,
        dt=dt,
    )

    direct_act_tcp(robot_station, "left", trajectory, offset=[0.0, 0.0, 0.0], timeout_s=30.0)

    time.sleep(2.0)

    robot_station.execute_action(
        {"body": {"height": [settings.TASK["grasp"]["body_height_extract"]]}}
    )
    time.sleep(5)



    # # input('********')
    # direct_act_joints(robot_station, "left", [-2.2252, 0.6, -1.0025, -1.2, 2.3, 1, -0.5], timeout_s=30.0)
    # robot_station.execute_action(
    #     {"hand": {"position": {"left": [0, 780, 49, 49, 49, 1000]}}})

    # direct_act_joints(robot_station, "left", [-2.2252, 0.3275, -1.0025, -0.8495, 1.6896, 0.700, -0.3423], timeout_s=30.0)

    # 左手恢复 prepare 手势

    # straighten_arrow(robot_station, repeat=2)
    # input('结束')