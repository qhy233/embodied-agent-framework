#!/usr/bin/env python3

from __future__ import annotations
import time
import math
import cv2
import numpy as np
import urllib.request
import json
from xrocs.utils.camera_utils import CameraUtils
from typing import Any
from datetime import datetime
import json
import copy
import multiprocessing
from feather_vision_pipeline_824 import camera_io, depth, draw, filter, settings, spatial_select, yolo_client

from generate_tool import homogeneous_to_pose, move_along_axis, move_along_axis_in_base, rotate_pose, straighten_arrow, rotate_pose_in_base, \
    generate_trajectory, slow_motion
from arrow_throw import throw_arrow
from config import THROW_WINDUP_RAD, THROW_RELEASE_RAD
from geometry_msgs.msg import PoseStamped


def call_start_nav(
    *,
    task_id: str,
    x: float,
    y: float,
    qx: float,
    qy: float,
    qz: float,
    qw: float,
    timeout_sec: float = 20.0,
):
    """等价于 ros2 service call /hric/nav/start_nav hric_msgs/srv/StartNav。"""
    pose = PoseStamped()
    pose.header.stamp.sec = 0
    pose.header.stamp.nanosec = 0
    pose.header.frame_id = NAV_FRAME_ID
    pose.pose.position.x = float(x)
    pose.pose.position.y = float(y)
    pose.pose.position.z = 0.0
    pose.pose.orientation.x = float(qx)
    pose.pose.orientation.y = float(qy)
    pose.pose.orientation.z = float(qz)
    pose.pose.orientation.w = float(qw)

    request = StartNav.Request()
    request.task_id = str(task_id)
    request.task_type = NAV_TASK_TYPE
    request.enable_precise_stop = True
    request.poses = [pose]

    if not start_nav_client.wait_for_service(timeout_sec=timeout_sec):
        raise RuntimeError(f"{NAV_START_SERVICE} 不可用")

    future = start_nav_client.call_async(request)
    deadline = time.monotonic() + timeout_sec
    while not future.done():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"{NAV_START_SERVICE} 调用超时")
        time.sleep(0.05)

    response = future.result()
    if response is None:
        raise RuntimeError(f"{NAV_START_SERVICE} 无响应")
    success = getattr(response, "success", True)
    message = getattr(response, "message", "")
    if success is False:
        raise RuntimeError(f"{NAV_START_SERVICE} 失败: {message or response}")
    print(f"START_NAV ok task_id={task_id} target=({x:.3f}, {y:.3f}) message={message}" ,flush=True,)
    return response

ROUNDS = 2

# go_to_ready_joints = {
#     'start':
#         {'left_arm': [0.2, 0.3, 0.0, -0.5, 0.0, 0.0, 0.0],
#          'right_arm': [0.2, -0.3, 0.0, -0.5, 0.0, 0.0, 0.0]},
#     'first':
#         {'left_arm': [1.1213, 0.3712, 0.2961, -1.2947, -0.0353, -0.5542, 0.1801],
#          'right_arm': [0.0, -0.3, -1.5, 0.0, 0.0, 0.0, 0.00]},
#     'second':
#         {'left_arm': [1.1612, 0.5, 0.79, -1.7, 0.2101, -0.4581, 0.1205],
#          'right_arm': [0, -0.2, -1.5, -2.5, 0.0, 0.0, 0.00]},
#     # 'third':
#     #     {'left_arm': [0.9, 0.2,  0.1, -2.3, 0.2, -0.35, 0.3],
#     #      'right_arm': [-1.1453, -0.3465, 0.0930, -1.7842, -0.0956, 1.0000, 0.3203]},
#     'ready':
#         {'left_arm': [0.9, 0.2,  0.1, -2.3, 0.2, -0.35, 0.3],
#          'right_arm': [-1.1453, -0.3465, 0.0930, -1.7842, -0.0956, 1.0000, 0.3203]},
# }

go_to_ready_joints = {
    'start':
        {'left_arm': [0.2, 0.3, 0.0, -0.5, 0.0, 0.0, 0.0],
         'right_arm': [0.2, -0.1, 0.0, -0.5, 0.0, 0.0, 0.0]},
    'first':
        {'left_arm': [1.1213, 0.3712, 0.2961, -1.2947, -0.0353, -0.5542, 0.1801],
         'right_arm': [0.2, -0.1, 0.0, -0.5, 0.0, 0.0, 0.0]},
    'second':
        {'left_arm': [1.1612, 0.5, 0.79, -1.7, 0.2101, -0.4581, 0.1205],
         'right_arm': [0.2, -0.1, 0.0, -0.5, 0.0, 0.0, 0.0]},
    # 'third':
    #     {'left_arm': [0.9, 0.2,  0.1, -2.3, 0.2, -0.35, 0.3],
    #      'right_arm': [-1.1453, -0.3465, 0.0930, -1.7842, -0.0956, 1.0000, 0.3203]},
    'ready':
        {'left_arm': [0.9, 0.2,  0.1, -2.3, 0.2, -0.35, 0.3],
         'right_arm': [0.2, -0.1, 0.0, -0.5, 0.0, 0.0, 0.0]},
}

init_pose_xyzw = [-0.06529764, -0.7558975 , -0.14029339, 0.6361391]



def wait_for_hand_feedback(timeout_s: float = 5.0) -> None:
    """Wait until each XROCS hand driver has cached one MotorStatus message."""
    pending = ["left", "right"]
    deadline = time.monotonic() + timeout_s
    while pending and time.monotonic() < deadline:
        for side in tuple(pending):
            if side == "left" and left_gripper_handle.get_current_joint() is not None:
                pending.remove(side)
            elif side == "right" and right_gripper_handle.get_current_joint() is not None:
                pending.remove(side)
        if pending:
            time.sleep(0.1)

    if pending:
        joined = ", ".join(sorted(pending))
        raise RuntimeError(
            f"hand feedback not ready after {timeout_s:.1f}s: {joined};  check /left_hand/motor_status and /right_hand/motor_status")
    print(f"HAND_FEEDBACK_READY", flush=True)


# -----------------camera utils-----------------
def depth_to_meters(depth: np.ndarray) -> np.ndarray:
    """毫米深度（uint16 或大数值）统一转成米制 float32。"""
    values = np.asarray(depth)
    if values.dtype == np.uint16 or (values.size and float(np.nanmax(values)) > 20.0):
        return values.astype(np.float32) / 1000.0
    return values.astype(np.float32)


def read_head_rgbd():
    """读取头部相机与头部关节反馈，返回 (BGR, 深度米, 头部关节 rad)。

    图像与关节角取自同一次观测，供后续相机系到机体系的旋转计算使用；
    """
    deadline = time.monotonic() + float(5.0)
    last_reason = "未获取到观测"
    while time.monotonic() < deadline:
        observations = robot_station.get_obs()
        encoded_color = observations.get("images", {}).get("head")
        encoded_depth = observations.get("depths", {}).get("head")
        head_joints = np.asarray(observations.get("head_joints"), dtype=float).reshape(-1)
        if encoded_color is None or encoded_depth is None:
            last_reason = "头部 RGB-D 帧不可用"
            time.sleep(0.05)
            continue
        if head_joints.size != 2 or not np.all(np.isfinite(head_joints)):
            last_reason = f"头部关节反馈无效: {head_joints!r}"
            time.sleep(0.05)
            continue
        try:
            color_rgb = CameraUtils.decode_color_image(np.asarray(encoded_color, dtype=np.uint8), output_format="rgb")
            depth = np.asarray(CameraUtils.decode_depth_image(np.asarray(encoded_depth)))
            color_rgb = np.asarray(color_rgb)
            if color_rgb.shape[:2] != depth.shape:
                raise RuntimeError(f"RGB 与深度尺寸不一致: {color_rgb.shape[:2]} vs {depth.shape}")
            color_bgr = cv2.cvtColor(color_rgb[:, :, :3], cv2.COLOR_RGB2BGR)
            return color_bgr, depth_to_meters(depth), head_joints.copy()
        except Exception as error:
            last_reason = f"{type(error).__name__}: {error}"
            time.sleep(0.05)
    raise RuntimeError(f"头部 RGB-D 读取超时: {last_reason}")


# -----------------recognize-----------------

def show(title, payload):
    print(f"\n=== {title} ===")
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


def recognize(station):
    output_dir = settings.ROOT / "lock_runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"结果目录: {output_dir}", flush=True)
    try:
        frames = yolo_client.detect_burst(station)
        show(
            "1-2 camera + yolo",
            [
                {
                    "frame": item["frame"],
                    "camera": item["camera"],
                    "yolo_json": item["yolo_json"],
                    "detections": item["detections"],
                }
                for item in frames
            ],
        )
        draw.save_frames(output_dir, frames)

        ranked, tracks = filter.rank_tracks(frames)
        show("3 filter", {"track_count": len(tracks), "ranked": ranked})
        draw.save_filter(output_dir, frames, ranked, tracks)

        spatial = depth.candidates_from_tracks(frames, tracks, ranked)
        show("4 spatial", spatial)
        draw.save_spatial(output_dir, frames, spatial)

        chosen = spatial_select.pick_target(spatial)
        show("5 chosen", chosen)
        draw.save_chosen(output_dir, frames, chosen)
        print(f"标注图: {output_dir / 'result.jpg'}", flush=True)
        return chosen
    except Exception as error:
        draw.save_error(output_dir, error)
        print(f"失败: {error}", flush=True)
        print(f"已写出的中间结果: {output_dir}", flush=True)
        raise


def move_tcp_from_current(
        side: str,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        prompt: str | None = None,
        timeout_sec: float = 30.0,
):
    """相对当前腰部系 TCP 平移，然后下发左臂或右臂末端 QP。"""
    side = str(side).strip().lower()
    if side not in ("left", "right"):
        raise ValueError(f"side 必须是 'left' 或 'right'，当前为 {side!r}")
    # if prompt is not None:
    #     input(prompt)
    observations = robot_station.get_obs()
    current_joint = observations["arm_joints"][side]
    if side == "left":
        current_tcp = np.asarray(
            pin_kine.get_left_tcp_pose(q=current_joint).get_xyz_m_xyzw_ndarray(),
            dtype=float,
        ).reshape(-1)

        current_tcp_next = copy.deepcopy(current_tcp)
        current_tcp_next[0] += dx
        current_tcp_next[1] += dy
        current_tcp_next[2] += dz

        succeeded, message = direct_mc.act_endpose_single_arm_qp_L_controller(
            from_frame="waist_pitch_link",
            to_frame="left_tcp_link",
            target=[float(value) for value in current_tcp_next],
            offset=[0.0, 0.0, 0.0],
            timeout_sec=timeout_sec)

        # dt = 0.05
        # trajectory = generate_trajectory(
        #     current_tcp.tolist(),
        #     current_tcp_next.tolist(),
        #     waypoints=[],
        #     total_time=2.0,
        #     dt=dt,
        # )
        #
        # for target_pose in trajectory:
        #     succeeded, message = direct_mc.act_endpose_single_arm_qp_L_controller(
        #         from_frame="waist_pitch_link",
        #         to_frame="left_tcp_link",
        #         target=target_pose.tolist(),
        #         offset=[0.0, 0.0, 0.0],
        #         timeout_sec=30.0,
        #     )
        #     time.sleep(dt)

    else:
        current_tcp = np.asarray(
            pin_kine.get_right_tcp_pose(q=current_joint).get_xyz_m_xyzw_ndarray(),
            dtype=float,
        ).reshape(-1)

        current_tcp_next = copy.deepcopy(current_tcp)
        current_tcp_next[0] += dx
        current_tcp_next[1] += dy
        current_tcp_next[2] += dz

        succeeded, message = direct_mc.act_endpose_single_arm_qp_R_controller(
                from_frame="waist_pitch_link",
                to_frame="right_tcp_link",
                target=[float(value) for value in current_tcp_next],
                offset=[0.0, 0.0, 0.0],
                timeout_sec=timeout_sec)

        # dt = 0.05
        # trajectory = generate_trajectory(
        #     current_tcp.tolist(),
        #     current_tcp_next.tolist(),
        #     waypoints=[],
        #     total_time=2.0,
        #     dt=dt,
        # )
        #
        # for target_pose in trajectory:
        #     succeeded, message = direct_mc.act_endpose_single_arm_qp_R_controller(
        #         from_frame="waist_pitch_link",
        #         to_frame="right_tcp_link",
        #         target=target_pose.tolist(),
        #         offset=[0.0, 0.0, 0.0],
        #         timeout_sec=30.0,
        #     )
        #     time.sleep(dt)


    # current_tcp[0] += dx
    # current_tcp[1] += dy
    # current_tcp[2] += dz
    #
    # succeeded, message = act_controller(
    #     from_frame="waist_pitch_link",
    #     to_frame=to_frame,
    #     target=[float(value) for value in current_tcp],
    #     offset=[0.0, 0.0, 0.0],
    #     timeout_sec=timeout_sec,
    # )
    time.sleep(1)
    print(
        f"move_tcp_from_current side={side} dx={dx} dy={dy} dz={dz} "
        f"succeeded={succeeded} message={message}",
        flush=True,
    )
    return current_tcp, succeeded, message


# =================== Step 1 ===================
def do_prepare() -> None:
    """取箭准备位。"""
    print("STATE Prepare", flush=True)

    wait_for_hand_feedback()
    # 双手全开
    robot_station.execute_action({"hand": {"position": {"left": [0.0], "right": [0.0]}}})
    # 向下低头看箭筒
    robot_station.execute_action({"head": {"position": [0.0, math.radians(52)]}})  # 顺序为 左右，上下

    # 双手夹持姿态
    robot_station.execute_action(
        {"hand": {"position": {"left": [120, 780, 49, 49, 0, 0], "right": [0, 1000, 49, 1000, 149, 1000]}}})

    # go_ready()

    # input("即将执行：回零，确认安全后按 Enter 继续；Ctrl+C 终止：")

def do_next_prepare() -> None:
    """取箭准备位。"""
    # input("deactivate all controllers")
    motion_controller.deactivate_all_controllers(via_http=True, timeout_sec=3.0)
    # input("disable arm")
    time.sleep(0.5)
    motion_controller.disable_arm()
    time.sleep(1.5)

    ready = {
        "arm": {"position": {"left": [], "right": []}}
    }


    left_ready = go_to_ready_joints['ready']['left_arm']
    right_ready = go_to_ready_joints['ready']['right_arm']
    ready['arm']['position']['left'] = left_ready
    ready['arm']['position']['right'] = right_ready

    slow_motion(robot_station, ready, step=60)

    # print('obs:', obs)

    time.sleep(1)
    # 4 投完切回位置环高刚度并重新使能，把手臂交还给 QP / MoveIt
    # input("set arm mode 3")
    motion_controller.set_arm_mode(3, timeout_sec=3.0)
    # input("enable arm")
    time.sleep(1)
    motion_controller.enable_arm(timeout_sec=3.0)
    time.sleep(2)

def grasp_joints():
    motion_controller.deactivate_all_controllers(via_http=True, timeout_sec=3.0)
    time.sleep(0.5)
    motion_controller.disable_arm()
    time.sleep(1.5)

    ready = {
        "arm": {"position": {"left": [], "right": []}}
    }

    left_ready = go_to_ready_joints['ready']['left_arm']
    right_ready = go_to_ready_joints['ready']['right_arm']
    ready['arm']['position']['left'] = left_ready
    ready['arm']['position']['right'] = right_ready

    slow_motion(robot_station, ready, step=20)

    time.sleep(1)
    # 4 投完切回位置环高刚度并重新使能，把手臂交还给 QP / MoveIt
    motion_controller.set_arm_mode(3, timeout_sec=3.0)
    time.sleep(0.5)
    motion_controller.enable_arm(timeout_sec=3.0)
    time.sleep(1)


def init_ready():
    # 双手夹持姿态
    # 向下低头看箭筒
    # robot_station.execute_action({"head": {"position": [0.0, math.radians(52)]}})  # 顺序为 左右，上下

    robot_station.execute_action(
        {"hand": {"position": {"left": [120, 780, 49, 49, 0, 0], "right": [0, 1000, 49, 1000, 149, 1000]}}})


    # input("deactivate all controllers")
    motion_controller.deactivate_all_controllers(via_http=True, timeout_sec=3.0)
    time.sleep(0.5)
    motion_controller.disable_arm()
    time.sleep(1.5)

    second = {
        "arm": {"position": {"left": [], "right": []}}
    }
    ready = {
        "arm": {"position": {"left": [], "right": []}}
    }

    left_second = go_to_ready_joints['second']['left_arm']
    right_second = go_to_ready_joints['second']['right_arm']
    second['arm']['position']['left'] = left_second
    second['arm']['position']['right'] = right_second

    left_ready = go_to_ready_joints['ready']['left_arm']
    right_ready = go_to_ready_joints['ready']['right_arm']
    ready['arm']['position']['left'] = left_ready
    ready['arm']['position']['right'] = right_ready

    # slow_motion(robot_station, second, step=100)
    slow_motion(robot_station, ready, step=100)

    time.sleep(1)
    # 4 投完切回位置环高刚度并重新使能，把手臂交还给 QP / MoveIt
    motion_controller.set_arm_mode(3, timeout_sec=3.0)
    time.sleep(0.5)
    motion_controller.enable_arm(timeout_sec=3.0)
    time.sleep(2)

def go_ready():
    # input("deactivate all controllers")
    motion_controller.deactivate_all_controllers(via_http=True, timeout_sec=3.0)
    # input("disable arm")
    time.sleep(0.5)
    motion_controller.disable_arm()
    time.sleep(1.5)

    start = {
        "arm": {"position": {"left": [], "right": []}}}
    first = {
        "arm": {"position": {"left": [], "right": []}}
    }
    second = {
        "arm": {"position": {"left": [], "right": []}}
    }
    # third = {
    #     "arm": {"position": {"left": [], "right": []}}
    # }
    ready = {
        "arm": {"position": {"left": [], "right": []}}
    }

    left_start = go_to_ready_joints['start']['left_arm']
    right_start = go_to_ready_joints['start']['right_arm']
    start['arm']['position']['left'] = left_start
    start['arm']['position']['right'] = right_start

    left_first = go_to_ready_joints['first']['left_arm']
    right_first = go_to_ready_joints['first']['right_arm']
    first['arm']['position']['left'] = left_first
    first['arm']['position']['right'] = right_first

    left_second = go_to_ready_joints['second']['left_arm']
    right_second = go_to_ready_joints['second']['right_arm']
    second['arm']['position']['left'] = left_second
    second['arm']['position']['right'] = right_second

    # left_third = go_to_ready_joints['third']['left_arm']
    # right_third = go_to_ready_joints['third']['right_arm']
    # third['arm']['position']['left'] = left_third
    # third['arm']['position']['right'] = right_third

    left_ready = go_to_ready_joints['ready']['left_arm']
    right_ready = go_to_ready_joints['ready']['right_arm']
    ready['arm']['position']['left'] = left_ready
    ready['arm']['position']['right'] = right_ready

    # time.sleep(1)
    slow_motion(robot_station, start, step=110)
    slow_motion(robot_station, first, step=60)
    slow_motion(robot_station, second, step=60)
    slow_motion(robot_station, ready, step=60)

    # print('obs:', obs)

    robot_station.execute_action(
        {"hand": {"position": {"left": [120, 780, 49, 49, 0, 0], "right": [0, 1000, 49, 1000, 149, 1000]}}})

    time.sleep(1)
    # 4 投完切回位置环高刚度并重新使能，把手臂交还给 QP / MoveIt
    # input("set arm mode 3")
    motion_controller.set_arm_mode(3, timeout_sec=3.0)
    # input("enable arm")
    time.sleep(1)
    motion_controller.enable_arm(timeout_sec=3.0)
    time.sleep(2)

def left_arm_hold():
    # input("deactivate all controllers")
    motion_controller.deactivate_all_controllers(via_http=True, timeout_sec=3.0)
    # input("disable arm")
    time.sleep(0.5)
    motion_controller.disable_arm()
    time.sleep(1.5)

    start = {
        "arm": {"position": {"left": [], "right": []}}}
    first = {
        "arm": {"position": {"left": [], "right": []}}
    }
    second = {
        "arm": {"position": {"left": [], "right": []}}
    }
    ready = {
        "arm": {"position": {"left": [], "right": []}}
    }

    left_start = go_to_ready_joints['start']['left_arm']
    right_start = go_to_ready_joints['start']['right_arm']
    start['arm']['position']['left'] = left_start
    start['arm']['position']['right'] = right_start

    left_first = go_to_ready_joints['first']['left_arm']
    right_first = go_to_ready_joints['first']['right_arm']
    first['arm']['position']['left'] = left_first
    first['arm']['position']['right'] = right_first

    left_second = go_to_ready_joints['second']['left_arm']
    right_second = go_to_ready_joints['second']['right_arm']
    second['arm']['position']['left'] = left_second
    second['arm']['position']['right'] = right_second

    left_ready = go_to_ready_joints['ready']['left_arm']
    right_ready = go_to_ready_joints['ready']['right_arm']
    ready['arm']['position']['left'] = left_ready
    ready['arm']['position']['right'] = right_ready

    # time.sleep(1)
    slow_motion(robot_station, second, step=80)
    slow_motion(robot_station, ready, step=50)

    ready_2 = [0.9, 0.2, 0.1, -2.3, 0.2, -0.35, 0.9]
    slow_motion(robot_station, ready_2, step=30)

    robot_station.execute_action(
        {"hand": {"position": {"left": [0, 900, 900, 900, 900, 900], "right": [660, 1000, 1000, 1000, 1000, 1000]}}})

    # print('obs:', obs)

    time.sleep(1)
    # 4 投完切回位置环高刚度并重新使能，把手臂交还给 QP / MoveIt
    # input("set arm mode 3")
    motion_controller.set_arm_mode(3, timeout_sec=3.0)
    # input("enable arm")
    time.sleep(1)
    motion_controller.enable_arm(timeout_sec=3.0)
    time.sleep(2)

def go_home_reverse():
    # input("deactivate all controllers")
    motion_controller.deactivate_all_controllers(via_http=True, timeout_sec=3.0)
    # input("disable arm")
    time.sleep(0.5)
    motion_controller.disable_arm()
    time.sleep(1.5)

    start = {
        "arm": {"position": {"left": [], "right": []}}}
    first = {
        "arm": {"position": {"left": [], "right": []}}
    }
    second = {
        "arm": {"position": {"left": [], "right": []}}
    }
    # third = {
    #     "arm": {"position": {"left": [], "right": []}}
    # }
    ready = {
        "arm": {"position": {"left": [], "right": []}}
    }

    left_start = go_to_ready_joints['start']['left_arm']
    right_start = go_to_ready_joints['start']['right_arm']
    start['arm']['position']['left'] = left_start
    start['arm']['position']['right'] = right_start

    left_first = go_to_ready_joints['first']['left_arm']
    right_first = go_to_ready_joints['first']['right_arm']
    first['arm']['position']['left'] = left_first
    first['arm']['position']['right'] = right_first

    left_second = go_to_ready_joints['second']['left_arm']
    right_second = go_to_ready_joints['second']['right_arm']
    second['arm']['position']['left'] = left_second
    second['arm']['position']['right'] = right_second

    # left_third = go_to_ready_joints['third']['left_arm']
    # right_third = go_to_ready_joints['third']['right_arm']
    # third['arm']['position']['left'] = left_third
    # third['arm']['position']['right'] = right_third

    left_ready = go_to_ready_joints['ready']['left_arm']
    right_ready = go_to_ready_joints['ready']['right_arm']
    ready['arm']['position']['left'] = left_ready
    ready['arm']['position']['right'] = right_ready

    # slow_motion(robot_station, ready, step=50)
    # input("third")
    # slow_motion(robot_station, third, step=50)
    slow_motion(robot_station, second, step=110)
    slow_motion(robot_station, first, step=60)
    slow_motion(robot_station, start, step=50)

    time.sleep(1)
    # 4 投完切回位置环高刚度并重新使能，把手臂交还给 QP / MoveIt
    # input("set arm mode 3")
    motion_controller.set_arm_mode(3, timeout_sec=3.0)
    # input("enable arm")
    time.sleep(0.5)
    motion_controller.enable_arm(timeout_sec=3.0)
    time.sleep(2)


def do_grasp() -> None:

    # init_ready()
    # robot_station.execute_action({"head": {"position": [0.0, math.radians(52)]}})  # 顺序为 左右，上下
    robot_station.execute_action(
        {"hand": {"position": {"left": [120, 780, 49, 49, 0, 0], "right": [0, 1000, 49, 1000, 149, 1000]}}})
    time.sleep(2)

    """视觉取箭。待接。"""
    print("STATE Grasp", flush=True)
    input('******detection******')
    chosen = recognize(robot_station)
    print(f"The result of recognition is: {chosen}")

    arrow = chosen["grasp"]["arrow_point_waist_pitch_link_m"]

    print('arrow:',arrow)

    observations = robot_station.get_obs()
    left_tcp_pose = observations['arm_pose']['left']

    motion_controller.activate_controllers(["endpose_single_arm_qp_L_controller"], via_http=True, timeout_sec=3.0)
    # input("Execute approach waypoint 1")

    arrow[2] = arrow[2] - 0.08
    grasp_pose = [arrow[0], arrow[1], arrow[2],
                  init_pose_xyzw[0], init_pose_xyzw[1],
                  init_pose_xyzw[2], init_pose_xyzw[3]]

    # grasp_pose_pre = rotate_pose_in_base(np.asarray(grasp_pose), axis='x', angle_degrees=-20)
    # grasp_pose_pre = rotate_pose(np.asarray(grasp_pose_pre), axis='y', angle_degrees=20)
    #
    grasp_pose = move_along_axis(grasp_pose, axis='z', distance=0.04)
    grasp_pose = move_along_axis(grasp_pose, axis='y', distance=0.03)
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
        total_time=3.0,
        dt=dt,
    )

    for target_pose in trajectory:
        succeeded, message = direct_mc.act_endpose_single_arm_qp_L_controller(
            from_frame="waist_pitch_link",
            to_frame="left_tcp_link",
            target=target_pose.tolist(),
            offset=[0.0, 0.0, 0.0],
            timeout_sec=20.0,
        )
        time.sleep(dt)

    time.sleep(0.1)

    dt = 0.05
    trajectory = generate_trajectory(
        grasp_pose_wait.tolist(),
        grasp_pose.tolist(),
        waypoints=[],
        total_time=2.0,
        dt=dt,
    )
    for target_pose in trajectory:
        succeeded, message = direct_mc.act_endpose_single_arm_qp_L_controller(
            from_frame="waist_pitch_link",
            to_frame="left_tcp_link",
            target=target_pose.tolist(),
            offset=[0.0, 0.0, 0.0],
            timeout_sec=20.0,
        )
        time.sleep(dt)
    time.sleep(0.5)

    # 执行抓取
    # robot_station.execute_action(
    #     {"hand": {"position": {"left": [0, 780, 49, 49, 0, 0], "right": [0, 1000, 49, 1000, 149, 1000]}}})
    # time.sleep(1.0)

    robot_station.execute_action(
        {"hand": {"position": {"left": [1000, 780, 49, 49, 0, 0], "right": [0, 1000, 49, 1000, 149, 1000]}}})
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

    for target_pose in trajectory:
        succeeded, message = direct_mc.act_endpose_single_arm_qp_L_controller(
            from_frame="waist_pitch_link",
            to_frame="left_tcp_link",
            target=target_pose.tolist(),
            offset=[0.0, 0.0, 0.0],
            timeout_sec=30.0,
        )
        time.sleep(dt)

    time.sleep(2.0)

    # 左胳膊回到固定关节角度
    direct_mc.act_jointspace_arm_L_controller(target=[-2.5, 1.5, -1.3, -2, 1.9896, 1.0000, -0.3423], timeout_sec=30.0)

    # 执行抓取
    robot_station.execute_action(
        {"hand": {"position": {"left": [1000, 780, 49, 49, 1000, 0], "right": [0, 1000, 49, 1000, 149, 1000]}}})
    time.sleep(1.0)

    # 执行抓取
    robot_station.execute_action(
        {"hand": {"position": {"left": [1000, 780, 49, 49, 1000, 1000], "right": [0, 1000, 49, 1000, 149, 1000]}}})
    time.sleep(1.0)

    robot_station.execute_action(
        {"hand": {"position": {"left": [1000, 780, 49, 49, 49, 1000], "right": [0, 1000, 49, 1000, 149, 1000]}}})
    robot_station.execute_action(
        {"hand": {"position": {"left": [0, 780, 49, 49, 49, 1000], "right": [0, 1000, 49, 1000, 149, 1000]}}})
    time.sleep(1.0)

    # input('********')
    direct_mc.act_jointspace_arm_L_controller(target=[-2.2252, 0.6, -1.0025, -1.2, 2.3, 1, -0.5],
                                              timeout_sec=30.0)
    robot_station.execute_action(
        {"hand": {"position": {"left": [0, 780, 49, 49, 49, 1000], "right": [0, 1000, 49, 1000, 149, 1000]}}})

    direct_mc.act_jointspace_arm_L_controller(target=[-2.2252, 0.3275, -1.0025, -0.8495, 1.6896, 0.700, -0.3423],
                                              timeout_sec=30.0)

    # 左手恢复 prepare 手势

    # straighten_arrow(robot_station, repeat=2)
    # input('结束')


def do_pose() -> None:
    init_ready()
    observations = robot_station.get_obs()

    left_tcp_pose = observations['arm_pose']['left']
    right_tcp_pose = observations['arm_pose']['right']

    # current_left_joint = observations["arm_joints"]["left"]
    # current_left_tcp = np.asarray(pin_kine.get_left_tcp_pose(q=current_left_joint).get_xyz_m_xyzw_ndarray(),
    #                               dtype=float).reshape(-1)
    # current_left_tcp_xyzw = current_left_tcp[3:7]

    print('left_tcp_pose:',left_tcp_pose)
    grasp_pose_pre = rotate_pose(np.asarray(left_tcp_pose), axis='x', angle_degrees=-30)
    # grasp_pose_pre = move_along_axis(np.asarray(left_tcp_pose), axis='z', distance= -0.12)
    # grasp_pose_pre = move_along_axis(np.asarray(left_tcp_pose), axis='y', distance= -0.03)

    grasp_pose_pre = homogeneous_to_pose(grasp_pose_pre)
    input('下发')
    print('grasp_pose_pre:', grasp_pose_pre, type(grasp_pose_pre))
    succeeded, message = direct_mc.act_endpose_single_arm_qp_L_controller(
        from_frame="waist_pitch_link",
        to_frame="left_tcp_link",
        target=grasp_pose_pre.tolist(),
        offset=[0,0,0],
        timeout_sec=30.0,
    )
    input('完成')
    observations = robot_station.get_obs()
    print('observations:',observations)

# =================== Step 3 ===================
def do_handover(station) -> None:
    """换手到右手。待接。"""
    print("STATE Handover", flush=True)
    # huanshou dao you shou

    straighten_arrow(robot_station, repeat=1)

    # 抬头
    # robot_station.execute_action({"head": {"position": [0.0, math.radians(-15)]}})  # 顺序为 左右，上下

    # observations = robot_station.get_obs()
    #
    # target_left_joints = [-2.2252, 0.3275, -1.0025, -0.8495, 1.6896, 0.700, -0.3423]
    # current_right_joint = observations["arm_joints"]["right"]
    #
    # target_1 = {
    #     "arm": {"position": {"left": target_left_joints, "right": current_right_joint}}
    # }
    #
    # slow_motion(robot_station, target_1, step=70)
    #
    # observations = robot_station.get_obs()
    # target_right_joints = [-2.0446062088012695, -0.7322840690612793, 1.6723837852478027,
    #                        -1.3018998622894287, -1.7931469202041626, 0.1, 0.6]
    # current_left_joint = observations["arm_joints"]["left"]
    #
    # target_2 = {
    #     "arm": {"position": {"left": current_left_joint, "right": target_right_joints}}
    # }
    # slow_motion(robot_station, target_2, step=70)

    direct_mc.act_jointspace_arm_L_controller(target=[-2.2252, 0.3275, -1.0025, -0.8495, 1.6896, 0.700, -0.3423],
                                              timeout_sec=30.0)

    direct_mc.act_jointspace_arm_R_controller(target=[
        -2.0446062088012695,
        -0.7322840690612793,
        1.6723837852478027,
        -1.3018998622894287,
        -1.7931469202041626,
        0.1,
        0.6],
        timeout_sec=30.0)

    move_tcp_from_current(side="right", dy=0.09, prompt="Execute approach waypoint 1")
    move_tcp_from_current(side="right", dx=-0.03, prompt="Execute approach waypoint 4")
    move_tcp_from_current(side="right", dz=0.06, prompt="Execute approach waypoint 5")

    # 右手关大拇指
    robot_station.execute_action(
        {"hand": {"position": {"left": [0, 780, 49, 49, 0, 1000], "right": [620, 700, 200, 1000, 0, 1000]}}})
    time.sleep(2)
    # 右手关其他两个手指
    robot_station.execute_action(
        {"hand": {"position": {"left": [0, 780, 49, 49, 0, 1000], "right": [620, 740, 1000, 1000, 1000, 1000]}}})
    time.sleep(1)
    # 右手再抓一下
    robot_station.execute_action(
        {"hand": {"position": {"left": [0, 780, 49, 49, 0, 1000], "right": [620, 740, 1000, 1000, 1000, 1000]}}})
    time.sleep(1)
    # 右手不动，左右松开
    robot_station.execute_action(
        {"hand": {"position": {"left": [0, 780, 49, 49, 0, 1000], "right": [620, 740, 1000, 1000, 1000, 1000]}}})
    time.sleep(1)
    # 左手完全打开
    robot_station.execute_action(
        {"hand": {"position": {"left": [0], "right": [660, 1000, 1000, 1000, 1000, 1000]}}})
    time.sleep(1)
    robot_station.execute_action(
        {"hand": {"position": {"left": [0], "right": [660, 1000, 1000, 1000, 1000, 1000]}}})
    # 左手向外
    move_tcp_from_current(side="left", dx=0.05, prompt="Execute approach waypoint 6")
    time.sleep(1)
    direct_mc.act_jointspace_arm_L_controller(target=[-1, 1.1627, 0.0767, -1.0032, 0.0, -0.3739, 0.0349], timeout_sec=30.0)
    # direct_mc.act_jointspace_arm_R_controller(target=[-2.5, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0],timeout_sec=30.0)

    robot_station.execute_action(
        {"hand": {"position": {"left": [0], "right": [660, 1000, 1000, 1000, 1000, 1000]}}})
    time.sleep(1)

def do_nav_to_throw(station) -> None:
    print("STATE NavThrow", flush=True)
    call_start_nav(task_id=f"nav_throw_{int(time.time())}", **NAV_THROW_POSE)
    time.sleep(10)


def do_nav_to_grasp(station) -> None:
    print("STATE NavGrasp", flush=True)
    call_start_nav(task_id=f"nav_grasp_{int(time.time())}", **NAV_GRASP_POSE)
    time.sleep(10)


def do_throw(station, throw_runtime, stop_right_grip=None) -> None:
    """右臂 direct 到 PRE 后跑 native 投掷（无抓取时为空挥）。"""

    input("move right arm to windup")
    direct_mc.act_jointspace_arm_R_controller(target=THROW_WINDUP_RAD, timeout_sec=30.0)
    time.sleep(3.0)

    # 3 交出手臂控制权，甩臂投掷；灵巧手在预设释放时刻松开箭
    #input("deactivate all controllers")
    motion_controller.deactivate_all_controllers(via_http=True, timeout_sec=3.0)
    #input("disable arm")
    time.sleep(0.5)
    motion_controller.disable_arm()
    time.sleep(1.5)
    # input("begin throw")
    #throw_arrow(station, release_time=0.1)
    throw_arrow(station, release_time=0.3)
    time.sleep(2)
    # 4 投完切回位置环高刚度并重新使能，把手臂交还给 QP / MoveIt
    #input("set arm mode 3")
    motion_controller.set_arm_mode(3, timeout_sec=3.0)
    #input("enable arm")
    time.sleep(0.5)
    motion_controller.enable_arm(timeout_sec=3.0)
    time.sleep(2)


def go_next() -> None:
    """右臂 direct 到 PRE 后跑 native 投掷（无抓取时为空挥）。"""

    # input("deactivate all controllers")
    motion_controller.deactivate_all_controllers(via_http=True, timeout_sec=3.0)
    # input("disable arm")
    time.sleep(0.5)
    motion_controller.disable_arm()
    time.sleep(1.5)

    start = {
        "arm": {"position": {"left": [], "right": []}}}
    first = {
        "arm": {"position": {"left": [], "right": []}}
    }
    second = {
        "arm": {"position": {"left": [], "right": []}}
    }
    # third = {
    #     "arm": {"position": {"left": [], "right": []}}
    # }
    ready = {
        "arm": {"position": {"left": [], "right": []}}
    }

    left_start = go_to_ready_joints['start']['left_arm']
    right_start = go_to_ready_joints['start']['right_arm']
    start['arm']['position']['left'] = left_start
    start['arm']['position']['right'] = right_start

    left_first = go_to_ready_joints['first']['left_arm']
    right_first = go_to_ready_joints['first']['right_arm']
    first['arm']['position']['left'] = left_first
    first['arm']['position']['right'] = right_first

    left_second = go_to_ready_joints['second']['left_arm']
    right_second = go_to_ready_joints['second']['right_arm']
    second['arm']['position']['left'] = left_second
    second['arm']['position']['right'] = right_second

    # left_third = go_to_ready_joints['third']['left_arm']
    # right_third = go_to_ready_joints['third']['right_arm']
    # third['arm']['position']['left'] = left_third
    # third['arm']['position']['right'] = right_third

    left_ready = go_to_ready_joints['ready']['left_arm']
    right_ready = go_to_ready_joints['ready']['right_arm']
    ready['arm']['position']['left'] = left_ready
    ready['arm']['position']['right'] = right_ready

    input("ready")
    slow_motion(robot_station, second, step=100)
    # input("third")
    # slow_motion(robot_station, third, step=50)
    # input("second")
    # slow_motion(robot_station, second, step=50)
    # input("first")
    # slow_motion(robot_station, first, step=50)
    # input("start")
    # slow_motion(robot_station, start, step=50)

    time.sleep(1)
    # 4 投完切回位置环高刚度并重新使能，把手臂交还给 QP / MoveIt
    # input("set arm mode 3")
    motion_controller.set_arm_mode(3, timeout_sec=3.0)
    time.sleep(0.5)
    motion_controller.enable_arm(timeout_sec=3.0)
    time.sleep(1)


def run_round_states(station, throw_runtime, round_index: int, total_rounds: int) -> None:
    """一轮：准备 → 取箭 → 换手 → 导航投箭位 → 投掷；非最后一轮再导航回取箭位。"""
    print(f"===== 第 {round_index}/{total_rounds} 轮 =====", flush=True)
    if round_index == 1:
        do_prepare()
        do_nav_to_grasp(station)
        go_ready()
    do_grasp()
    do_nav_to_throw(station)
    do_handover(station)
    do_throw(station, throw_runtime)
    go_home_reverse()
    if round_index < total_rounds:
        do_nav_to_grasp(station)
        go_ready()

    # go_home_reverse()


def main(station):
    from arm_throw import prepare_throw

    throw_runtime = prepare_throw()
    try:
        for round_index in range(1, ROUNDS + 1):
            run_round_states(station, throw_runtime, round_index, ROUNDS)
    finally:
        throw_runtime.close()


if __name__ == "__main__":
    from station import build_station

    robot_station = build_station()
    motion_controller = robot_station.get_robot_handle().get("robot").mc
    motion_controller.set_arm_mode(3, timeout_sec=3.0)

    motion_controller.set_param(node_name="endpose_single_arm_qp_L_controller",
                                parameter_name="redundant_degrees_weight", value=0.0, timeout_sec=3.0)
    motion_controller.set_param(node_name="endpose_single_arm_qp_R_controller",
                                parameter_name="redundant_degrees_weight", value=0.0, timeout_sec=3.0)
    motion_controller.set_param(node_name="endpose_single_arm_qp_L_controller", parameter_name="vel_limits",
                                value=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], timeout_sec=3.0)
    motion_controller.set_param(node_name="endpose_single_arm_qp_R_controller", parameter_name="vel_limits",
                                value=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], timeout_sec=3.0)
    motion_controller.set_param(node_name="endpose_single_arm_qp_L_controller", parameter_name="acc_limits",
                                value=[10.5, 10.5, 10.5, 10.5, 10.5, 10.5, 10.5], timeout_sec=3.0)
    motion_controller.set_param(node_name="endpose_single_arm_qp_R_controller", parameter_name="acc_limits",
                                value=[10.5, 10.5, 10.5, 10.5, 10.5, 10.5, 10.5], timeout_sec=3.0)
    motion_controller.set_param(node_name="endpose_single_arm_qp_L_controller", parameter_name="dis_err_bound",
                                value=0.5, timeout_sec=3.0)
    motion_controller.set_param(node_name="endpose_single_arm_qp_R_controller", parameter_name="dis_err_bound",
                                value=0.5, timeout_sec=3.0)
    motion_controller.set_param(node_name="endpose_single_arm_qp_L_controller", parameter_name="dis_err_bound",
                                value=0.5, timeout_sec=3.0)

    direct_mc = motion_controller.direct_ctrler

    pin_kine = robot_station.get_robot_handle().get("robot").pin_kine

    ros_node = robot_station.node
    from hric_msgs.srv import StartNav
    from std_msgs.msg import String

    NAV_START_SERVICE = "/hric/nav/start_nav"
    NAV_TASK_TYPE = 1
    NAV_FRAME_ID = "map"
    # 现场把下面两组 map 位姿改成实际投箭位 / 取箭位（四元数 xyzw）
    with open("/home/ubuntu/touhu_ws/pick_pose.txt") as grasp_f:
        grasp_x, grasp_y, grasp_z, grasp_qx, grasp_qy, grasp_qz, grasp_qw = json.load(grasp_f)
    with open("/home/ubuntu/touhu_ws/throw_pose.txt") as throw_f:
        throw_x, throw_y, throw_z, throw_qx, throw_qy, throw_qz, throw_qw = json.load(throw_f)
    NAV_THROW_POSE = dict(x=throw_x, y=throw_y, qx=throw_qx, qy=throw_qy, qz=throw_qz, qw=throw_qw)
    NAV_GRASP_POSE = dict(x=grasp_x, y=grasp_y, qx=grasp_qx, qy=grasp_qy, qz=grasp_qz, qw=grasp_qw)

    fsm_state_pub = ros_node.create_publisher(String, "/hric/robot/fsm_state_cmd", 10)
    fsm_msg = String()
    fsm_msg.data = "gotoNAVIGATE_RPYH"
    for i in range(10):
        fsm_state_pub.publish(fsm_msg)
        print(f"pub /hric/robot/fsm_state_cmd {i + 1}/10 data={fsm_msg.data}", flush=True)
        time.sleep(0.1)

    start_nav_client = ros_node.create_client(StartNav, NAV_START_SERVICE)

    gripper_handles = robot_station.get_gripper_handle()
    left_gripper_handle = gripper_handles.get("left")
    right_gripper_handle = gripper_handles.get("right")
    if left_gripper_handle is None or right_gripper_handle is None:
        raise RuntimeError("gripper handles are unavailable")

    main(robot_station)
