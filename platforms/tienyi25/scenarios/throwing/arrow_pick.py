"""取箭的两个半段，各自独立，由主流程按需组合。

    detect_and_lift_feather  识别箭羽 -> 左手抓住 -> 升身高 -> 竖直抬起
    handover_to_right        左手举箭进换手位 -> 右手接过去

两个都只碰手臂、手和头，**不动底盘也不转腰**——底盘退位、转身面向壶这类动作留在
主流程里，因为它们跟场地绑定，而且两支箭的处理方式并不一样：第一支抓完就换手，
第二支只抓起来留在左手，等第一支投出去之后再换。

与 arrow_grasp.py 不是一回事——那个是右手直接从箭箱里抽箭的老路线；这里是左手先
抓箭羽、举起来，再由 lifted_arrow_handover 视觉引导交给右手。

各自的调用前提见函数 docstring。
"""

from __future__ import annotations

import time

import numpy as np

import settings
import tool_frame
from arm_motion import current_left_tool, direct_act_joints, direct_act_tcp
from deproject import deproject_uvd
from feather_grasp import (
    describe_left_grasp_transform,
    grasp_feather,
    plan_left_tool_steps,
)
from feather_vision import get_feather_uvd
from lifted_arrow_handover import handover_lifted_arrow, handover_lifted_arrow_joints
from control_hand import straighten_arrow

# 抓取点在箭羽最高点下方这么远（沿腰系 -z）
_GRASP_BELOW_FEATHER_M = 0.035
# 抓住之后左手工具点沿腰系 +z 竖直抬起这么远
_LEFT_LIFT_M = 0.25
# 识别不到箭羽时的兜底阶梯：每次尝试前底盘 moveBy(前, 左) 换个视角，None 表示原地。
# 先原地试两次，仍失败就往左 0.05 m 试，再失败就往前 0.1 m 试。每步只朝一个方向走、
# 不叠成斜向；两步都触发时底盘落在左 0.05 + 前 0.1 处。
_DETECT_FALLBACK_MOVES = (None, None, (0.0, 0.05), (0.10, 0.0))
_DETECT_RETRY_SLEEP_S = 1.0


def detect_and_lift_feather(station, navigation, output_dir, det_num = 4, *, warn=None) -> bool:
    """识别箭羽 -> 左手分轴对准抓住 -> 升身高 -> 竖直抬起。抓取或抬起失败返回 False。

    识别失败会挪底盘换视角重试（见 _DETECT_FALLBACK_MOVES），所以需要 navigation；
    抓取本身只碰左臂和身高。调用前提是已经面向箭箱、相机能看到箭羽。
    det_num 是视觉一次取几支候选箭，小于 1 时兜底成 1。
    warn 按 (succeeded, step_desc) 回调。分轴抓取与抬起都照坐标下发、不设 confirm 门。
    """
    # get_feather_uvd 对 count < 1 会抛 ValueError，这里兜底而不是让整轮取箭中断
    if det_num < 1:
        print(f"候选箭数 det_num={det_num} 小于 1，按 1 处理", flush=True)
        det_num = 1

    # 1 识别目标箭。识别不到就按 _DETECT_FALLBACK_MOVES 挪底盘换个视角再试：深度整帧
    #   无效或箭暂时被挡多是瞬时/视角问题。全部试完仍失败就跳过本次取箭，而不是让
    #   get_feather_uvd 的 RuntimeError 把整个流程冲掉。
    time.sleep(2)
    feather_pose = None
    for attempt, move in enumerate(_DETECT_FALLBACK_MOVES):
        if move is not None:
            print(
                f"识别失败，底盘 moveBy 前 {move[0]:+.2f} m、左 {move[1]:+.2f} m 后重试",
                flush=True,
            )
            navigation.moveBy(move[0], move[1], 0.0)
            time.sleep(1)
        try:
            uvd = get_feather_uvd(
                station, output_dir=output_dir / f"feather{attempt}", count=det_num
            )
            feather_pose = deproject_uvd(station, uvd)
            print(f"箭羽 UVD [px, px, m]：{[round(float(value), 6) for value in uvd]}", flush=True)
            print(
                "箭羽 WAIST_YAW_LINK [x,y,z,qx,qy,qz,qw]："
                f"{[round(float(value), 6) for value in feather_pose]}",
                flush=True,
            )
            break
        except RuntimeError as error:
            print(
                f"第 {attempt + 1}/{len(_DETECT_FALLBACK_MOVES)} 次识别失败：{error}",
                flush=True,
            )
            time.sleep(_DETECT_RETRY_SLEEP_S)
    if feather_pose is None:
        print(f"{len(_DETECT_FALLBACK_MOVES)} 次识别均失败，跳过本次取箭", flush=True)
        if warn is not None:
            warn(False, "箭羽识别")
        return False

    direct_act_joints(station, "left", settings.PRESETS["ready"]["left_arm"])
    time.sleep(2)

    # 2 分轴对准的目标：箭羽沿 WAIST_YAW_LINK 的 z 下移 _GRASP_BELOW_FEATHER_M
    grasp_target_m = feather_pose[:3] + np.array([0.0, 0.0, -_GRASP_BELOW_FEATHER_M])
    print(
        f"分轴对准目标 WAIST_YAW_LINK [x,y,z]："
        f"{[round(float(value), 6) for value in grasp_target_m]}",
        flush=True,
    )

    current, steps = plan_left_tool_steps(station, grasp_target_m)
    print(f"当前左手工具位姿：{[round(float(value), 6) for value in current]}", flush=True)
    print("工具系换算明细（位置均为 WAIST_YAW_LINK 下的米）：", flush=True)
    for name, values in describe_left_grasp_transform(station, grasp_target_m).items():
        print(f"  {name}: {[round(float(value), 6) for value in values]}", flush=True)
    for step in steps:
        print(
            f"  {step['name']}轴 delta={step['delta_m']:.6f} m "
            f"skip={str(step['skip']).lower()} "
            f"工具目标={[round(float(value), 6) for value in step['target']]}",
            flush=True,
        )

    # 3 分轴对准、闭合左手抓住箭羽
    grasped = grasp_feather(station, grasp_target_m)
    if warn is not None:
        warn(grasped, "左手箭羽抓取")
    elif not grasped:
        print("左手箭羽抓取未成功", flush=True)
    station.execute_action(
        {"body": {"height": [settings.TASK["grasp"]["body_height_extract"]]}}
    )
    time.sleep(5)

    # 4 左手工具点相对当前位置沿 waist_yaw_link 的 +z 抬起，姿态保持不变
    left_tool = current_left_tool(station)
    lift_tool_pose = np.concatenate(
        [left_tool[:3] + np.array([0.0, 0.0, _LEFT_LIFT_M]), left_tool[3:]]
    )
    lift_tcp_pose = tool_frame.tcp_from_tool(lift_tool_pose, tool_frame.load_tool("left"))
    print(f"左手当前 工具位姿={[round(float(v), 6) for v in left_tool]}", flush=True)
    print(f"左手抬起 工具位姿={[round(float(v), 6) for v in lift_tool_pose]}", flush=True)
    print(f"左手抬起 TCP 位姿={[round(float(v), 6) for v in lift_tcp_pose]}", flush=True)
    for _ in range(5):
        station.execute_action(
            {"hand": {"position": {"left": settings.HANDS["left_feather_grip"]}}}
        )
        time.sleep(0.1)
    lifted = direct_act_tcp(station, "left", lift_tcp_pose.tolist())
    if warn is not None:
        warn(lifted, "左手竖直抬起")
    elif not lifted:
        print("左手竖直抬起未成功", flush=True)
    time.sleep(2)
    return grasped and lifted


def handover_to_right(station, *, warn=None) -> bool:
    """左手举着箭进换手位、右手张到引导手型，再交给视觉引导的换手。失败返回 False。

    只碰双臂、双手和头，不动底盘也不转腰，所以不需要 navigation / waist_action。
    调用前提是腰已经转到 waist_face_pot、左手举着箭。
    """
    robot = station.get_robot_handle().get("robot")
    # 换手：左手到换手位、右手张到引导手型、低头看箭，再交给视觉引导的换手
    direct_act_joints(
        station, "left", settings.PRESETS["left_handover_prepare2"]["left_arm"]
    )
    # 右手先张开到引导手型，避免靠拢时撞到左手或箭
    station.execute_action({"hand": {"position": {"right": settings.HANDS["guide"]}}})
    time.sleep(0.5)

    # for _ in range(5):
    #     station.execute_action({"hand": {"position": {"left": settings.HANDS["left_feather_pre_halfopen"]}}})
    #     time.sleep(0.1)
    # time.sleep(1)
    # for _ in range(5):
    #     station.execute_action({"hand": {"position": {"left": settings.HANDS["left_feather_halfopen"]}}})
    #     time.sleep(0.1)

    direct_act_joints(
        station, "left", [-2.5, 1.5, -1.3, -2, 1.9896, 1.0000, -0.3423]
    )
        # 执行抓取
    station.execute_action(
        {"hand": {"position": {"left": [1000, 780, 49, 49, 1000, 0]}}})
    time.sleep(0.5)

    # 执行抓取
    station.execute_action(
        {"hand": {"position": {"left": [1000, 780, 49, 49, 1000, 1000]}}})
    time.sleep(0.5)

    station.execute_action(
        {"hand": {"position": {"left": [1000, 780, 49, 49, 49, 1000]}}})
    station.execute_action(
        {"hand": {"position": {"left": [0, 780, 49, 49, 49, 1000]}}})
    time.sleep(0.5)


    direct_act_joints(
        station, "left", [-2.2252, 0.6, -1.0025, -1.2, 2.3, 1, -0.5]
    )

    station.execute_action(
        {"hand": {"position": {"left": [0, 780, 49, 49, 49, 1000]}}})

    direct_act_joints(
        station, "left", [-2.2252, 0.3275, -1.0025, -0.8495, 1.6896, 0.700, -0.3423]
    )

    direct_act_joints(
        station, "left", settings.PRESETS["left_handover_prepare2"]["left_arm"]
    )

    straighten_arrow(station,1)
    robot.mc.set_param(node_name="jointspace_arm_L_controller", parameter_name="vel_limits", value=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], timeout_sec=3.0)
    robot.mc.set_param(node_name="jointspace_arm_R_controller", parameter_name="vel_limits", value=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], timeout_sec=3.0)
    handed = handover_lifted_arrow_joints(station, warn=warn)
    robot.mc.set_param(node_name="jointspace_arm_L_controller", parameter_name="vel_limits", value=[3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0], timeout_sec=3.0)
    robot.mc.set_param(node_name="jointspace_arm_R_controller", parameter_name="vel_limits", value=[3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0], timeout_sec=3.0)

    if warn is not None:
        warn(handed, "举箭换手")
    elif not handed:
        print("举箭换手未成功", flush=True)
    station.execute_action({"head": {"position": [0.0, 0.2, 0.0]}})
    return handed


def handover_to_right_second(station, *, warn=None) -> bool:
    """左手举着箭进换手位、右手张到引导手型，再交给视觉引导的换手。失败返回 False。

    只碰双臂、双手和头，不动底盘也不转腰，所以不需要 navigation / waist_action。
    调用前提是腰已经转到 waist_face_pot、左手举着箭。
    """
    robot = station.get_robot_handle().get("robot")
    # 换手：左手到换手位、右手张到引导手型、低头看箭，再交给视觉引导的换手
    direct_act_joints(
        station, "left", settings.PRESETS["left_handover_prepare2"]["left_arm"]
    )
    # 右手先张开到引导手型，避免靠拢时撞到左手或箭
    station.execute_action({"hand": {"position": {"right": settings.HANDS["guide"]}}})
    time.sleep(0.5)

    # for _ in range(5):
    #     station.execute_action({"hand": {"position": {"left": settings.HANDS["left_feather_pre_halfopen"]}}})
    #     time.sleep(0.1)
    # time.sleep(1)
    # for _ in range(5):
    #     station.execute_action({"hand": {"position": {"left": settings.HANDS["left_feather_halfopen"]}}})
    #     time.sleep(0.1)

    direct_act_joints(
        station, "left", [-2.5, 1.5, -1.3, -2, 1.9896, 1.0000, -0.3423]
    )
        # 执行抓取
    station.execute_action(
        {"hand": {"position": {"left": [1000, 780, 49, 49, 1000, 0]}}})
    time.sleep(0.5)

    # 执行抓取
    station.execute_action(
        {"hand": {"position": {"left": [1000, 780, 49, 49, 1000, 1000]}}})
    time.sleep(0.5)

    station.execute_action(
        {"hand": {"position": {"left": [1000, 780, 49, 49, 49, 1000]}}})
    station.execute_action(
        {"hand": {"position": {"left": [0, 780, 49, 49, 49, 1000]}}})
    time.sleep(0.5)


    direct_act_joints(
        station, "left", [-2.2252, 0.6, -1.0025, -1.2, 2.3, 1, -0.5]
    )

    station.execute_action(
        {"hand": {"position": {"left": [0, 780, 49, 49, 49, 1000]}}})

    direct_act_joints(
        station, "left", [-2.2252, 0.3275, -1.0025, -0.8495, 1.6896, 0.700, -0.3423]
    )

    direct_act_joints(
        station, "left", settings.PRESETS["left_handover_prepare2"]["left_arm"]
    )
    robot.mc.set_param(node_name="jointspace_arm_L_controller", parameter_name="vel_limits", value=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], timeout_sec=3.0)
    robot.mc.set_param(node_name="jointspace_arm_R_controller", parameter_name="vel_limits", value=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], timeout_sec=3.0)
    handed = handover_lifted_arrow_joints(station, warn=warn)
    robot.mc.set_param(node_name="jointspace_arm_L_controller", parameter_name="vel_limits", value=[3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0], timeout_sec=3.0)
    robot.mc.set_param(node_name="jointspace_arm_R_controller", parameter_name="vel_limits", value=[3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0], timeout_sec=3.0)

    if warn is not None:
        warn(handed, "举箭换手")
    elif not handed:
        print("举箭换手未成功", flush=True)
    station.execute_action({"head": {"position": [0.0, 0.2, 0.0]}})
    return handed