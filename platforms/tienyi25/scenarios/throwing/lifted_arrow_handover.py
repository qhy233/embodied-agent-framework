"""举箭换手：左手举着箭，视觉定位箭杆，右手沿箭线接过去。

与 arrow_handover.py 不是一回事——那个是回放录制好的双臂关节节点（节点尚未录制），
这里是每次现场识别箭的位姿再解算右手目标，左手举箭的姿态可以不重复。

抓点取箭羽最高点沿箭杆方向前进 _RIGHT_GRASP_ALONG_SHAFT_M；先到目标
x +60 mm、y -60 mm 的过渡点，再只调整 x，最后只调整 y 进入抓点。
QP 后一条目标会顶掉前一条，每段必须等手臂停稳再下发下一条。

右手工具姿态只约束 x 轴与箭杆平行；箭杆正反两个方向中选离当前 x 轴更近的方向，
绕 x 的自由度保持当前右手姿态，从而得到满足约束的最小旋转目标。
"""

from __future__ import annotations

import time

import numpy as np

import settings
import tool_frame
from arm_motion import (
    current_left_tool,
    current_right_tool,
    direct_act_joints,
    direct_act_tcp,
    direct_check_act_tcp,
    wait_right_arm_stopped,
)
from lifted_arrow_station import get_lifted_arrow_axis

# 右手抓点在箭上的位置：从箭羽最高点沿箭杆方向前进这么远
_RIGHT_GRASP_ALONG_SHAFT_M = 0.1747
# 抓取前的接近点：从抓点沿 waist_yaw_link 负 y 方向退开这么远
_RIGHT_APPROACH_ALONG_Y_M = 0.10
_RIGHT_TRANSITION_X_OFFSET_M = 0.06
_RIGHT_TRANSITION_Y_OFFSET_M = -0.06
# 灵巧手一次下发偶尔不到位，重复这么多次、每次间隔这么久
_HAND_REPEAT = 7
_HAND_INTERVAL_S = 0.3
# 右臂完整对准目标，但把 y 放在最后，作为最终接近箭杆的一步
_RIGHT_AXIS_ORDER = (0, 2, 1)
_AXIS_NAMES = "xyz"
_RIGHT_AXIS_SKIP_M = 0.005
_RIGHT_AXIS_VERIFY_M = 0.01
_RIGHT_ORIENTATION_VERIFY_DEG = 5.0
# 调试可达性时固定右手当前四元数；False 时恢复 right_tool_rotation() 的箭杆对齐姿态
_RIGHT_KEEP_CURRENT_ORIENTATION = False
# 左手让开走哪条路：
#   True  工具点沿腰系 +y 平移 _LEFT_RETREAT_OFFSET_M，姿态保持不变。箭已经交给
#         右手，这条只挪左手，但依赖 QP 在那个位形下有解——未上机验证
#   False 回固定关节位 _LEFT_RETREAT_JOINTS，当前在用的那条
_LEFT_RETREAT_USE_TCP = True
# TCP 让开时左手工具点相对当前位置的平移（米，waist_yaw_link 下）
_LEFT_RETREAT_OFFSET_M = np.array([0.0, 0.2, 0.0])
# 左手让开的固定关节位，上机试出来的；稳定后该收进 presets.json
_LEFT_RETREAT_JOINTS = [
    -1.5023664236068726,
    0.8099898099899292,
    -0.8059391379356384,
    -1.527677059173584,
    1.5883891582489014,
    0.5664942860603333,
    -0.5174309015274048,
]


def right_tool_rotation(shaft_direction, current_rotation):
    """只约束工具 x 轴与箭杆平行，并返回离当前姿态最近的四元数。

    箭杆的正、反两个方向都满足“平行”，选与当前工具 x 轴夹角较小的方向；随后用最短
    旋转把当前 x 轴对齐过去。这样不会额外强制工具 y/z 轴，绕 x 的滚转保持得最多。
    """
    current_matrix = tool_frame.quat_to_matrix(current_rotation)
    current_x = current_matrix[:, 0]
    shaft = np.asarray(shaft_direction, dtype=np.float64)
    shaft /= np.linalg.norm(shaft)
    target_x = shaft if np.dot(current_x, shaft) >= 0.0 else -shaft

    cross = np.cross(current_x, target_x)
    sine = float(np.linalg.norm(cross))
    cosine = float(np.clip(np.dot(current_x, target_x), -1.0, 1.0))
    if sine < 1e-9:
        align = np.eye(3)
    else:
        skew = np.array(
            [
                [0.0, -cross[2], cross[1]],
                [cross[2], 0.0, -cross[0]],
                [-cross[1], cross[0], 0.0],
            ]
        )
        align = np.eye(3) + skew + skew @ skew * ((1.0 - cosine) / (sine * sine))

    target_matrix = align @ current_matrix
    return tool_frame.matrix_to_quat(target_matrix), target_matrix[:, 2]

def grip_right(station):
    """右手先合到 pre_grip 再合到 grip，各重复下发确保到位。"""
    for _ in range(_HAND_REPEAT):
        station.execute_action({"hand": {"position": {"right":settings.HANDS["grip"]}}})
        time.sleep(_HAND_INTERVAL_S)



def move_right_tool_to_target(station, target_tool_pose, *, confirm=None) -> bool:
    """按 x、z、y 顺序把右手工具系移动到完整目标位姿。

    每个轴生成一个累积目标，换算成右手 TCP 后逐个下发；每条目标都等待右臂停稳，
    并用实测工具坐标检查该轴是否真正到位。每一步都携带目标四元数。
    """
    target = tool_frame.pose_7d(target_tool_pose)
    position = current_right_tool(station)[:3].astype(np.float64).copy()
    all_reached = True
    sent_target = False

    for axis in _RIGHT_AXIS_ORDER:
        delta = float(target[axis]) - float(position[axis])
        if abs(delta) < _RIGHT_AXIS_SKIP_M:
            print(
                f"右手{_AXIS_NAMES[axis]}轴仅差 {delta:.4f} m，小于阈值 "
                f"{_RIGHT_AXIS_SKIP_M:.4f} m，跳过该步",
                flush=True,
            )
            position[axis] = float(target[axis])
            continue

        position[axis] = float(target[axis])
        axis_target_tool = np.concatenate([position.copy(), target[3:]])
        axis_target_tcp = tool_frame.tcp_from_tool(
            axis_target_tool, tool_frame.load_tool("right")
        ).tolist()
        print(
            f"右手仅调整{_AXIS_NAMES[axis]}轴 工具目标="
            f"{[round(float(v), 6) for v in axis_target_tool]}",
            flush=True,
        )

        if confirm is not None:
            confirm(f"右手仅调整{_AXIS_NAMES[axis]}轴 {delta:+.4f} m")
        if not direct_check_act_tcp(station, "right", axis_target_tcp):
            print(f"右手{_AXIS_NAMES[axis]}轴目标下发失败", flush=True)
            all_reached = False
            continue

        sent_target = True
        wait_right_arm_stopped(station)
        actual = current_right_tool(station)
        error = abs(float(actual[axis]) - float(target[axis]))
        if error > _RIGHT_AXIS_VERIFY_M:
            print(
                f"右臂动作报告成功但工具 {_AXIS_NAMES[axis]} 未到位："
                f"目标={target[axis]:.6f}，实际={actual[axis]:.6f}，"
                f"误差={error:.6f} m",
                flush=True,
            )
            all_reached = False

    # 三轴位置都在跳过阈值内时，仍需单独下发一次，确保目标四元数得到执行。
    if not sent_target:
        if confirm is not None:
            confirm("右手调整姿态，使工具 x 轴平行箭杆")
        target_tcp = tool_frame.tcp_from_tool(
            target, tool_frame.load_tool("right")
        ).tolist()
        if direct_check_act_tcp(station, "right", target_tcp):
            wait_right_arm_stopped(station)
        else:
            all_reached = False

    actual = current_right_tool(station)
    position_error = float(np.linalg.norm(actual[:3] - target[:3]))
    if position_error > _RIGHT_AXIS_VERIFY_M:
        print(f"右手未到完整目标：位置误差={position_error:.6f} m", flush=True)
        all_reached = False

    actual_q = actual[3:] / np.linalg.norm(actual[3:])
    target_q = target[3:] / np.linalg.norm(target[3:])
    quaternion_dot = float(np.clip(abs(np.dot(actual_q, target_q)), 0.0, 1.0))
    orientation_error_deg = float(np.degrees(2.0 * np.arccos(quaternion_dot)))
    if orientation_error_deg > _RIGHT_ORIENTATION_VERIFY_DEG:
        print(
            f"右手未到目标姿态：姿态误差={orientation_error_deg:.3f} deg",
            flush=True,
        )
        all_reached = False
    return all_reached


def move_right_tool_pose_once(
    station, target_tool_pose, *, confirm=None, description="目标点"
) -> bool:
    """将一个完整右手工具位姿一次下发给 QP，并检查实际到位情况。

    保留 move_right_tool_to_target 原来的分轴接口；换手路径使用本函数，
    避免一个路径点在函数内部再次被拆成 x、z、y 三个动作。
    """
    target = tool_frame.pose_7d(target_tool_pose)
    target_tcp = tool_frame.tcp_from_tool(
        target, tool_frame.load_tool("right")
    ).tolist()

    if confirm is not None:
        confirm(f"右手移动到{description}")
    if not direct_check_act_tcp(station, "right", target_tcp):
        print(f"右手{description}目标下发失败", flush=True)
        return False

    wait_right_arm_stopped(station)
    actual = current_right_tool(station)
    position_error = float(np.linalg.norm(actual[:3] - target[:3]))

    actual_q = actual[3:] / np.linalg.norm(actual[3:])
    target_q = target[3:] / np.linalg.norm(target[3:])
    quaternion_dot = float(np.clip(abs(np.dot(actual_q, target_q)), 0.0, 1.0))
    orientation_error_deg = float(np.degrees(2.0 * np.arccos(quaternion_dot)))

    reached = True
    if position_error > _RIGHT_AXIS_VERIFY_M:
        print(
            f"右手未到{description}：位置误差={position_error:.6f} m",
            flush=True,
        )
        reached = False
    if orientation_error_deg > _RIGHT_ORIENTATION_VERIFY_DEG:
        print(
            f"右手未到{description}姿态：姿态误差={orientation_error_deg:.3f} deg",
            flush=True,
        )
        reached = False
    return reached

def handover_lifted_arrow_joints(station, *, warn=None) -> bool:
    """
    写死关节值进行换手，不进行识别。每步照关节值连续下发，不设人工确认门。
    """
    succeeded = direct_act_joints(station, "right", settings.PRESETS["grasp"]["right_arm"])
    # 5 闭合右手接住箭杆，再让左手松开
    for _ in range(_HAND_REPEAT):
        station.execute_action({"hand": {"position": {"right":settings.HANDS["grip"]}}})
        time.sleep(_HAND_INTERVAL_S)
        station.execute_action({"hand": {"position": {"left": settings.HANDS["after_straighten_loose"]}}})
        time.sleep(_HAND_INTERVAL_S)
    # grip_right(station)
    station.execute_action({"hand": {"position": {"left": settings.HANDS["open"]}}})
    time.sleep(1.0)
    # 6 左手让开，走法见 _LEFT_RETREAT_USE_TCP，然后右手再抓紧一次防止让位途中松脱
    left_tool_now = current_left_tool(station)
    print(f"左手当前 工具位姿={[round(float(v), 6) for v in left_tool_now]}", flush=True)
    if _LEFT_RETREAT_USE_TCP:
        left_retreat_tool_pose = np.concatenate(
            [left_tool_now[:3] + _LEFT_RETREAT_OFFSET_M, left_tool_now[3:]]
        )
        left_retreat_tcp_pose = tool_frame.tcp_from_tool(
            left_retreat_tool_pose, tool_frame.load_tool("left")
        )
        print(
            f"左手让开 工具位姿={[round(float(v), 6) for v in left_retreat_tool_pose]}",
            flush=True,
        )
        print(
            f"左手让开 TCP 位姿={[round(float(v), 6) for v in left_retreat_tcp_pose]}",
            flush=True,
        )
        retreat_ok = direct_act_tcp(station, "left", left_retreat_tcp_pose.tolist())
    else:
        retreat_ok = direct_act_joints(station, "left", _LEFT_RETREAT_JOINTS)
    succeeded = succeeded and retreat_ok
    if warn is not None:
        warn(retreat_ok, "左手让开")
    elif not retreat_ok:
        print("左手让开未成功", flush=True)

    for _ in range(_HAND_REPEAT):
        station.execute_action(
            {"hand": {"position": {"right": settings.HANDS["grip"]}}}
        )
        time.sleep(_HAND_INTERVAL_S)
    time.sleep(0.5)
    return succeeded

def handover_lifted_arrow(station, *, confirm=None, warn=None) -> bool:
    """识别左手举着的箭，右手接过去，左手松开让位。任一段运动失败即返回 False。

    confirm 传入时会在每个动作前用一句描述回调一次，调试脚本借此插入人工确认。
    warn 传入时按 (succeeded, step_desc) 回调，脚本用它插入失败后的人工判断；
    不传则失败只打印。各段运动都会依次执行，任一段未到位即终止换手。
    """
    # 1 识别左手举着的箭，得到 waist_yaw_link 下的箭羽最高点与箭杆方向
    arrow = get_lifted_arrow_axis(station)
    feather_top_m, shaft_direction = arrow[:3], arrow[3:]

    # 2 抓点：从箭羽最高点沿箭杆方向前进 _RIGHT_GRASP_ALONG_SHAFT_M
    right_grasp_m = feather_top_m + shaft_direction * _RIGHT_GRASP_ALONG_SHAFT_M

    # 3 调试阶段固定当前右手四元数；原箭杆对齐接口保留，可通过开关恢复
    current_right = current_right_tool(station)
    if _RIGHT_KEEP_CURRENT_ORIENTATION:
        right_rotation = current_right[3:].copy()
        orientation_mode = "固定当前右手姿态"
    else:
        right_rotation, _tool_z = right_tool_rotation(
            shaft_direction, current_right[3:]
        )
        orientation_mode = "工具 x 轴平行箭杆的最小旋转姿态"
    right_tool_x = tool_frame.quat_to_matrix(right_rotation)[:, 0]
    print(f"箭羽最高点={[round(float(v), 6) for v in feather_top_m]}", flush=True)
    print(f"箭杆方向={[round(float(v), 6) for v in shaft_direction]}", flush=True)
    print(
        f"右手抓点（沿箭杆 {_RIGHT_GRASP_ALONG_SHAFT_M * 1000:.0f} mm）"
        f"={[round(float(v), 6) for v in right_grasp_m]}",
        flush=True,
    )
    print(
        f"右手工具 x 轴={[round(float(v), 6) for v in right_tool_x]}"
        f"  与箭杆平行度 {abs(float(np.dot(right_tool_x, shaft_direction))):.4f}",
        flush=True,
    )
    print(f"右手姿态模式={orientation_mode}", flush=True)
    print(f"右手目标四元数 xyzw={[round(float(v), 6) for v in right_rotation]}", flush=True)

    # 4 先到目标 x +60 mm、y -60 mm 的过渡点；再只调整 x；最后只调整 y。
    #   每个路径点整个位姿一次下发，且必须等待上一点走完。
    succeeded = True
    transition_position = right_grasp_m + np.array(
        [_RIGHT_TRANSITION_X_OFFSET_M, _RIGHT_TRANSITION_Y_OFFSET_M, 0.0]
    )
    x_aligned_position = right_grasp_m + np.array(
        [0.0, _RIGHT_TRANSITION_Y_OFFSET_M, 0.0]
    )
    for stage_desc, stage_position in (
        ("过渡点（目标 x +60 mm、y -60 mm）", transition_position),
        ("x 对齐点（仅调整 x，y 保持 -60 mm）", x_aligned_position),
        ("抓点（最后仅调整 y）", right_grasp_m),
    ):
        stage_tool_pose = np.concatenate([stage_position, right_rotation])
        stage_tcp_pose = tool_frame.tcp_from_tool(
            stage_tool_pose, tool_frame.load_tool("right")
        )
        print(
            f"右手{stage_desc} 工具位姿={[round(float(v), 6) for v in stage_tool_pose]}",
            flush=True,
        )
        print(
            f"右手{stage_desc} TCP 位姿={[round(float(v), 6) for v in stage_tcp_pose]}",
            flush=True,
        )
        stage_ok = move_right_tool_pose_once(
            station,
            stage_tool_pose,
            confirm=confirm,
            description=stage_desc,
        )
        succeeded = succeeded and stage_ok
        if warn is not None:
            warn(stage_ok, f"右手移动到{stage_desc}")
        elif not stage_ok:
            print(f"右手移动到{stage_desc}未成功", flush=True)
        if not stage_ok:
            print("右手未实际到达目标，终止换手，左手保持抓紧", flush=True)
            return False
    # 5 闭合右手接住箭杆，再让左手松开
    if confirm is not None:
        confirm("右手闭合接住箭杆")
    grip_right(station)

    if confirm is not None:
        confirm("左手松开")
    station.execute_action({"hand": {"position": {"left": settings.HANDS["open"]}}})

    # 6 左手让开，走法见 _LEFT_RETREAT_USE_TCP，然后右手再抓紧一次防止让位途中松脱
    if confirm is not None:
        confirm("左手移开")
    left_tool_now = current_left_tool(station)
    print(f"左手当前 工具位姿={[round(float(v), 6) for v in left_tool_now]}", flush=True)
    if _LEFT_RETREAT_USE_TCP:
        left_retreat_tool_pose = np.concatenate(
            [left_tool_now[:3] + _LEFT_RETREAT_OFFSET_M, left_tool_now[3:]]
        )
        left_retreat_tcp_pose = tool_frame.tcp_from_tool(
            left_retreat_tool_pose, tool_frame.load_tool("left")
        )
        print(
            f"左手让开 工具位姿={[round(float(v), 6) for v in left_retreat_tool_pose]}",
            flush=True,
        )
        print(
            f"左手让开 TCP 位姿={[round(float(v), 6) for v in left_retreat_tcp_pose]}",
            flush=True,
        )
        retreat_ok = direct_check_act_tcp(station, "left", left_retreat_tcp_pose.tolist())
    else:
        retreat_ok = direct_act_joints(station, "left", _LEFT_RETREAT_JOINTS)
    succeeded = succeeded and retreat_ok
    if warn is not None:
        warn(retreat_ok, "左手让开")
    elif not retreat_ok:
        print("左手让开未成功", flush=True)

    for _ in range(_HAND_REPEAT):
        station.execute_action(
            {"hand": {"position": {"right": settings.HANDS["grip"]}}}
        )
        time.sleep(_HAND_INTERVAL_S)
    time.sleep(0.5)
    return succeeded

def handover_lifted_arrow_3d(station, *, confirm=None, warn=None) -> bool:
    """
    打印件固定关节值换手 无识别
    """
    input(f"右手移动到抓取位")
    succeeded = direct_act_joints(station, "right", settings.PRESETS["pre_grasp_3d"]["right_arm"])
    # 5 闭合右手接住箭杆，再让左手松开
    if confirm is not None:
        confirm("右手闭合接住箭杆")
    for _ in range(_HAND_REPEAT):
            station.execute_action({"hand": {"position": {"right":settings.HANDS["3d"]}}})
            station.execute_action({"hand": {"position": {"left": settings.HANDS["open"]}}})
            time.sleep(_HAND_INTERVAL_S)

    if confirm is not None:
        confirm("左手松开")
    station.execute_action({"hand": {"position": {"left": settings.HANDS["open"]}}})

    # 6 左手让开，走法见 _LEFT_RETREAT_USE_TCP，然后右手再抓紧一次防止让位途中松脱
    if confirm is not None:
        confirm("左手移开")
    left_tool_now = current_left_tool(station)
    print(f"左手当前 工具位姿={[round(float(v), 6) for v in left_tool_now]}", flush=True)
    if _LEFT_RETREAT_USE_TCP:
        left_retreat_tool_pose = np.concatenate(
            [left_tool_now[:3] + _LEFT_RETREAT_OFFSET_M, left_tool_now[3:]]
        )
        left_retreat_tcp_pose = tool_frame.tcp_from_tool(
            left_retreat_tool_pose, tool_frame.load_tool("left")
        )
        print(
            f"左手让开 工具位姿={[round(float(v), 6) for v in left_retreat_tool_pose]}",
            flush=True,
        )
        print(
            f"左手让开 TCP 位姿={[round(float(v), 6) for v in left_retreat_tcp_pose]}",
            flush=True,
        )
        retreat_ok = direct_check_act_tcp(station, "left", left_retreat_tcp_pose.tolist())
    else:
        retreat_ok = direct_act_joints(station, "left", _LEFT_RETREAT_JOINTS)
    succeeded = succeeded and retreat_ok
    if warn is not None:
        warn(retreat_ok, "左手让开")
    elif not retreat_ok:
        print("左手让开未成功", flush=True)

    for _ in range(_HAND_REPEAT):
        station.execute_action(
            {"hand": {"position": {"right": settings.HANDS["3d"]}}}
        )
        time.sleep(_HAND_INTERVAL_S)
    time.sleep(0.5)
    return succeeded