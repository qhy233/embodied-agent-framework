"""壶口位姿校正（笛卡尔）：把壶口在 waist_yaw_link 下的坐标平移回参考值，纯平移不转向。

底盘同时承担径向与方位，是 2026-08 上机跑通的现状写法。想改成方位交给腰、底盘只走
单轴的极坐标闭环，用 pot_correct_waist.correct_pot_pose_waist（尚未上机验证）。

蒙特卡洛（底盘执行 sigma 25 mm、腰关节 0.005 rad、方位测量 2 px、深度 10 mm）：

    笛卡尔 底盘做全部（本模块）                       横向 25.6 mm  径向 26.8 mm
    极坐标 开环，同一帧同时下发                       横向 27.4 mm  径向 27.1 mm
    极坐标 闭环，底盘径向 -> 复测 -> 腰方位            横向 11.3 mm  径向 27.0 mm
    只转腰 完全不动底盘                              横向 11.3 mm  径向 99.2 mm

底盘最小位移 20 mm 且取整毫米：REST moveby 限定 20 <= distance <= 3000，而
NavigationGraph.moveBy 不做下限保护（`if distance_m:` 只挡 0），小于 20 mm 会抛
ChassisNavError。所以 distance < 0.02 必须留出口，"收敛到 10 mm 以内"这类目标
结构性够不到——逐轴 < 10 mm 时合位移最大 14.1 mm，想再动就动不了。

只在水平面上平移，z 的差交给弹道，不参与底盘校正。
"""

from __future__ import annotations

import math
import time

import numpy as np

import settings
from navigation.navigation_graph import MOVE_BY_MIN_DISTANCE_M
from pot_vision import get_pot_opening_hand_observation
from xrocs.common.data_type import Rotation

_CONFIG = settings.TASK["aim"]
_REFERENCE = _CONFIG["reference"]
# 可信的深度来源。fixed_height_plane 是壶口框中心射线与固定腰高平面求交，当前
# pot_vision.position_mode=fixed_height_ray 走的就是这条；opening_ring 是壶口边缘实测。
# 剩下那个 pot_body_fallback 读的是壶身前表面，比壶口中心近约一个壶半径（~45 mm），
# 是系统性偏置，撞上就别做径向校正。
TRUSTED_DEPTH_SOURCES = ("fixed_height_plane", "opening_ring")
# base←waist_yaw_link 的旋转怎么取：
#   True  走 TF，用实测关节状态，含腿俯仰带来的躯干倾斜，但依赖 URDF 的 base 与
#         底盘 moveBy 的体坐标系对齐——首次上机需验证方向
#   False 按指令腰角生成纯 z 旋转，假设躯干直立、腰角等于指令值
_BASE_CORRECTION_USE_TF = False
# 待平移量超过这个值当误识别，整段校正放弃
_SHIFT_LIMIT_M = 0.5


def measure_pot(station, output_dir):
    """用腕部（手眼）相机识别壶口，返回 (腰系 xyz, 水平距 R, 方位角 rad, 深度来源)。

    腕部那一路自己用腕部标定与实时臂关节把壶口转到腰系，直接取 opening_waist_xyz，
    不经过 deproject_uvd——那条链绑死头部外参（get_head_pose × 头部 T_mount_camera），
    喂腕部像素会算错。识别失败时腕部返回 status="failed" 而不抛，这里转成
    RuntimeError，好让调用方沿用同一套 except。
    """
    observation = get_pot_opening_hand_observation(station, output_dir=output_dir)
    if observation["status"] != "ok":
        raise RuntimeError(observation["error"])
    pot = np.asarray(observation["opening_waist_xyz"], dtype=float)
    return (
        pot,
        math.hypot(float(pot[0]), float(pot[1])),
        math.atan2(float(pot[1]), float(pot[0])),
        observation["depth_source"],
    )


def reference_polar():
    """参考壶口的水平距与方位角，与 measure_pot 的后两项同量纲。"""
    pot_xyz = _REFERENCE["pot_xyz"]
    return (
        math.hypot(float(pot_xyz[0]), float(pot_xyz[1])),
        math.atan2(float(pot_xyz[1]), float(pot_xyz[0])),
    )


def base_from_waist_rotation(station):
    """base←waist_yaw_link 的旋转矩阵，取法见 _BASE_CORRECTION_USE_TF。

    在底盘平移之前取一次；腰在平移期间不动，所以整段校正复用同一个矩阵。
    """
    if _BASE_CORRECTION_USE_TF:
        tf_pose = station.get_robot_handle().get("robot").mc.moveit_ctrler.get_transformation_between_frames(
            "base", "waist_yaw_link"
        )
        if tf_pose is None:
            print("TF base→waist_yaw_link 不可用，退回按指令腰角计算", flush=True)
        else:
            print("底盘校正旋转取自 TF（含实测腰角与躯干倾斜）", flush=True)
            return tf_pose.get_affine_matrix_m_ndarray()[:3, :3]
    print("底盘校正旋转按指令腰角生成（假设躯干直立）", flush=True)
    return Rotation(
        [0.0, 0.0, float(settings.PRESETS["waist_face_pot"][0])],
        rotation_form_type=Rotation.FormType.RPY,
    ).get_matrix_ndarray()


def plan_cartesian_shift(pot):
    """壶口平移回参考点所需的腰系水平位移，返回 (位移 xyz, 距离 m, 放弃原因)。

    z 分量清零：高度差交给弹道，底盘只在水平面上动。可以走时原因为 None。
    纯几何，不碰机器人，改判据前可以直接拿数值验。
    """
    shift = np.asarray(pot, dtype=float)[:3] - np.asarray(
        _REFERENCE["pot_xyz"], dtype=float
    )
    shift[2] = 0.0
    distance = float(np.linalg.norm(shift))
    if distance > _SHIFT_LIMIT_M:
        return shift, distance, f"待平移 {distance:.3f} m 超限，疑似误识别"
    if distance < MOVE_BY_MIN_DISTANCE_M:
        return shift, distance, (
            f"待平移 {distance * 1000:.0f} mm 不足底盘最小位移"
            f" {MOVE_BY_MIN_DISTANCE_M * 1000:.0f} mm"
        )
    return shift, distance, None


def correct_pot_pose(station, navigation, output_dir, *, confirm=None):
    """底盘纯平移把壶口拉回参考位置，走完复测一帧，返回最后一帧的 measure_pot 四元组。

    confirm 传入时会在下发前用一句描述回调一次，调试脚本借此插入人工确认。
    一帧都没识别成功时返回 None。
    """
    print(
        f"参考壶口 {[round(float(v), 4) for v in _REFERENCE['pot_xyz']]}",
        flush=True,
    )
    waist_to_base = base_from_waist_rotation(station)

    result = None
    for attempt in range(2):
        try:
            result = measure_pot(station, output_dir / f"pot{attempt}")
        except RuntimeError as error:
            print(f"壶口识别失败，跳过底盘校正：{error}", flush=True)
            break
        pot, depth_source = result[0], result[3]
        shift, distance, skip_reason = plan_cartesian_shift(pot)
        print(
            f"第 {attempt + 1} 次识别：壶口 {[round(float(v), 4) for v in pot]}"
            f"  腰系待平移 {[round(float(v) * 1000, 0) for v in shift[:2]]} mm"
            f"（合 {distance * 1000:.0f} mm）"
            f"  深度来源 {depth_source}",
            flush=True,
        )
        # 壶身前表面比壶口中心近约一个壶半径，撞上时待平移量会凭空差几十毫米。
        # 这里只报不拦，是否放行由操作员在确认那一步决定。
        if depth_source not in TRUSTED_DEPTH_SOURCES:
            print(
                f"注意：深度来源为 {depth_source}，不在 {TRUSTED_DEPTH_SOURCES} 内，"
                "待平移量含系统偏置",
                flush=True,
            )
        # 第二帧只复测不动，把实际残差留在日志里，用于和仿真预期对照
        if attempt:
            break
        if skip_reason is not None:
            print(f"{skip_reason}，底盘不动", flush=True)
            break
        move = np.matmul(waist_to_base, shift)
        if confirm is not None:
            confirm(
                f"底盘平移 前后 {move[0] * 1000:+.0f} mm、左右 {move[1] * 1000:+.0f} mm"
            )
        navigation.moveBy(float(move[0]), float(move[1]), 0.0)
        time.sleep(1)
    return result
