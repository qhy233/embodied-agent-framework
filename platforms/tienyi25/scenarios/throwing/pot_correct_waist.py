"""壶口位姿校正：底盘只走横移把径向拉回参考值，复测一帧后转腰对方位。

极坐标下两个自由度严格解耦：沿视线的纯径向平移不改变方位（p - dR*p_hat 与 p 同向），
绕竖直轴转腰不改变距离（R 是该旋转的不变量）。于是底盘只负责把 R 拉回参考值，方位
全部交给腰——腰是带编码器的位置环关节，底盘是里程计开环，横向精度差一个量级。

全程在极坐标下做，两步：

    第一步 底盘沿自身 y 轴走 d，让到壶口的距离从 r1 变成 r0。d 由余弦定理精确解出，
           不做线性化，推导与符号约定见 plan_lateral_shift。
    第二步 复测一帧（同时验证第一步的落点），再转腰把方位从 a2 拧到 a0。

关键在顺序：腰角必须在底盘走完、**重新识别一帧之后**再算。若用同一帧数据同时下发
底盘与腰，底盘那 25 mm 执行误差会原样留在方位上，腰角无从知晓，分解就白做了。

极坐标下这两步严格解耦：第一步只改距离不改（走完复测到的）方位怎么用，第二步绕竖直轴
转腰只改方位、距离是该旋转的不变量。所以理想情况下一步平移 + 一步转腰就精确到位。

底盘那一步只走横移，不走前后。waist_face_pot = -1.57 时壶在底盘系的方位约 -98 度，
视线离横移轴只有 8 度，纯横移的放大倍数约 1.010 且正负对称；反过来纯前后的放大倍数
超过 7 倍，而且径向差 40 mm 以上直接无解——沿前进轴那条直线离壶最近只能到 2.0415 m，
够不到参考的 2.0617 m。更要紧的是单轴下发：横移与前后的执行增益若不同（2026-08-12
实测疑似 2.02 与 0.91），混着下发会把合成位移的方向扭歪，那不是任何单一比例能修的；
只压一个轴则标一个系数就能整体压掉。

蒙特卡洛（底盘执行 sigma 25 mm、腰关节 0.005 rad、方位测量 2 px、深度 10 mm）：

    笛卡尔 底盘做全部（test_navigation_correct.py）  横向 25.6 mm  径向 26.8 mm
    极坐标 开环，同一帧同时下发                       横向 27.4 mm  径向 27.1 mm
    极坐标 闭环，底盘径向 -> 复测 -> 腰方位（本模块）    横向 11.3 mm  径向 27.0 mm
    只转腰 完全不动底盘                              横向 11.3 mm  径向 99.2 mm

径向那一步不能省：参考点 1.958 m 紧贴可达上界（出手窗口 1.478~2.098 m），往远只剩
140 mm，不把 R 拉回窗口中间的话约 8% 的情况根本投不到。
"""

from __future__ import annotations

import math
import time

import numpy as np

import settings
from navigation.navigation_graph import MOVE_BY_MIN_DISTANCE_M
from pot_correct import TRUSTED_DEPTH_SOURCES, measure_pot, reference_polar

_CONFIG = settings.TASK["aim"]
_REFERENCE = _CONFIG["reference"]
# 视线与底盘横移轴的夹角余弦低于这个值就不做径向校正：只走横移的放大倍数是它的倒数，
# 0.3 对应夹角 72.5 度、放大 3.3 倍，再大就该换姿态而不是硬走
_MIN_COS_TO_LATERAL = 0.3
# 径向差超过这个值当误识别，整段校正放弃
_RANGE_ERROR_LIMIT_M = 0.5


def current_waist_yaw(station):
    """实测腰偏航（rad），读不到退回 waist_face_pot 预设。"""
    waist_pos = station.get_robot_handle().get("robot").state.get_waist_pos_list()
    if not waist_pos:
        print("读不到腰关节实测值，腰偏航退回 waist_face_pot 预设", flush=True)
        return float(settings.PRESETS["waist_face_pot"][0])
    return float(waist_pos[0])


def plan_lateral_shift(pot, pot_range, reference_range, lateral_axis):
    """余弦定理精确解：底盘沿横移轴走多远能让到壶口的距离正好等于 r0。

    记 p 为壶口在腰系的位置向量、r1 = |p| 的水平模、u 为底盘 +y（左）在腰系里的单位
    方向、d 为沿 u 的带符号位移（d > 0 即底盘左移，直接喂 moveBy(0, d, 0)）。底盘平移
    只挪腰系原点、不改朝向，所以走完之后壶在腰系里是 p - d*u。于是 O（当前位置）、
    O'（走完的位置）、P（壶口）构成三角形，三边 d、r1、r0，d 与 r1 的夹角 gamma 满足

        cos(gamma) = (p·u) / r1

    余弦定理 r0^2 = d^2 + r1^2 - 2*d*r1*cos(gamma)，解出

        d = r1*cos(gamma) ± sqrt(r0^2 - (r1*sin(gamma))^2)

    取 |d| 小的那个根（两个根是同一条直线上离 P 距离都为 r0 的两点，近的那个省行程）。
    根号内为负说明这条直线离壶最近也有 r1*|sin(gamma)| > r0，走到头都够不着，无解。

    gamma 必须由 p·u 现算，不要写成 a1 + pi/2 那类闭式：腰相对底盘转了 psi，真实关系是
    gamma = pi/2 - psi - a1，漏掉 psi 会整个错开。本项目 psi = -1.57、a1 ≈ -8 deg 时
    gamma ≈ 172 deg，而 a1 + pi/2 只有 82 deg，cos 从 -0.99 变成 +0.14，完全不是一回事。

    返回 (横移量 m, gamma deg, 放弃原因)；可以走时原因为 None。
    纯几何，不碰机器人，改判据前可以直接拿数值验。
    """
    projection = float(np.dot(pot, lateral_axis))
    cos_gamma = projection / pot_range
    gamma_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_gamma))))
    if abs(cos_gamma) < _MIN_COS_TO_LATERAL:
        return 0.0, gamma_deg, (
            f"视线与横移轴夹角 {min(gamma_deg, 180.0 - gamma_deg):.1f} deg 过大，"
            f"只走横移要放大 {1.0 / max(abs(cos_gamma), 1e-9):.1f} 倍"
        )
    # 垂距 = 横移轴这条直线离壶最近能到多少
    perpendicular = pot_range * math.sqrt(max(0.0, 1.0 - cos_gamma * cos_gamma))
    discriminant = reference_range * reference_range - perpendicular * perpendicular
    if discriminant < 0.0:
        return 0.0, gamma_deg, (
            f"横移轴离壶最近 {perpendicular:.4f} m，已大于目标 r0={reference_range:.4f} m，"
            "只走横移无解"
        )
    root = math.sqrt(discriminant)
    lateral = min(projection - root, projection + root, key=abs)
    # moveBy 不做下限保护，小于底盘最小位移会抛 ChassisNavError
    if abs(lateral) < MOVE_BY_MIN_DISTANCE_M:
        return lateral, gamma_deg, (
            f"横移量 {lateral * 1000:+.0f} mm 不足底盘最小位移"
            f" {MOVE_BY_MIN_DISTANCE_M * 1000:.0f} mm"
        )
    return lateral, gamma_deg, None


def correct_pot_pose_waist(station, navigation, output_dir, waist_action):
    """底盘横移拉回径向 -> 复测 -> 转腰对方位。

    返回 (复核帧的 measure_pot 四元组, 底盘横移量 m)：横移量是本次校正在底盘 y 方向
    实际下发的位移（转腰不动底盘，所以这就是全部底盘位移），供调用方在开环返程时扣掉，
    否则每轮都会残留一个校正量的漂移。没做横移时为 0.0；复核帧识别失败时四元组为 None。

    waist_action 传执行腰动作的可调用对象（脚本里通常是
    execute_synced_waist_leg_action），按 (station, action) 调用。
    """
    chassis_lateral_m = 0.0
    reference_range, reference_azimuth = reference_polar()
    print(
        f"参考壶口 {[round(float(v), 4) for v in _REFERENCE['pot_xyz']]}"
        f"  R={reference_range:.4f} m"
        f"  方位={math.degrees(reference_azimuth):+.3f} deg",
        flush=True,
    )

    # 横移轴取底盘 +y（左）在腰系里的方向，按实测腰角算，假设躯干直立。
    # 这个方向在底盘平移之前取，而转腰在平移之后，两步不会互相污染。
    waist_yaw = current_waist_yaw(station)
    lateral_axis = np.array([math.sin(waist_yaw), math.cos(waist_yaw), 0.0])
    print(
        f"腰偏航 {waist_yaw:+.4f} rad"
        f"  底盘横移轴在腰系 = {[round(float(v), 6) for v in lateral_axis]}",
        flush=True,
    )

    measure_count = 0
    max_attempts = 5
    while measure_count < max_attempts:
        measure_count += 1
        try:
            pot, pot_range, pot_azimuth, depth_source = measure_pot(
                station, output_dir / f"pot{measure_count}"
            )
        except RuntimeError as error:
            print(f"壶口识别失败，跳过后续校正：{error}", flush=True)
            break
        range_error = pot_range - reference_range
        azimuth_error = pot_azimuth - reference_azimuth
        print(
            f"第 {measure_count} 次识别：壶口 {[round(float(v), 4) for v in pot]}"
            f"  R={pot_range:.4f} m（差 {range_error * 1000:+.0f} mm）"
            f"  方位差 {math.degrees(azimuth_error):+.3f} deg"
            f"（横向 {pot_range * azimuth_error * 1000:+.0f} mm）"
            f"  深度来源 {depth_source}",
            flush=True,
        )
        # 壶身前表面比壶口中心近约一个壶半径，撞上时 R 会凭空差几十毫米且校正无从
        # 察觉，此时只报警不做径向校正；方位来自像素射线方向，对深度几乎不敏感，照转。
        if depth_source not in TRUSTED_DEPTH_SOURCES:
            print(
                f"深度来源为 {depth_source}，不在 {TRUSTED_DEPTH_SOURCES} 内，"
                "R 含系统偏置，本次不做径向校正",
                flush=True,
            )

        # 优先做底盘校正（如果径向差超容差）
        if abs(range_error) > float(_CONFIG["recheck"]["range_tolerance_m"]):
            if depth_source not in TRUSTED_DEPTH_SOURCES:
                print("深度来源不可信，跳过底盘校正", flush=True)
                break
            if abs(range_error) > _RANGE_ERROR_LIMIT_M:
                print(
                    f"径向差 {range_error:+.3f} m 超限，疑似误识别，跳过底盘校正",
                    flush=True,
                )
                break
            if 0.015 < abs(range_error) < 0.020:
                lateral = 0.0205 * (1 if range_error > 0 else -1)
                print(f"径向差 {range_error * 1000:+.0f} mm 在 15-20mm 范围，直接移动 {lateral * 1000:+.0f} mm", flush=True)
            else:
                lateral, gamma_deg, skip_reason = plan_lateral_shift(
                    pot, pot_range, reference_range, lateral_axis
                )
                if skip_reason is not None:
                    print(f"{skip_reason}，底盘不动", flush=True)
                    break
            try:
                navigation.moveBy(0.0, lateral, 0.0)
            except Exception as error:
                print(f"底盘横移失败：{error}，停止校正", flush=True)
                break
            chassis_lateral_m += lateral
            time.sleep(2)
            continue  # 重新识别，继续校正

        # 径向已到位，转腰处理方位
        if abs(azimuth_error) < float(_CONFIG["recheck"]["residual_deadband_rad"]):
            print("方位差在死区内，腰不动", flush=True)
            break
        if abs(azimuth_error) > float(_CONFIG["max_waist_correction_rad"]):
            print(
                f"方位差 {math.degrees(azimuth_error):+.2f} deg 超过腰的修正上限，"
                "跳过转腰",
                flush=True,
            )
            break
        # 壶在腰系的方位 a = a_world - psi，要让 a 等于参考值，目标腰角就是
        # psi + (a - a_ref)，基准必须用实测腰角：用预设的话会把腰的跟踪误差留在方位里。
        # 俯仰仍按预设下发，那是期望值而不是当前漂移。
        waist_yaw = current_waist_yaw(station)
        waist_target = [
            waist_yaw + azimuth_error,
            float(settings.PRESETS["waist_face_pot"][1]),
        ]
        print(
            f"转腰：腰偏航 {waist_yaw:+.4f} -> {waist_target[0]:+.4f} rad"
            f"（{math.degrees(azimuth_error):+.2f} deg）",
            flush=True,
        )
        try:
            waist_action(station, {"waist": {"position": waist_target}})
        except Exception as error:
            print(f"转腰失败：{error}", flush=True)
        time.sleep(1)
        break

    # 校正结果复核：只看不动，把实际残差记下来，用于和仿真预期对照
    try:
        result = measure_pot(station, output_dir / "pot_final")
    except RuntimeError as error:
        print(f"复核识别失败：{error}", flush=True)
        return None, chassis_lateral_m
    print(
        f"复核：壶口 {[round(float(v), 4) for v in result[0]]}"
        f"  R={result[1]:.4f} m  方位={math.degrees(result[2]):+.3f} deg"
        f"  深度来源 {result[3]}",
        flush=True,
    )
    print(
        f"校正后残差：径向 {(result[1] - reference_range) * 1000:+.0f} mm、"
        f"横向 {result[1] * (result[2] - reference_azimuth) * 1000:+.0f} mm"
        f"（底盘为校正走了 {chassis_lateral_m * 1000:+.0f} mm 横移）",
        flush=True,
    )
    return result, chassis_lateral_m
