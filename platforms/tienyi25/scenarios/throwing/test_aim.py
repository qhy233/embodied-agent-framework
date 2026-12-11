"""投壶标定与验收：识别壶口 → 投掷 → 量落点偏差 → 产出 kappa 与参考点。

对应 AIM_CALIBRATION.md 第二部分。每次投掷只量两个数（落点相对壶口的前后 / 左右
偏差），射程由它与视觉给的壶坐标推出，故一批投掷同时喂两个标定量：

    落点 = 壶口 + R(α)·[前后, 左右]
    kappa   ← 落点水平距（不敏感，±5% 约值 18 mm）
    参考点  ← 落点本身（1:1 传到落点，精度主导项）

出手时刻输入 c 时走完整补偿流程（解算 → 转腰 → 复测 → 残差修正），即 §8 的验收。
参考点只能取 t_ref 处的投掷，其余出手时刻仅用于验证 kappa 与出手时刻无关。

本脚本会真实甩臂，且天轶2Pro 无遥控急停，每次执行前必须清场。
"""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
import statistics
import time

import aim
import settings
from arm_motion import direct_act_joints
from arrow_throw import throw_arrow
from deproject import deproject_uvd
from pot_vision import get_pot_opening_observation
from xrocs.core.config_loader import ConfigLoader
from xrocs.entity.station.TienYi2Pro.tienyi2_pro_ros2_station import TienYi2ProRos2Station
from xrocs.utils.path_manager import path_manager


def mkdir_eai_run_dir() -> Path:
    """在 ~/eai 下按当前时间新建本次运行的识别图目录。"""
    run_dir = Path.home() / "eai" / "aim_tests" / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"识别图保存目录：{run_dir}", flush=True)
    return run_dir


def measure_pot(robot_station, output_dir: Path) -> list[float]:
    """识别壶口并反投影，返回 waist_yaw_link 下的 [x, y, z]。"""
    observation = get_pot_opening_observation(robot_station, output_dir=output_dir)
    pot = [float(v) for v in deproject_uvd(robot_station, observation["opening_uvd"])[:3]]
    print(
        f"  壶口 R={math.hypot(pot[0], pot[1]):.4f} m"
        f"  α={math.degrees(math.atan2(pot[1], pot[0])):+.3f}°"
        f"  z={pot[2]:.4f} m  depth_source={observation['depth_source']}",
        flush=True,
    )
    return pot


if __name__ == "__main__":
    eai_run_dir = mkdir_eai_run_dir()
    config = ConfigLoader(path_manager.config_toml_path).get_config()
    robot_station = TienYi2ProRos2Station(
        robot_dict=config.get("robot", {}),
        camera_dict=config.get("camera", {}),
        hand_dict=config.get("hand", {}),
        force_sensor_dict=config.get("force_sensor", {}),
        control_rate_hz=config.get("basic", {}).get("control_rate_hz", 100),
    )
    robot = robot_station.get_robot_handle().get("robot")
    ready = settings.PRESETS["test_aim"]
    waist_face_pot = float(settings.PRESETS["waist_face_pot"][0])
    aim_config = settings.TASK["aim"]
    recheck = aim_config["recheck"]
    time_ref = float(aim_config["reference"]["release_time_s"])
    clamp = [float(v) for v in aim_config["release_clamp_s"]]
    samples = []
    try:
        # 0 模型自检：只读关节正运动学，不发指令。不与硬编码常数比对——配置或 URDF
        #   变了这里就跟着变，直接看输出是否符合预期。
        detail = aim.describe(robot_station)
        limit = float(settings.TASK["throw"]["id24_speed_limit_rad_s"])
        print(
            f"模型自检  swing_s={detail['swing_s']:.3f}s"
            f"  肘峰值 {detail['elbow_peak_speed_rad_s']:.2f}/限速 {limit:.1f} rad/s"
            f" → {'饱和' if detail['elbow_peak_speed_rad_s'] > limit else '不饱和'}\n"
            f"  R(t) 峰值 t={detail['peak_time_s']:.4f}s → {detail['peak_range_m']:.4f} m\n"
            f"  窗口 {clamp[0]:.3f}~{clamp[1]:.3f}s → 射程"
            f" {detail['clamp_range_m'][0]:.4f}~{detail['clamp_range_m'][1]:.4f} m\n"
            f"  工作点 t_ref={time_ref:.4f}s → R={detail['reference_range_m']:.4f} m"
            f"  A={math.degrees(detail['reference_azimuth_rad']):+.4f}°"
            f"  dR/dt={detail['reference_slope_m_s']:+.3f} m/s"
            f"（1 ms ≈ {abs(detail['reference_slope_m_s']):.1f} mm）\n"
            f"  kappa={float(aim_config['kappa']):.4f}",
            flush=True,
        )
        if detail["clamp_spans_peak"]:
            input("警告：release_clamp_s 跨越 R(t) 峰值，同一射程有两个解，请收窄到单调段；"
                  "确认后按 Enter 继续，Ctrl+C 终止：")

        # 1 转腰面向壶并识别一次，供固定腰角的标定轮次复用
        input("即将执行：车体升到投掷高度并转腰面向壶，确认安全后按 Enter 继续；Ctrl+C 终止：")
        robot_station.execute_action(
            {
                "body": {
                    "height": [settings.TASK["grasp"]["body_height_extract"]],
                    "pitch": [0.0],
                },
                "waist": {"position": [waist_face_pot]},
            }
        )
        time.sleep(3)
        input("即将执行：双臂回 ready 位，确认安全后按 Enter 继续；Ctrl+C 终止：")
        direct_act_joints(robot_station, "left", ready["left_arm"])
        direct_act_joints(robot_station, "right", ready["right_arm"])
        pot_fixed = measure_pot(robot_station, eai_run_dir / "init")
        print(f"  标定建议：先在 t_ref={time_ref:.4f} 连投 3~5 次定参考点与 kappa，"
              f"再换 1~2 个出手时刻各投 3 次验证一致性；输入 c 走完整补偿流程做验收",
              flush=True)

        while True:
            text = input(f"\n出手时刻 s（窗口 {clamp[0]:.3f}~{clamp[1]:.3f}，回车用 "
                         f"t_ref={time_ref:.4f}，c 走补偿流程，q 结束）：").strip().lower()
            if text == "q":
                break

            # 2 定出手时刻与目标壶位。标定轮次固定腰角复用首次识别；
            #   验收轮次走 §2 解算 + §2.1 复测，壶位随最终腰角换算。
            target, target_waist, final_waist = pot_fixed, waist_face_pot, waist_face_pot
            if text == "c":
                input("即将执行：腰角复位到 waist_face_pot，确认安全后按 Enter 继续；Ctrl+C 终止：")
                robot_station.execute_action({"waist": {"position": [waist_face_pot]}})
                first = measure_pot(robot_station, eai_run_dir / "c1")
                psi_2, release = aim.solve(robot_station, first, waist_face_pot)
                print(f"  解算 Δψ={math.degrees(psi_2 - waist_face_pot):+.3f}°"
                      f"  t_rel={release:.4f} s", flush=True)
                input(f"即将执行：腰转到 {math.degrees(psi_2):+.3f}°，确认安全后按 Enter 继续；Ctrl+C 终止：")
                robot_station.execute_action({"waist": {"position": [psi_2]}})
                target, target_waist, final_waist = first, waist_face_pot, psi_2

                if not bool(recheck["enabled"]):
                    print("  recheck.enabled=false，跳过复测", flush=True)
                else:
                    time.sleep(float(recheck["settle_s"]))
                    second = measure_pot(robot_station, eai_run_dir / "c2")
                    range_gap = math.hypot(second[0], second[1]) - math.hypot(first[0], first[1])
                    expect = math.atan2(first[1], first[0]) - (psi_2 - waist_face_pot)
                    azimuth_gap = math.atan2(second[1], second[0]) - expect
                    psi_3, release_2 = aim.solve(robot_station, second, psi_2)
                    residual = psi_3 - psi_2
                    print(f"  复测 ΔR={range_gap * 1000:+.1f} mm"
                          f"  Δα={math.degrees(azimuth_gap):+.3f}°"
                          f"  残差={math.degrees(residual):+.3f}°", flush=True)
                    if abs(range_gap) > float(recheck["range_tolerance_m"]):
                        print("  ★ 射程不一致超阈值，疑似误识别或底盘挪动，沿用首测", flush=True)
                    elif abs(azimuth_gap) > float(recheck["azimuth_tolerance_rad"]):
                        print("  ★ 方位偏离预期超阈值，疑似腰未到位或底盘挪动，沿用首测", flush=True)
                    elif abs(residual) > float(recheck["residual_limit_rad"]):
                        print("  ★ 残差超上限，判为故障，沿用首测", flush=True)
                    elif abs(residual) < float(recheck["residual_deadband_rad"]):
                        print("  残差在死区内，不再动腰", flush=True)
                        target, target_waist, release = second, psi_2, release_2
                    else:
                        input(f"即将执行：残差修正，腰转到 {math.degrees(psi_3):+.3f}°，确认安全后按 Enter 继续；Ctrl+C 终止：")
                        robot_station.execute_action({"waist": {"position": [psi_3]}})
                        target, target_waist = second, psi_2
                        release, final_waist = release_2, psi_3
            else:
                release = time_ref if not text else float(text)

            # 壶位是在 target_waist 下测的，落点偏差要在 final_waist 系下分解
            spin = final_waist - target_waist
            cos_s, sin_s = math.cos(-spin), math.sin(-spin)
            target = [cos_s * target[0] - sin_s * target[1],
                      sin_s * target[0] + cos_s * target[1], target[2]]
            azimuth = math.atan2(target[1], target[0])
            predicted = aim.landing(robot_station, release, pot_height_m=target[2])[0]
            print(f"  本次 t_rel={release:.4f} s  模型预测射程 {predicted:.4f} m"
                  f"  壶 R={math.hypot(target[0], target[1]):.4f} m", flush=True)

            # 3 准备手臂并投掷
            input("即将执行：双臂回 ready 位，确认安全后按 Enter 继续；Ctrl+C 终止：")
            direct_act_joints(robot_station, "left", ready["left_arm"])
            direct_act_joints(robot_station, "right", ready["right_arm"])
            robot_station.execute_action({"hand": {"position": {"right": settings.HANDS["guide"]}}})
            input("把箭放进右手，放好后按 Enter 抓紧：")
            for _ in range(10):
                robot_station.execute_action({"hand": {"position": {"right": settings.HANDS["grip"]}}})
                time.sleep(0.1)
            input("即将执行：进入投掷预备位，确认安全后按 Enter 继续；Ctrl+C 终止：")
            direct_act_joints(robot_station, "right", settings.PRESETS["throw_ready"]["right_arm"])
            time.sleep(3)
            # 投掷走 xrocs 位置流式接口，先交出手臂控制权
            robot.mc.deactivate_all_controllers(via_http=True, timeout_sec=3.0)
            robot.mc.disable_arm()
            time.sleep(2)
            input(f"即将执行：以出手时刻 {release:.4f} s 甩臂投掷，确认场地无人后按 Enter 继续；Ctrl+C 终止：")
            throw_arrow(robot_station, release_time=release)
            time.sleep(2)
            robot.mc.set_arm_mode(3, timeout_sec=3.0)
            robot.mc.enable_arm(timeout_sec=3.0)
            time.sleep(0.5)

            # 4 只量落点相对壶口的偏差：量小量比量到 waist_yaw 轴容易得多也准得多
            numbers = input("落点相对壶口的偏差「前后 左右」mm（越过壶口为正 / 机器人左侧为正，"
                            "落进壶里填 0 0）：").split()
            forward, left = float(numbers[0]) / 1000.0, float(numbers[1]) / 1000.0
            landing = (target[0] + forward * math.cos(azimuth) - left * math.sin(azimuth),
                       target[1] + forward * math.sin(azimuth) + left * math.cos(azimuth))
            measured = math.hypot(landing[0], landing[1])
            kappa = aim.kappa_for_range(robot_station, measured, release, pot_height_m=target[2])
            samples.append((release, landing, measured, kappa))
            print(f"  落点 ({landing[0]:.4f}, {landing[1]:.4f})  射程 {measured:.4f} m"
                  f"（模型 {predicted:.4f}）  kappa={kappa:.4f}", flush=True)
    except Exception as error:
        print(f"发生错误: {error}", flush=True)
        raise
    finally:
        # 5 汇总：按出手时刻分组给 σ_R 与 kappa，t_ref 组的平均落点即新参考点
        if samples:
            print("\n===== 标定汇总 =====", flush=True)
            grouped = {}
            for release, landing, measured, kappa in samples:
                grouped.setdefault(round(release, 6), []).append((landing, measured, kappa))
            for release, items in sorted(grouped.items()):
                ranges = [item[1] for item in items]
                spread = statistics.pstdev(ranges) * 1000.0 if len(ranges) > 1 else float("nan")
                print(f"  t_rel={release:.4f}  n={len(items)}"
                      f"  射程中位数 {statistics.median(ranges):.4f} m"
                      f"  σ_R={spread:.0f} mm"
                      f"  kappa 中位数 {statistics.median([item[2] for item in items]):.4f}",
                      flush=True)

            all_kappa = [item[3] for item in samples]
            print(f"\nkappa 中位数 {statistics.median(all_kappa):.4f}，"
                  f"极差 {max(all_kappa) - min(all_kappa):.4f}"
                  f"（<0.03 则与出手时刻无关，可用解析曲线）", flush=True)

            reference = grouped.get(round(time_ref, 6))
            if reference:
                landings = [item[0] for item in reference]
                mean_x = sum(item[0] for item in landings) / len(landings)
                mean_y = sum(item[1] for item in landings) / len(landings)
                print(f'参考点（{len(landings)} 次平均落点，精度 ≈ σ_R/√{len(landings)}）：\n'
                      f'  "reference": {{"pot_xyz": [{mean_x:.4f}, {mean_y:.4f}, {pot_fixed[2]:.4f}],'
                      f' "release_time_s": {time_ref}}}', flush=True)
            else:
                print(f"参考点：本次未在 t_ref={time_ref:.4f} 处投掷，无法更新", flush=True)

            print("σ_R 决定补偿收益上限：靶半径 45 mm 下 <25mm 命中 93%，40mm 74%，60mm 55%；"
                  ">60mm 应先解决重复性（AIM_CALIBRATION.md §6、§12）", flush=True)
        robot_station.shutdown()
