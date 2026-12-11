#!/usr/bin/env python3
"""腕部视觉引导、沿 TCP 物理正前方接近的笛卡尔抓取流水线。

默认只识别、换算并打印目标；添加 ``--execute`` 后才会移动机械臂。
"""

from __future__ import annotations

import argparse
from datetime import datetime
from functools import partial
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import time
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE_USE_ROOT = ROOT.parent / "base_use"
for path in (ROOT, BASE_USE_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

# xrocs运行在eai环境，YOLO和PyTorch已安装在机器人现有的两个目录中。
# 使用append避免覆盖eai/xrocs优先级。
for path in (
    Path("/home/robot/.local/lib/python3.12/site-packages"),
    Path("/home/robot/yolo26_test/.venv/lib/python3.12/site-packages"),
):
    if path.is_dir() and str(path) not in sys.path:
        sys.path.append(str(path))

from agent.perception.deprojector import Deprojector  # noqa: E402
from agent.tcp_forward import (  # noqa: E402
    build_grasp_waypoints,
    build_linear_waypoints,
    forward_axis_in_waist,
    plan_grasp_geometry,
    pose_to_array,
)
from rule_based_moveit_station import (  # noqa: E402
    POSES_PATH,
    RuleBasedStation,
    load_pose,
)
from vision import (  # noqa: E402
    ProductNotDetectedError,
    RosWristCamera,
    ShopVision,
    aliases_from_mapping,
    camera_config_from_mapping,
    load_vision_config,
    detect_products,
    resolve_product_id,
)
from xrocs.common.data_type import Coordinate, PoseArray, Rotation  # noqa: E402


DEFAULT_CALIBRATION = ROOT / "agent/perception/config/camera_calibration.json"
DEFAULT_VISION_CONFIG = ROOT / "vision/vision.json"
DEFAULT_OUTPUT_ROOT = ROOT / "runs/vision_grasp"
PREPARE_SCRIPT = BASE_USE_ROOT / "rule_based_moveit_station.py"


class CalibrationCheckedCamera:
    """拒绝与标定内参分辨率不一致的相机帧。"""

    def __init__(self, camera: Any, expected_size: Sequence[int]) -> None:
        self.camera = camera
        self.expected_size = tuple(int(value) for value in expected_size)

    def snapshots(self, count: int):
        frames = self.camera.snapshots(count)
        for _, _, intrinsics in frames:
            actual = (int(intrinsics.width), int(intrinsics.height))
            if actual != self.expected_size:
                raise RuntimeError(
                    "相机分辨率与标定不一致："
                    f"当前={actual[0]}x{actual[1]}，"
                    f"标定={self.expected_size[0]}x{self.expected_size[1]}。"
                    "禁止直接反投影，请重新配置相机或生成对应内参。"
                )
        return frames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "name",
        help="任务名称；同时用于查询poses.yaml位姿和视觉商品名称",
    )
    parser.add_argument("--hand", choices=("left", "right"), required=True)
    parser.add_argument(
        "--prepare-pose",
        help="覆盖准备位姿名称；默认与任务名称相同",
    )
    parser.add_argument("--poses-file", type=Path, default=POSES_PATH)
    parser.add_argument("--vision-config", type=Path, default=DEFAULT_VISION_CONFIG)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument(
        "--yolo-confidence",
        type=float,
        default=0.25,
        help="传给YOLO model.predict(conf=...)的阈值，默认0.25",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        help="最终观测最低置信度；默认与--yolo-confidence相同",
    )
    parser.add_argument(
        "--forward-offset-m",
        type=float,
        default=0.19,
        help="物体到TCP的前向间距；沿TCP局部-Z反方向保留，默认0.19m",
    )
    parser.add_argument(
        "--x-offset-m",
        type=float,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--tcp-waypoint-step-m",
        type=float,
        default=0.05,
        help="组合Cartesian路径点间距，默认0.05m",
    )
    parser.add_argument(
        "--max-forward-distance-m",
        type=float,
        default=1,
        help="单次沿TCP物理正前方接近的硬上限，默认1.0m",
    )
    parser.add_argument(
        "--max-forward-z-component",
        type=float,
        default=1,
        help="TCP前向在腰部Z轴的绝对分量上限，默认1.0",
    )
    parser.add_argument(
        "--max-axis-step-m",
        type=float,
        help="可选：单轴总位移安全上限；默认不限制总位移",
    )
    parser.add_argument(
        "--max-cartesian-segment-m",
        type=float,
        default=0.08,
        help="每段Cartesian Path允许的最大距离，默认0.08 m",
    )
    parser.add_argument("--speed", type=float, default=0.03)
    parser.add_argument("--acceleration", type=float, default=0.03)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument(
        "--settle-seconds",
        type=float,
        default=1.0,
        help="每个动作完成后的安全等待时间，默认3秒",
    )
    parser.add_argument(
        "--lift-z-m",
        type=float,
        default=0.02,
        help="闭爪后Z轴抬升距离，默认0.02m",
    )
    parser.add_argument(
        "--skip-lift",
        action="store_true",
        help="闭爪后跳过Z轴抬升；其余抓取流程保持不变",
    )
    parser.add_argument(
        "--gripper-close-value",
        type=float,
        default=1.0,
        help="夹爪闭合目标，0.0为全开、1.0为全闭，默认1.0",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="识别结果根目录；每次运行会创建时间戳子目录",
    )
    parser.add_argument(
        "--save-best-image",
        type=Path,
        help="覆盖本次识别图片路径；默认保存到时间戳结果目录",
    )
    parser.add_argument(
        "--skip-prepare",
        action="store_true",
        help="跳过准备位姿；仅在机械臂已处于正确静止位姿时使用",
    )
    parser.add_argument(
        "--skip-camera-service-check",
        action="store_true",
        help="跳过 realsense_hand.service 状态检查",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="由plan_and_execute规划并执行横向对准→TCP局部-Z接近→抓取→反向退回",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="完成视觉和组合Cartesian规划，但不执行机械臂或夹爪",
    )
    parser.add_argument(
        "--approach-only",
        action="store_true",
        help="执行视觉对准和接近后立即退回，不闭爪、不抬升；必须配合--execute",
    )
    args = parser.parse_args()

    if args.frames <= 0:
        parser.error("--frames 必须大于0")
    if not 0.0 <= args.yolo_confidence <= 1.0:
        parser.error("--yolo-confidence 必须在[0,1]范围内")
    if args.min_confidence is not None and not 0.0 <= args.min_confidence <= 1.0:
        parser.error("--min-confidence 必须在[0,1]范围内")
    if args.max_axis_step_m is not None and args.max_axis_step_m <= 0.0:
        parser.error("--max-axis-step-m 必须大于0")
    if args.max_cartesian_segment_m <= 0.0:
        parser.error("--max-cartesian-segment-m 必须大于0")
    if args.forward_offset_m < 0.0:
        parser.error("--forward-offset-m不能为负数")
    if args.x_offset_m is not None:
        if args.x_offset_m >= 0.0:
            parser.error("兼容参数--x-offset-m必须为负数")
        if args.forward_offset_m != 0.19:
            parser.error("--forward-offset-m不能与--x-offset-m同时使用")
        args.forward_offset_m = -args.x_offset_m
    if args.tcp_waypoint_step_m <= 0.0:
        parser.error("--tcp-waypoint-step-m必须大于0")
    if args.max_forward_distance_m <= 0.0:
        parser.error("--max-forward-distance-m必须大于0")
    if not 0.0 < args.max_forward_z_component <= 1.0:
        parser.error("--max-forward-z-component必须在(0,1]范围内")
    if args.execute and args.plan_only:
        parser.error("--execute不能与--plan-only同时使用")
    if args.approach_only and not args.execute:
        parser.error("--approach-only必须配合--execute")
    if (
        args.max_axis_step_m is not None
        and args.max_cartesian_segment_m > args.max_axis_step_m
    ):
        parser.error("--max-cartesian-segment-m 不能大于 --max-axis-step-m")
    if not 0.0 < args.speed <= 1.0 or not 0.0 < args.acceleration <= 1.0:
        parser.error("--speed 和 --acceleration 必须在(0,1]范围内")
    if args.timeout <= 0.0 or args.settle_seconds < 0.0 or args.lift_z_m <= 0.0:
        parser.error(
            "--timeout和--lift-z-m必须大于0，--settle-seconds不能为负"
        )
    if not 0.0 <= args.gripper_close_value <= 1.0:
        parser.error("--gripper-close-value 必须在[0,1]范围内")
    return args


def require_camera_service() -> None:
    result = subprocess.run(
        ["systemctl", "is-active", "--quiet", "realsense_hand.service"],
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "腕部相机服务未运行。请先执行："
            "sudo systemctl start realsense_hand.service"
        )


def require_yolo_runtime() -> None:
    """在任何实机运动前确认YOLO和PyTorch可以加载。"""
    try:
        import torch  # noqa: F401
        from ultralytics import YOLO  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "YOLO运行环境不完整；需要同时加载机器人用户site-packages和"
            "/home/robot/yolo26_test/.venv。程序未发送运动指令。"
        ) from exc


def execute_prepare_pose(
    pose_name: str,
    poses_path: Path,
    args: argparse.Namespace,
) -> None:
    """通过已验证的独立CLI执行准备位姿，并等待其完整退出。"""
    command = [
        sys.executable,
        str(PREPARE_SCRIPT),
        "--poses-file",
        str(poses_path),
        "pose",
        pose_name,
        "--speed",
        str(args.speed),
        "--acceleration",
        str(args.acceleration),
        "--timeout",
        str(args.timeout),
        "--execute",
    ]
    print(f"执行准备位姿命令：{shlex.join(command)}", flush=True)
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"准备位姿命令失败，退出码={result.returncode}；停止后续抓取任务"
        )


def validate_axis_steps(
    current_xyz: Sequence[float],
    target_xyz: Sequence[float],
    limit_m: float,
) -> None:
    deltas = {
        axis: abs(float(target) - float(current))
        for axis, current, target in zip("xyz", current_xyz, target_xyz)
    }
    too_large = {axis: value for axis, value in deltas.items() if value > limit_m}
    if too_large:
        details = ", ".join(f"{axis}={value:.3f}m" for axis, value in too_large.items())
        raise RuntimeError(
            f"腰部坐标分量超过安全上限 {limit_m:.3f}m：{details}"
        )


def validate_pose_hand(pose: dict[str, Any], hand: str, pose_name: str) -> None:
    """确保命名位姿只包含调用方选择的机械臂。"""
    joints = {int(key) for key in pose.get("joints", {})}
    selected = set(range(11, 18) if hand == "left" else range(21, 28))
    opposite = set(range(21, 28) if hand == "left" else range(11, 18))
    missing = sorted(selected - joints)
    if missing:
        raise RuntimeError(
            f"位姿 {pose_name!r} 不包含完整{hand}臂关节；缺少：{missing}"
        )
    unexpected = sorted(opposite & joints)
    if unexpected:
        raise RuntimeError(
            f"位姿 {pose_name!r} 同时包含另一侧手臂关节：{unexpected}；"
            "单手视觉抓取位姿必须只控制所选手臂"
        )


def validate_prepare_pose_if_enabled(
    skip_prepare: bool,
    poses_path: Path,
    pose_name: str,
    hand: str,
) -> None:
    """跳过准备位姿时，不读取poses.yaml，也不要求任务名存在于位姿表。"""
    if skip_prepare:
        return
    _, pose = load_pose(poses_path, pose_name)
    validate_pose_hand(pose, hand, pose_name)


def get_moveit_tcp(
    controller: RuleBasedStation,
    hand: str,
) -> np.ndarray:
    """直接读取 MoveIt 的 ``waist_yaw_link -> <hand>_tcp_link``。"""

    pose = controller.moveit.get_transformation_between_frames(
        "waist_yaw_link",
        f"{hand}_tcp_link",
    )
    return pose_to_array(pose)


def moveit_result_ok(result: Any, hand: str) -> bool:
    overall_ok, arm_results = result
    arm_result = arm_results[0] if hand == "left" else arm_results[1]
    return bool(overall_ok) and arm_result == 1


def send_cartesian_waypoints(
    controller: RuleBasedStation,
    hand: str,
    waypoints_data: Sequence[Sequence[float]],
    *,
    mode: str,
    motion_id: int,
) -> Any:
    """以腰部系绝对位姿发送保持姿态不变的 Cartesian waypoints。"""

    if not waypoints_data:
        raise ValueError("Cartesian waypoints不能为空")
    waypoints = PoseArray(
        pose_array_data=[list(map(float, waypoint)) for waypoint in waypoints_data],
        coordinate_system_type=Coordinate.CoordinateSystem.WAIST_YAW_LINK,
        rotation_form_type=Rotation.FormType.XYZW,
    )
    return controller.moveit.reach_cartesian_and_wait(
        group=f"{hand}_arm",
        mode=mode,
        use_cartesian_path=True,
        left_motion_id=motion_id if hand == "left" else None,
        right_motion_id=motion_id if hand == "right" else None,
        left_waypoints=waypoints if hand == "left" else None,
        right_waypoints=waypoints if hand == "right" else None,
        vel_scale=controller.speed,
        acc_scale=controller.acceleration,
        timeout=controller.timeout,
    )


def plan_then_execute_waypoints(
    controller: RuleBasedStation,
    hand: str,
    waypoints: Sequence[Sequence[float]],
    *,
    motion_id: int,
    label: str,
    execute: bool,
    position_tolerance_m: float = 0.007,
) -> tuple[int, np.ndarray | None]:
    """规划模式只发 plan；执行模式只发一次 plan_and_execute。"""

    if not execute:
        print(f"{label}：发送 PLAN，共{len(waypoints)}个waypoint", flush=True)
        plan_result = send_cartesian_waypoints(
            controller,
            hand,
            waypoints,
            mode="plan",
            motion_id=motion_id,
        )
        print(f"{label} PLAN result: {plan_result}", flush=True)
        if not moveit_result_ok(plan_result, hand):
            raise RuntimeError(f"{label} Cartesian Path规划失败；未发送执行命令")
        motion_id += 1
        return motion_id, None

    controller._prepare_arm()
    print(
        f"{label}：发送 PLAN_AND_EXECUTE，共{len(waypoints)}个waypoint",
        flush=True,
    )
    execute_result = send_cartesian_waypoints(
        controller,
        hand,
        waypoints,
        mode="plan_and_execute",
        motion_id=motion_id,
    )
    print(f"{label} EXECUTE result: {execute_result}", flush=True)
    if not moveit_result_ok(execute_result, hand):
        raise RuntimeError(f"{label} Cartesian Path执行失败")
    motion_id += 1

    time.sleep(0.3)
    final_pose = get_moveit_tcp(controller, hand)
    target_xyz = np.asarray(waypoints[-1][:3], dtype=np.float64)
    target_error = float(np.linalg.norm(final_pose[:3] - target_xyz))
    print(
        f"{label}完成：target={target_xyz.tolist()}，"
        f"actual={final_pose[:3].tolist()}，error={target_error:.6f}m",
        flush=True,
    )
    if target_error > position_tolerance_m:
        raise RuntimeError(
            f"{label}末端误差{target_error:.6f}m超过"
            f"{position_tolerance_m:.6f}m"
        )
    return motion_id, final_pose


def move_cartesian_axis(
    controller: RuleBasedStation,
    hand: str,
    axis: str,
    axis_value: float,
    quaternion: Sequence[float],
    motion_id: int,
) -> list[float]:
    """读取真实TCP，只改变一个位置轴，并执行一段Cartesian Path。"""
    current = get_moveit_tcp(controller, hand)
    target = [float(value) for value in current[:3]]
    target["xyz".index(axis)] = float(axis_value)
    target.extend(float(value) for value in quaternion)
    waypoints = PoseArray(
        pose_array_data=[target],
        coordinate_system_type=Coordinate.CoordinateSystem.WAIST_YAW_LINK,
        rotation_form_type=Rotation.FormType.XYZW,
    )
    result = controller.moveit.reach_cartesian_and_wait(
        group=f"{hand}_arm",
        mode="plan_and_execute",
        use_cartesian_path=True,
        left_motion_id=motion_id if hand == "left" else None,
        right_motion_id=motion_id if hand == "right" else None,
        left_waypoints=waypoints if hand == "left" else None,
        right_waypoints=waypoints if hand == "right" else None,
        vel_scale=controller.speed,
        acc_scale=controller.acceleration,
        timeout=controller.timeout,
    )
    overall_ok, arm_results = result
    arm_ok = arm_results[0] if hand == "left" else arm_results[1]
    print(f"{axis.upper()}轴 MoveIt result: {result}", flush=True)
    # xrocs动作报告协议返回整数1/0，而不是Python单例True/False。
    if not (bool(overall_ok) and arm_ok == 1):
        raise RuntimeError(f"{axis.upper()}轴 Cartesian Path 规划或执行失败")
    return target


def next_axis_segment_value(
    current_value: float,
    target_value: float,
    max_segment_m: float,
) -> float:
    """计算下一个单轴目标，确保该段距离不超过max_segment_m。"""
    if max_segment_m <= 0.0:
        raise ValueError("max_segment_m必须大于0")
    delta = float(target_value) - float(current_value)
    if abs(delta) <= max_segment_m:
        return float(target_value)
    return float(current_value) + math.copysign(max_segment_m, delta)


def move_cartesian_axis_segmented(
    controller: RuleBasedStation,
    hand: str,
    axis: str,
    axis_value: float,
    quaternion: Sequence[float],
    motion_id: int,
    max_segment_m: float,
) -> int:
    """将单轴长距离拆段；每段前读取真实TCP，段间连续执行。"""
    axis_index = "xyz".index(axis)
    initial = get_moveit_tcp(controller, hand)
    initial_distance = abs(float(axis_value) - float(initial[axis_index]))
    min_segment_m = min(0.01, max_segment_m)
    active_segment_m = max_segment_m
    max_attempts = max(1, math.ceil(initial_distance / min_segment_m) + 10)
    tolerance_m = 1e-4

    for segment_index in range(1, max_attempts + 1):
        current = get_moveit_tcp(controller, hand)
        current_value = float(current[axis_index])
        remaining = float(axis_value) - current_value
        if abs(remaining) <= tolerance_m:
            return motion_id

        segment_target = next_axis_segment_value(
            current_value, axis_value, active_segment_m
        )
        print(
            f"{axis.upper()}轴分段{segment_index}：current={current_value:.6f}, "
            f"segment_target={segment_target:.6f}, "
            f"final_target={axis_value:.6f}, step={abs(segment_target-current_value):.6f}m",
            flush=True,
        )
        try:
            move_cartesian_axis(
                controller,
                hand,
                axis,
                segment_target,
                quaternion,
                motion_id,
            )
        except RuntimeError as exc:
            motion_id += 1
            if active_segment_m <= min_segment_m + 1e-12:
                latest = get_moveit_tcp(controller, hand)
                latest_value = float(latest[axis_index])
                raise RuntimeError(
                    f"{axis.upper()}轴在最小分段{min_segment_m:.3f}m下仍规划失败；"
                    f"actual={latest_value:.6f}m，target={axis_value:.6f}m，"
                    f"remaining={abs(float(axis_value)-latest_value):.6f}m"
                ) from exc
            active_segment_m = max(min_segment_m, active_segment_m / 2.0)
            print(
                f"{axis.upper()}轴当前分段规划失败，自动缩短为"
                f"{active_segment_m:.3f}m后重试",
                flush=True,
            )
            continue
        motion_id += 1
        # MoveIt成功执行以最终值为目标的末段后，允许5 mm实际跟踪误差；
        # 超过该范围才继续发送修正命令。
        if math.isclose(segment_target, float(axis_value), abs_tol=1e-12):
            final_pose = get_moveit_tcp(controller, hand)
            final_error = abs(float(axis_value) - float(final_pose[axis_index]))
            print(
                f"{axis.upper()}轴完成：actual={final_pose[axis_index]:.6f}, "
                f"target={axis_value:.6f}, error={final_error:.6f}m",
                flush=True,
            )
            if final_error <= 0.005:
                return motion_id
            print(
                f"{axis.upper()}轴误差超过0.005m，继续修正",
                flush=True,
            )

    raise RuntimeError(
        f"{axis.upper()}轴分段运动未收敛到目标 {axis_value:.6f}m"
    )


def main() -> int:
    args = parse_args()
    prepare_name = args.prepare_pose or args.name
    calibration_path = args.calibration.expanduser().resolve()
    vision_config_path = args.vision_config.expanduser().resolve()
    poses_path = args.poses_file.expanduser().resolve()
    final_confidence = (
        args.min_confidence
        if args.min_confidence is not None
        else args.yolo_confidence
    )
    safe_name = "".join(
        character if character.isalnum() else "_" for character in args.name
    ).strip("_") or "target"
    run_dir = (
        args.output_dir.expanduser().resolve()
        / f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{safe_name}_{args.hand}"
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    image_path = (
        args.save_best_image.expanduser().resolve()
        if args.save_best_image is not None
        else run_dir / "detection.jpg"
    )
    result_path = run_dir / "result.json"

    validate_prepare_pose_if_enabled(
        args.skip_prepare, poses_path, prepare_name, args.hand
    )
    vision_config = load_vision_config(vision_config_path)
    aliases = aliases_from_mapping(vision_config)
    product_id = resolve_product_id(aliases.get(args.name, args.name))
    require_yolo_runtime()

    if not args.skip_camera_service_check:
        require_camera_service()

    print(f"hand: {args.hand}")
    print(f"name: {args.name}")
    print(f"visual_product_id: {product_id}")
    print(
        f"prepare_pose: {'SKIPPED' if args.skip_prepare else prepare_name}"
    )
    print(f"forward_offset_m: {args.forward_offset_m:+.3f}")
    print("tcp_physical_forward: local -Z")
    if args.x_offset_m is not None:
        print("[WARN] --x-offset-m已转换为正的--forward-offset-m；请更新调用方")
    mode_label = "EXECUTE" if args.execute else "PLAN ONLY" if args.plan_only else "OBSERVE ONLY"
    print(f"mode: {mode_label}")
    if not args.execute and not args.plan_only:
        print("不会移动机械臂；当前手臂必须已处于适合观察目标的静止位姿。")

    if not args.skip_prepare:
        if args.execute:
            execute_prepare_pose(prepare_name, poses_path, args)
            print(
                f"准备位姿命令成功；安全等待 {args.settle_seconds:g} 秒",
                flush=True,
            )
            time.sleep(args.settle_seconds)
        else:
            print(f"跳过准备位姿执行（预期位姿：{prepare_name}）")

    with RuleBasedStation(
        "all" if args.execute else "pose",
        speed=args.speed,
        acceleration=args.acceleration,
        timeout=args.timeout,
    ) as controller:
        after_prepare = get_moveit_tcp(controller, args.hand)
        print(f"视觉抓取Station启动后的TCP：{after_prepare}", flush=True)

        deprojector = Deprojector(
            controller.station,
            calibration_path,
            args.hand,
        )
        camera_config = camera_config_from_mapping(vision_config, args.hand)
        camera = CalibrationCheckedCamera(
            RosWristCamera(camera_config),
            deprojector.image_size,
        )
        vision = ShopVision(
            camera,
            arm=args.hand,
            aliases=aliases,
            detector=partial(
                detect_products,
                confidence_threshold=args.yolo_confidence,
            ),
            detection_frame_count=args.frames,
        )

        print(f"开始识别：连续采集 {args.frames} 帧", flush=True)
        try:
            observation = vision.detect(
                product_id,
                annotated_output=image_path,
            )
        except ProductNotDetectedError as exc:
            failure = {
                "status": "not_detected",
                "task_name": args.name,
                "product_id": product_id,
                "hand": args.hand,
                "frames": args.frames,
                "yolo_confidence": args.yolo_confidence,
                "image": str(image_path),
                "error": str(exc),
            }
            result_path.write_text(
                json.dumps(failure, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(json.dumps(failure, ensure_ascii=False, indent=2), flush=True)
            print("未识别到目标，已保存最后一帧并安全停止后续动作。")
            return 2
        if observation.confidence < final_confidence:
            raise RuntimeError(
                f"识别置信度 {observation.confidence:.3f} "
                f"低于最终阈值 {final_confidence:.3f}"
            )

        u, v = observation.center_px
        raw_pose = deprojector.deproject(
            [u, v, observation.average_depth_m],
            face_target=False,
        )
        object_xyz = [float(value) for value in raw_pose[:3]]
        current_pose = get_moveit_tcp(controller, args.hand)
        quaternion = [float(value) for value in current_pose[3:]]
        geometry = plan_grasp_geometry(
            current_pose,
            object_xyz,
            args.forward_offset_m,
        )
        forward_distance_m = geometry.forward_distance_m
        lateral_distance_m = float(np.linalg.norm(geometry.lateral_delta))
        if forward_distance_m <= 0.0:
            raise RuntimeError(
                "目标TCP不在夹爪物理正前方："
                f"forward_distance={forward_distance_m:.6f}m"
            )
        if forward_distance_m > args.max_forward_distance_m:
            raise RuntimeError(
                f"沿TCP物理正前方接近{forward_distance_m:.6f}m超过硬上限"
                f"{args.max_forward_distance_m:.6f}m"
            )
        if abs(float(geometry.forward_waist[2])) > args.max_forward_z_component:
            raise RuntimeError(
                "TCP局部-Z映射到腰部系后的Z分量过大："
                f"{geometry.forward_waist[2]:+.6f}，上限="
                f"{args.max_forward_z_component:.6f}"
            )
        target_xyz = [float(value) for value in geometry.desired_tcp_xyz]
        if args.max_axis_step_m is not None:
            validate_axis_steps(current_pose[:3], target_xyz, args.max_axis_step_m)
        approach_waypoints = build_grasp_waypoints(
            current_pose,
            geometry,
            args.tcp_waypoint_step_m,
        )
        if not approach_waypoints:
            raise RuntimeError("视觉目标与当前TCP目标重合，没有可规划路径")

        summary = {
            "task_name": args.name,
            "yolo_confidence": args.yolo_confidence,
            "final_min_confidence": final_confidence,
            "observation": observation.as_dict(),
            "raw_target_waist_xyz": object_xyz,
            "tcp_physical_forward_local": [0.0, 0.0, -1.0],
            "tcp_forward_waist": [
                float(value) for value in geometry.forward_waist
            ],
            "forward_offset_m": args.forward_offset_m,
            "forward_distance_m": forward_distance_m,
            "lateral_alignment_distance_m": lateral_distance_m,
            "lateral_target_waist_xyz": [
                float(value) for value in geometry.lateral_target_xyz
            ],
            "tcp_waypoint_step_m": args.tcp_waypoint_step_m,
            "approach_waypoint_count": len(approach_waypoints),
            "max_cartesian_segment_m": args.max_cartesian_segment_m,
            "target_waist_xyz": target_xyz,
            "current_tcp_pose": [float(value) for value in current_pose],
            "preserved_quaternion_xyzw": quaternion,
            "status": "detected",
            "annotated_image": str(image_path),
            "result_json": str(result_path),
        }
        summary["post_grasp"] = {
            "close_gripper": args.hand,
            "gripper_close_value": args.gripper_close_value,
            "skip_lift": args.skip_lift,
            "lift_z_m": args.lift_z_m,
            "retract_along_tcp_local_minus_z_m": -forward_distance_m,
            "approach_only": args.approach_only,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        result_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        if not args.execute and not args.plan_only:
            print("观察模式完成；确认上述目标后添加 --execute 执行实机运动。")
            return 0

        motion_id = 1
        motion_id, approached_pose = plan_then_execute_waypoints(
            controller,
            args.hand,
            approach_waypoints,
            motion_id=motion_id,
            label="横向对准→TCP局部-Z接近",
            execute=args.execute,
        )
        if args.plan_only:
            summary["status"] = "planned"
            result_path.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print("[OK] 组合Cartesian Path规划成功；没有执行机械臂或夹爪。")
            return 0
        if approached_pose is None:
            raise RuntimeError("执行模式没有返回接近后的真实TCP")
        summary["approach_actual_tcp_pose"] = [
            float(value) for value in approached_pose
        ]
        time.sleep(args.settle_seconds)

        if args.approach_only:
            retract_pose = get_moveit_tcp(controller, args.hand)
            retract_forward = forward_axis_in_waist(retract_pose)
            retract_waypoints = build_linear_waypoints(
                retract_pose,
                -retract_forward * forward_distance_m,
                args.tcp_waypoint_step_m,
            )
            motion_id, final_pose = plan_then_execute_waypoints(
                controller,
                args.hand,
                retract_waypoints,
                motion_id=motion_id,
                label="接近测试：TCP局部-Z反向退回",
                execute=True,
            )
            if final_pose is None:
                raise RuntimeError("接近测试退回后没有读取到真实TCP")
            summary["final_tcp_pose"] = [float(value) for value in final_pose]
            summary["status"] = "approach_test_completed"
            result_path.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print("[OK] 接近测试完成：未闭爪、未抬升，已沿TCP前向反向退回。")
            return 0

        print(
            f"设置{args.hand}夹爪闭合程度：{args.gripper_close_value:.3f}",
            flush=True,
        )
        controller.control_gripper(
            "set", args.hand, args.gripper_close_value
        )
        time.sleep(args.settle_seconds)

        if args.skip_lift:
            print("抓取后跳过Z轴抬升。", flush=True)
        else:
            grasped_pose = get_moveit_tcp(controller, args.hand)
            lifted_z = float(grasped_pose[2]) + args.lift_z_m
            print(
                f"抓取后Z轴上升：{grasped_pose[2]:.6f} → {lifted_z:.6f}",
                flush=True,
            )
            motion_id = move_cartesian_axis_segmented(
                controller,
                args.hand,
                "z",
                lifted_z,
                quaternion,
                motion_id,
                args.max_cartesian_segment_m,
            )
            time.sleep(args.settle_seconds)

        retract_pose = get_moveit_tcp(controller, args.hand)
        retract_forward = forward_axis_in_waist(retract_pose)
        retract_displacement = -retract_forward * forward_distance_m
        retract_waypoints = build_linear_waypoints(
            retract_pose,
            retract_displacement,
            args.tcp_waypoint_step_m,
        )
        print(
            "沿TCP物理正前方反向退回："
            f"distance={forward_distance_m:.6f}m，"
            f"direction={retract_forward.tolist()}",
            flush=True,
        )
        motion_id, final_pose = plan_then_execute_waypoints(
            controller,
            args.hand,
            retract_waypoints,
            motion_id=motion_id,
            label="TCP局部-Z反向退回",
            execute=True,
        )
        time.sleep(args.settle_seconds)

        if final_pose is None:
            raise RuntimeError("退回执行后没有读取到真实TCP")
        summary["final_tcp_pose"] = [float(value) for value in final_pose]
        summary["status"] = "completed"
        result_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"最终TCP：{final_pose.tolist()}")
        lift_status = "已跳过Z轴抬升" if args.skip_lift else "Z轴已抬升"
        print(f"任务完成：夹爪已闭合，{lift_status}，已沿TCP局部-Z反向退回。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
