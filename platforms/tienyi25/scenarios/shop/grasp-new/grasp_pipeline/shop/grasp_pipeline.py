#!/usr/bin/env python3
"""腕部视觉引导的分轴笛卡尔抓取定位流水线。

默认只识别、换算并打印目标；添加 ``--execute`` 后才会移动机械臂。
"""

from __future__ import annotations

import argparse
from datetime import datetime
from functools import partial
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time
from typing import Any


SHOP_PIPELINE_ROOT = Path(__file__).resolve().parent
PIPELINE_ROOT = SHOP_PIPELINE_ROOT.parent
GRASP_ROOT = PIPELINE_ROOT.parent
AGENT_ROOT = GRASP_ROOT.parent
MOVEIT_ROOT = GRASP_ROOT / "controllers" / "moveit_based"
for path in (AGENT_ROOT, MOVEIT_ROOT):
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

from grasp.perception import Deprojector  # noqa: E402
from grasp.grasp_pipeline.common import (  # noqa: E402
    axis_targets,
    move_cartesian_axis_segmented,
    validate_axis_steps,
)
from grasp.vision.common import CalibrationCheckedCamera  # noqa: E402
from rule_based_moveit_station import (  # noqa: E402
    POSES_PATH,
    RuleBasedStation,
    load_pose,
)
from grasp.vision.shop import (  # noqa: E402
    ProductNotDetectedError,
    RosWristCamera,
    ShopVision,
    aliases_from_mapping,
    camera_config_from_mapping,
    load_vision_config,
    detect_products,
    resolve_product_id,
)


DEFAULT_CALIBRATION = GRASP_ROOT / "perception" / "config" / "camera_calibration.json"
DEFAULT_VISION_CONFIG = GRASP_ROOT / "vision" / "shop" / "config.json"
DEFAULT_OUTPUT_ROOT = PIPELINE_ROOT / "runs" / "vision_grasp"
PREPARE_SCRIPT = MOVEIT_ROOT / "rule_based_moveit_station.py"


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
        "--x-offset-m",
        type=float,
        default=-0.19,
        help="腰部坐标系 X 补偿，默认 -0.19 m（原负向8厘米，再减11厘米）",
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
        default=3.0,
        help="每个动作完成后的安全等待时间，默认3秒",
    )
    parser.add_argument(
        "--lift-z-m",
        type=float,
        default=0.02,
        help="闭爪后Z轴抬升距离，默认0.02m",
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
        help="真实执行准备位姿和 Z→Y→X 三段运动",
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
    print(f"x_offset_m: {args.x_offset_m:+.3f}")
    print(f"mode: {'EXECUTE' if args.execute else 'OBSERVE ONLY'}")
    if not args.execute:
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
        after_prepare = controller.get_end_effector_poses()[args.hand]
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
        target_xyz = [float(value) for value in raw_pose[:3]]
        target_xyz[0] += args.x_offset_m

        current_pose = controller.get_end_effector_poses()[args.hand]
        quaternion = [float(value) for value in current_pose[3:]]
        if args.max_axis_step_m is not None:
            validate_axis_steps(current_pose[:3], target_xyz, args.max_axis_step_m)
        targets = axis_targets(current_pose, target_xyz)

        summary = {
            "task_name": args.name,
            "yolo_confidence": args.yolo_confidence,
            "final_min_confidence": final_confidence,
            "observation": observation.as_dict(),
            "raw_target_waist_xyz": [float(value) for value in raw_pose[:3]],
            "x_offset_m": args.x_offset_m,
            "max_cartesian_segment_m": args.max_cartesian_segment_m,
            "target_waist_xyz": target_xyz,
            "current_tcp_pose": current_pose,
            "preserved_quaternion_xyzw": quaternion,
            "axis_targets": {axis: pose for axis, pose in targets},
            "status": "detected",
            "annotated_image": str(image_path),
            "result_json": str(result_path),
        }
        pre_approach_x = float(current_pose[0])
        summary["post_grasp"] = {
            "close_gripper": args.hand,
            "gripper_close_value": args.gripper_close_value,
            "lift_z_m": args.lift_z_m,
            "theoretical_retract_x_to_m": pre_approach_x,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        result_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        if not args.execute:
            print("观察模式完成；确认上述目标后添加 --execute 执行实机运动。")
            return 0

        controller._prepare_arm()
        motion_id = 1
        for axis, value in (("z", target_xyz[2]), ("y", target_xyz[1])):
            current = controller.get_end_effector_poses()[args.hand]
            delta = abs(float(value) - float(current["xyz".index(axis)]))
            if args.max_axis_step_m is not None and delta > args.max_axis_step_m:
                raise RuntimeError(
                    f"{axis.upper()}轴实时位移 {delta:.3f}m 超过安全上限"
                )
            print(
                f"执行{axis.upper()}轴：current={current['xyz'.index(axis)]:.6f}, "
                f"target={value:.6f}, delta={delta:.6f}m",
                flush=True,
            )
            motion_id = move_cartesian_axis_segmented(
                controller,
                args.hand,
                axis,
                value,
                quaternion,
                motion_id,
                args.max_cartesian_segment_m,
            )
            time.sleep(args.settle_seconds)

        before_x = controller.get_end_effector_poses()[args.hand]
        pre_approach_x = float(before_x[0])
        x_delta = abs(target_xyz[0] - pre_approach_x)
        if args.max_axis_step_m is not None and x_delta > args.max_axis_step_m:
            raise RuntimeError(f"X轴实时位移 {x_delta:.3f}m 超过安全上限")
        print(
            f"执行X轴接近：current={pre_approach_x:.6f}, "
            f"target={target_xyz[0]:.6f}, delta={x_delta:.6f}m",
            flush=True,
        )
        motion_id = move_cartesian_axis_segmented(
            controller,
            args.hand,
            "x",
            target_xyz[0],
            quaternion,
            motion_id,
            args.max_cartesian_segment_m,
        )
        time.sleep(args.settle_seconds)

        print(
            f"设置{args.hand}夹爪闭合程度：{args.gripper_close_value:.3f}",
            flush=True,
        )
        controller.control_gripper(
            "set", args.hand, args.gripper_close_value
        )
        time.sleep(args.settle_seconds)

        grasped_pose = controller.get_end_effector_poses()[args.hand]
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

        retract_pose = controller.get_end_effector_poses()[args.hand]
        retract_delta = abs(float(retract_pose[0]) - pre_approach_x)
        if (
            args.max_axis_step_m is not None
            and retract_delta > args.max_axis_step_m
        ):
            raise RuntimeError(
                f"X轴退回距离 {retract_delta:.3f}m 超过安全上限"
            )
        print(
            f"X轴退回到接近前位置：{retract_pose[0]:.6f} → "
            f"{pre_approach_x:.6f}",
            flush=True,
        )
        motion_id = move_cartesian_axis_segmented(
            controller,
            args.hand,
            "x",
            pre_approach_x,
            quaternion,
            motion_id,
            args.max_cartesian_segment_m,
        )
        time.sleep(args.settle_seconds)

        final_pose = controller.get_end_effector_poses()[args.hand]
        print(f"最终TCP：{final_pose}")
        print("任务完成：夹爪已闭合，Z轴已抬升，X轴已退回。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
