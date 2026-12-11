#!/usr/bin/env python3
"""商超V15独立运行支持层：旧OCR位置1/2对角线九点与沿途定时采图。

本文件只提供 OCR、导航、命名位姿、JSON 位姿、夹爪、视觉抓取和等待等
原子动作，不再包含 ``shop_ready``、``shop_grasp`` 之类会暗中展开多个动作的
高层状态。业务顺序全部写在根目录 :mod:`shop_task_13` 的 ``tuple[Step, ...]`` 中。

实机模式下，一个 :class:`ShopRuntime` 生命周期只创建一个
``RuleBasedStation``。正式视觉抓取仍调用未修改的 ``grasp_pipeline.py``，
只是把它临时借用的 Station 指向本次任务的共享实例，从而不再为每个 JSON
位姿和每次抓取重复 ROS 预热。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache, partial
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Iterable, Mapping, MutableMapping, Optional, Sequence

from ocr.ocr_runtime import (
    DEFAULT_API_URL as DEFAULT_REMOTE_OCR_API_URL,
    DEFAULT_CAMERA_TOPIC,
    OcrClient,
    OcrApiError,
    _decode_bgr,
    capture_jpeg,
)


def rotate_bgr_clockwise(frame: Any, degrees: int) -> Any:
    """把BGR画面按顺时针旋转0/90/180/270度。"""

    import cv2

    turned = int(degrees) % 360
    if turned == 0:
        return frame
    mapping = {
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    if turned not in mapping:
        raise ValueError(f"OCR图像旋转只支持0/90/180/270，收到{degrees}")
    return cv2.rotate(frame, mapping[turned])


def capture_rotated_jpeg(
    topic: str,
    destination: Path,
    timeout: float,
    rotate_cw_deg: int = 0,
) -> Path:
    saved = capture_jpeg(topic, destination, timeout)
    turned = int(rotate_cw_deg) % 360
    if turned == 0:
        return saved
    import cv2

    frame = cv2.imread(str(saved))
    if frame is None:
        raise OSError(f"读取OCR图片失败：{saved}")
    if not cv2.imwrite(str(saved), rotate_bgr_clockwise(frame, turned)):
        raise OSError(f"保存旋转OCR图片失败：{saved}")
    return saved


PPOCR_PYTHON = Path("/home/robot/venvs/ppocrv6/bin/python")
PPOCR_SYSTEM_PYTHONPATH = "/usr/lib/python3.12/dist-packages"


class ReceiptOcrError(RuntimeError):
    """Task15 PP-OCR启动、推理或白名单匹配失败。"""


def normalize_receipt_evidence(text: str) -> str:
    """用于最终候选去重；去掉列表序号、连接符和空白。"""

    value = re.sub(r"^\s*\d+\s*[.、:：)]\s*", "", str(text))
    return re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]", "", value).lower()


def capture_jpeg_sequence(
    topic: str,
    destination_dir: Path,
    frame_count: int,
    fps: float,
    timeout: float,
    rotate_cw_deg: int = 0,
) -> list[Path]:
    """用单个ROS订阅按给定帧率采集一组静止画面。"""

    if frame_count < 1 or fps <= 0.0 or timeout <= 0.0:
        raise ValueError("OCR多帧采集要求frame_count>=1、fps>0且timeout>0")
    import cv2
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    destination_dir.mkdir(parents=True, exist_ok=True)
    owns_rclpy = not rclpy.ok()
    if owns_rclpy:
        rclpy.init(args=None)
    node = Node(f"shop_task8_ocr_{os.getpid()}")
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    paths: list[Path] = []
    error: list[BaseException] = []
    next_capture = time.monotonic()
    interval = 1.0 / fps

    def on_image(message: Image) -> None:
        nonlocal next_capture
        if error or len(paths) >= frame_count or time.monotonic() < next_capture:
            return
        try:
            frame = rotate_bgr_clockwise(_decode_bgr(message), rotate_cw_deg)
            path = destination_dir / f"frame_{len(paths) + 1:02d}.jpg"
            if not cv2.imwrite(str(path), frame):
                raise OSError(f"保存OCR图片失败：{path}")
            paths.append(path.resolve())
            next_capture += interval
        except BaseException as exc:
            error.append(exc)

    subscription = node.create_subscription(
        Image, topic, on_image, qos_profile_sensor_data
    )
    deadline = time.monotonic() + max(timeout, frame_count / fps + 2.0)
    try:
        while len(paths) < frame_count and not error:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"OCR相机仅采到{len(paths)}/{frame_count}帧：{topic}"
                )
            executor.spin_once(timeout_sec=min(0.05, remaining))
        if error:
            raise RuntimeError(f"读取OCR相机失败：{error[0]}") from error[0]
        return paths
    finally:
        node.destroy_subscription(subscription)
        executor.remove_node(node)
        node.destroy_node()
        executor.shutdown()
        if owns_rclpy and rclpy.ok():
            rclpy.shutdown()


ROOT = Path(
    os.getenv("AGENT_SHOP_ROOT", Path(__file__).resolve().parent)
).expanduser().resolve()
NAV_ROOT = ROOT / "navigation"
SHOP_SCENE_DIR = NAV_ROOT / "scenes" / "shop"
BASE_USE_ROOT = ROOT / "grasp" / "movit_based" / "base_use"
PIPELINE_ROOT = ROOT / "grasp" / "movit_based" / "vision_grasp_pipeline"
SHOP_POSE_ROOT = ROOT / "grasp" / "rule_based" / "poses" / "shop"
POSES_PATH = ROOT / "grasp" / "rule_based" / "poses" / "poses.yaml"
DEFAULT_SCENE = (
    SHOP_SCENE_DIR / "scene_shop_game_815_centerline_12.json"
)
LAYOUT_METADATA_PATH = (
    SHOP_SCENE_DIR / "scene_shop_training_segmented_12col.metadata.json"
)
RULE_SCRIPT = BASE_USE_ROOT / "rule_based_moveit_station.py"
GRASP_SCRIPT = PIPELINE_ROOT / "grasp_pipeline.py"
PRODUCT_NAME_PATH = PIPELINE_ROOT / "vision" / "商品ID名称表.json"
GRASP_PRODUCT_CONFIG_PATH = ROOT / "shop_grasp_config.json"
YOLO_OUTPUT_ROOT = Path(
    os.getenv("SHOP_YOLO_OUTPUT_ROOT", "/home/robot/yolo_out")
).expanduser().resolve()
OCR_POSE_PATH = SHOP_POSE_ROOT / "商超_OCR18NEW.json"
DEFAULT_SAMPLE_RESPONSE = ROOT / "ocr" / "testdata" / "sample_ocr_two_products.json"
TIENYI2_PRO_MOVE_ROOT = Path(
    os.getenv("TIENYI2_PRO_MOVE_ROOT", "/home/robot/tienyi2_pro_move")
).expanduser().resolve()
TIENYI2_PRO_STATION_PATH = TIENYI2_PRO_MOVE_ROOT / "tienyi2_pro_station.py"

# 普通商品不再通过商品表查找导航点。商品的“层级”和“货架”是两套独立参数：
# 层级只负责选择 shop_task_9.py 中第1～5层的位姿流程；货架只负责生成入口点
# ``fN_prepare``。商品自己的准备点和抓取点仍固定为 ``p_ID``、``g_ID``。
# 三种名称都满足 navigation 的小写点名约束。
#
# 这些层级沿用迁移前 shop_catalog.json 中每个商品的默认（第一）货位，确保原有
# 1～5 层归属没有丢失。旧商品表及查询工具已整体归档到 87-bak/catalog/。
PRODUCT_IDS_BY_LEVEL: dict[int, tuple[str, ...]] = {
    1: (
        "33", "34", "35", "61", "62", "63", "64", "65", "66",
    ),
    2: (
        "28", "29", "30", "31", "32", "55", "56", "57", "58", "59",
        "60", "84", "85", "86", "87", "89", "105", "106", "107",
    ),
    3: (
        "21", "22", "23", "24", "25", "26", "27", "50", "51", "52",
        "53", "54", "78", "79", "80", "81", "82", "83", "88", "99", "100",
        "101", "102", "103", "104",
    ),
    4: (
        "8", "9", "10", "11", "12", "13", "14", "15", "16", "17",
        "18", "19", "20", "43", "44", "45", "46", "47", "48", "49",
        "73", "74", "75", "76", "77", "95", "96", "97", "98",
    ),
    5: (
        "1", "2", "3", "4", "5", "6", "7", "36", "37", "38", "39",
        "40", "41", "42", "67", "68", "69", "70", "71", "72", "90",
        "91", "92", "93", "94",
    ),
}

# 四个实体货架包含的商品 ID。这里与 PRODUCT_IDS_BY_LEVEL 分开维护，不能再用
# 层级号代替货架号。例如商品 68 属于“层级1”的位姿分支，但实际位于货架3，
# 所以导航入口必须是 f3_prepare，而不是 f1_prepare。
#
# 本数组只描述默认货位；带 ``_3``、``_4`` 后缀的少量多位置点仍由下方预留的
# MULTI_LOCATION_PRODUCT_OVERRIDES 处理，不会自动进入 OCR 主流程。
PRODUCT_IDS_BY_SHELF: dict[int, tuple[str, ...]] = {
    1: (
        "1", "2", "3", "4", "5", "6", "7", "8", "9", "10",
        "11", "12", "13", "14", "15", "16", "17", "18", "19", "20",
        "21", "22", "23", "24", "25", "26", "27", "28", "29", "30",
        "31", "32", "33", "34", "35",
    ),
    2: (
        "36", "37", "38", "39", "40", "41", "42", "43", "44", "45",
        "46", "47", "48", "49", "50", "51", "52", "53", "54", "55",
        "56", "57", "58", "59", "60", "61", "62", "63", "64", "65",
        "66",
    ),
    3: (
        "67", "68", "69", "70", "71", "72", "73", "74", "75", "76",
        "77", "78", "79", "80", "81", "82", "83", "84", "85", "86",
        "87", "88", "89",
    ),
    4: (
        "90", "91", "92", "93", "94", "95", "96", "97", "98", "99",
        "100", "101", "102", "103", "104", "105", "106", "107",
    ),
}

# 兼容旧代码的横/竖常量。Task13/14实际配置统一读取
# shop_grasp_config.json，现场不再为每个Task复制配置。
RIGHT_GRASP_HORIZONTAL = 0
RIGHT_GRASP_VERTICAL = 1
RIGHT_GRASP_ORIENTATION_BY_ID: list[int] = [RIGHT_GRASP_HORIZONTAL] * 108

# 左手继续使用已经实测的 0.175m。右手先按横/竖分别维护，二者当前同样
# 从 0.175m 起步；现场标定后可以独立修改。商品 ID 表优先级最高。
LEFT_FORWARD_OFFSET_M = 0.175
RIGHT_FORWARD_OFFSET_M_BY_ORIENTATION: dict[int, float] = {
    RIGHT_GRASP_HORIZONTAL: 0.175,
    RIGHT_GRASP_VERTICAL: 0.175,
}
RIGHT_FORWARD_OFFSET_M_BY_PRODUCT_ID: dict[str, float] = {}


def right_grasp_orientation(
    product_id: str,
    strategies: Sequence[int] = RIGHT_GRASP_ORIENTATION_BY_ID,
) -> int:
    """返回右手商品横/竖码；0=横抓，1=竖抓。"""

    profile = product_grasp_profile(product_id)
    orientation_name = str(profile["orientation"]).strip().lower()
    if orientation_name == "heng":
        return RIGHT_GRASP_HORIZONTAL
    if orientation_name == "shu":
        return RIGHT_GRASP_VERTICAL
    raise ValueError(
        f"商品{product_id} orientation必须是heng（横）或shu（竖），"
        f"当前={orientation_name!r}"
    )


def product_forward_offset_m(product_id: str, hand: str) -> float:
    """按手、右手横竖和商品 ID 选择 TCP 前向保留距离。"""

    if hand not in {"left", "right"}:
        raise ValueError("hand必须是left或right")
    profile = product_grasp_profile(product_id)
    configured_hand = str(profile["hand"])
    if configured_hand != hand:
        raise ValueError(
            f"商品{product_id}抓取手配置不一致：流程={hand}, 配置表={configured_hand}"
        )
    value = profile["forward_offset_m"]
    value = float(value)
    if value < 0.0:
        raise ValueError(f"商品{product_id}前向偏移不能为负数：{value}")
    return value


def validate_right_grasp_strategies(product_ids: Iterable[str]) -> None:
    """启动时验证全部右手商品的横竖码和偏移配置。"""

    normalized_ids = {str(product_id) for product_id in product_ids}
    for product_id in normalized_ids:
        orientation = right_grasp_orientation(product_id)
        if orientation not in RIGHT_FORWARD_OFFSET_M_BY_ORIENTATION:
            raise RuntimeError(f"右手抓取姿态{orientation}没有配置前向偏移")
        product_forward_offset_m(product_id, "right")
    configured_right = configured_right_hand_product_ids()
    if normalized_ids != configured_right:
        raise RuntimeError(
            "Task右手商品集合与shop_grasp_config.json不一致："
            f"Task独有={sorted(normalized_ids - configured_right)}，"
            f"配置表独有={sorted(configured_right - normalized_ids)}"
        )

# 预留的“同一商品 ID 对应多个位置”覆盖接口。目前 OCR 和正式 TASK 不读取它，
# 所以所有商品仍只去 ``fN_prepare`` / ``p_ID`` / ``g_ID`` 默认点。以后确实
# 需要选择多位置时，
# 再填写类似下面的结构，并显式调用 resolve_product_location_override()：
#
# MULTI_LOCATION_PRODUCT_OVERRIDES["80"] = {
#     "default": "level3",
#     "locations": {
#         "level3": {
#             "level": 3,
#             "node": "g_80_level3",
#             "prepare_node": "p_80_level3",
#         },
#         "level5": {
#             "level": 5,
#             "node": "g_80_level5",
#             "prepare_node": "p_80_level5",
#         },
#     },
# }
MULTI_LOCATION_PRODUCT_OVERRIDES: dict[str, dict[str, object]] = {}

# navigation 和 vision_grasp_pipeline 都使用顶层包名 agent。这里先加载导航；
# 真正执行抓取时会把 perception 子包路径追加到同一个 agent.__path__，避免
# 为了解决同名包而修改两个他人维护目录。
if str(NAV_ROOT) not in sys.path:
    sys.path.insert(0, str(NAV_ROOT))

from agent.navigation import NavigationGraph, NavigationGraphError  # noqa: E402
from agent.navigation.data.motion_log import map_pose_from_response  # noqa: E402
from agent.navigation.knewbot_chassis_controller_http import (  # noqa: E402
    KnewbotChassisController,
)
from agent.navigation.scene_adapter import (  # noqa: E402
    convert_scene,
    validate_scene_document as validate_navigation_scene,
)


@dataclass(frozen=True)
class Product:
    """进入任务编排层后的商品信息。

    前六个字段保留旧 ``shop_runtime.Product`` 接口。``node`` 和
    ``prepare_node`` 现在分别固定为 ``g_ID`` 和 ``p_ID``；
    ``level_prepare_node`` 为兼容原上下文字段名而保留，实际保存当前货架入口
    ``f<货架号>_prepare``。``shelf`` 保存货架号，``level`` 仍只用于选择第1～5层
    TASK 位姿分支。
    """

    product_id: str
    node: str
    prepare_node: str
    shelf: str
    gripper_close_value: float
    name: str
    level: int = 1
    location: str = "default"
    level_prepare_node: str = "f1_prepare"


# 该公开名称保留给旧调试代码。字典会在 resolve_product() 定义后由上述层级数组
# 自动生成，内容不再局限于旧版六个商品。
SUPPORTED_PRODUCTS: dict[str, Product]


@dataclass(frozen=True)
class Step:
    """一个不会再展开成其他动作的基础步骤。

    ``value`` 是直接参数；``source`` 是上下文字段名。两者同时填写时，先用
    上下文中的非空值，缺失时回退到 ``value``。商品步骤的 ``source`` 会读取
    根据 ID 自动生成的 ``product_N_node/product_N_prepare_node``，货架入口仍用
    兼容字段 ``product_N_level_prepare_node`` 传递。

    ``when`` 是上下文中的布尔开关，用于同一个 TASK 内选择商品层级或特殊商品
    的原子动作。``number_source`` 和 ``arguments_source`` 与 ``source`` 一样只
    传参数，不会展开额外步骤。
    """

    kind: str
    value: str = ""
    source: str = ""
    hand: str = ""
    seconds: float = 0.0
    number: float | None = None
    arguments: tuple[str, ...] = ()
    when: str = ""
    number_source: str = ""
    arguments_source: str = ""
    # visual_approach 专用：target_source 指向 g_ID；config_source 指向
    # 视觉接近参数字典。其他基础步骤保持默认空字符串。
    target_source: str = ""
    config_source: str = ""
    result_source: str = ""


@dataclass(frozen=True)
class RuntimeArgs:
    scene: Path
    initial_node: str
    linear_speed: float
    angular_speed: float
    nav_timeout: float
    pose_speed: float
    pose_acceleration: float
    pose_timeout: float
    scan_node: str
    scan_wait: float
    ocr_timeout: float
    ocr_api_url: str
    ocr_model: str
    ocr_backend: str
    remote_ocr_api_url: str
    ocr_image: Path | None
    ocr_response: Path | None
    ocr_camera_topic: str
    ocr_capture_timeout: float
    ocr_capture_output: Path | None
    product_ids: tuple[str, ...]
    skip_ocr: bool
    layer: int | None
    check: bool
    execute: bool


@dataclass(frozen=True)
class VisualApproachConfig:
    """前向识别、错ID横移和抓取失败补偿参数。"""

    step_m: float = 0.02
    lateral_speed_mps: float = 0.04
    lateral_settle_seconds: float = 0.08
    linear_speed_mps: float = 0.04
    recovery_speed_mps: float = 0.05
    yolo_confidence: float = 0.25
    frames_per_check: int = 1
    search_rounds: int = 3
    search_round_forward_m: float = 0.10
    lateral_probe_m: float = 0.10
    grasp_retry_count: int = 3
    settle_seconds: float = 0.08
    stop_forward_distance_m: float = 0.18
    grasp_retry_fraction: float = 0.25
    minimum_move_m: float = 0.02
    local_forward_multipliers: tuple[float, ...] = (0.5, 1.0, 1.5)
    local_lateral_offsets_m: tuple[float, ...] = (0.0, 0.05, -0.05, 0.10, -0.10)
    local_grasp_max_attempts: int = 16
    outer_prepare2_margin_m: float = 0.10
    forward_beyond_g_m: float = 0.10

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> "VisualApproachConfig":
        raw = dict(values or {})
        config = cls(
            step_m=float(raw.get("step_m", cls.step_m)),
            lateral_speed_mps=float(
                raw.get("lateral_speed_mps", cls.lateral_speed_mps)
            ),
            lateral_settle_seconds=float(
                raw.get("lateral_settle_seconds", cls.lateral_settle_seconds)
            ),
            linear_speed_mps=float(raw.get("linear_speed_mps", cls.linear_speed_mps)),
            recovery_speed_mps=float(raw.get("recovery_speed_mps", cls.recovery_speed_mps)),
            yolo_confidence=float(raw.get("yolo_confidence", cls.yolo_confidence)),
            frames_per_check=int(raw.get("frames_per_check", cls.frames_per_check)),
            # search_cycles兼容早期Task7/8配置；Task13使用含义更明确的新字段。
            search_rounds=int(
                raw.get("search_rounds", raw.get("search_cycles", cls.search_rounds))
            ),
            search_round_forward_m=float(
                raw.get("search_round_forward_m", cls.search_round_forward_m)
            ),
            lateral_probe_m=float(raw.get("lateral_probe_m", cls.lateral_probe_m)),
            grasp_retry_count=int(
                raw.get("grasp_retry_count", cls.grasp_retry_count)
            ),
            settle_seconds=float(raw.get("settle_seconds", cls.settle_seconds)),
            stop_forward_distance_m=float(
                raw.get("stop_forward_distance_m", cls.stop_forward_distance_m)
            ),
            grasp_retry_fraction=float(
                raw.get("grasp_retry_fraction", cls.grasp_retry_fraction)
            ),
            minimum_move_m=float(raw.get("minimum_move_m", cls.minimum_move_m)),
            local_forward_multipliers=tuple(
                float(value)
                for value in raw.get(
                    "local_forward_multipliers", cls.local_forward_multipliers
                )
            ),
            local_lateral_offsets_m=tuple(
                float(value)
                for value in raw.get(
                    "local_lateral_offsets_m", cls.local_lateral_offsets_m
                )
            ),
            local_grasp_max_attempts=int(
                raw.get("local_grasp_max_attempts", cls.local_grasp_max_attempts)
            ),
            outer_prepare2_margin_m=float(
                raw.get("outer_prepare2_margin_m", cls.outer_prepare2_margin_m)
            ),
            forward_beyond_g_m=float(
                raw.get(
                    "forward_beyond_g_m",
                    raw.get("max_forward_beyond_g_m", cls.forward_beyond_g_m),
                )
            ),
        )
        if config.minimum_move_m < 0.02:
            raise ValueError("minimum_move_m不能小于底盘最小步长0.02m")
        if config.step_m < config.minimum_move_m:
            raise ValueError("step_m不能小于minimum_move_m")
        if not 0.0 < config.lateral_speed_mps <= 1.0:
            raise ValueError("横向搜索速度必须在(0,1]范围内")
        if config.lateral_settle_seconds < 0.0:
            raise ValueError("横向搜索稳定等待不能为负数")
        if not 0.0 < config.linear_speed_mps <= 1.0:
            raise ValueError("视觉接近linear_speed_mps必须在(0,1]范围内")
        if not 0.0 < config.recovery_speed_mps <= 1.0:
            raise ValueError("视觉恢复recovery_speed_mps必须在(0,1]范围内")
        if not 0.0 <= config.yolo_confidence <= 1.0:
            raise ValueError("视觉接近yolo_confidence必须在[0,1]范围内")
        if config.frames_per_check < 1:
            raise ValueError("frames_per_check必须至少为1")
        if config.search_rounds < 1:
            raise ValueError("search_rounds必须至少为1")
        if config.search_round_forward_m < config.minimum_move_m:
            raise ValueError("search_round_forward_m不能小于minimum_move_m")
        if config.lateral_probe_m < config.minimum_move_m:
            raise ValueError("lateral_probe_m不能小于minimum_move_m")
        if config.grasp_retry_count < 0:
            raise ValueError("grasp_retry_count不能为负数")
        if config.settle_seconds < 0.0:
            raise ValueError("视觉接近settle_seconds不能为负数")
        if config.stop_forward_distance_m <= 0.0:
            raise ValueError("视觉停车stop_forward_distance_m必须大于0")
        if not 0.0 < config.grasp_retry_fraction <= 1.0:
            raise ValueError("grasp_retry_fraction必须在(0,1]范围内")
        if not config.local_forward_multipliers or any(
            value <= 0.0 for value in config.local_forward_multipliers
        ):
            raise ValueError("local_forward_multipliers必须全部大于0")
        if not config.local_lateral_offsets_m:
            raise ValueError("local_lateral_offsets_m不能为空")
        if config.local_grasp_max_attempts < 1:
            raise ValueError("local_grasp_max_attempts必须至少为1")
        if config.outer_prepare2_margin_m < 0.0:
            raise ValueError("outer_prepare2_margin_m不能为负数")
        if config.forward_beyond_g_m < 0.10:
            raise ValueError("forward_beyond_g_m不能小于0.10m")
        return config


def cli_option_float(
    arguments: Sequence[str],
    flag: str,
    default: float,
) -> float:
    """读取参数序列中最后一次出现的浮点选项，与argparse行为一致。"""

    values = [str(value) for value in arguments]
    result = float(default)
    for index, value in enumerate(values):
        if value != flag:
            continue
        if index + 1 >= len(values):
            raise ValueError(f"{flag}缺少参数值")
        try:
            result = float(values[index + 1])
        except ValueError as exc:
            raise ValueError(f"{flag}必须是浮点数：{values[index + 1]!r}") from exc
    return result


def local_forward_limit_m(
    pg_distance_m: float,
    *,
    beyond_g_m: float,
) -> float:
    """计算距p最深边界；统一为p→g距离再加可调的g后余量。"""

    distance = float(pg_distance_m)
    margin = float(beyond_g_m)
    if distance <= 0.0:
        raise ValueError("p→g距离必须大于0")
    if margin < 0.10:
        raise ValueError("g后余量不能小于0.10m")
    return distance + margin


def next_body_step_toward_map_target(
    current_map_pose: Mapping[str, float],
    target_map_pose: Mapping[str, float],
    preferred_step_m: float,
    *,
    minimum_step_m: float = 0.02,
) -> tuple[float, float, float]:
    """用实时SLAM位姿计算下一次朝g边界的body-frame微步。"""

    preferred = float(preferred_step_m)
    minimum = float(minimum_step_m)
    if preferred < minimum or minimum <= 0.0:
        raise ValueError("preferred_step_m必须不小于正的minimum_step_m")
    dx = float(target_map_pose["x_m"]) - float(current_map_pose["x_m"])
    dy = float(target_map_pose["y_m"]) - float(current_map_pose["y_m"])
    remaining = math.hypot(dx, dy)
    if remaining < minimum:
        return 0.0, 0.0, remaining
    distance = remaining if remaining <= preferred + minimum else min(preferred, remaining)
    body_direction = math.atan2(dy, dx) - float(current_map_pose["yaw_rad"])
    return (
        distance * math.cos(body_direction),
        distance * math.sin(body_direction),
        remaining,
    )


@lru_cache(maxsize=1)
def load_layout_metadata(path: Path = LAYOUT_METADATA_PATH) -> dict[str, Any]:
    """读取二维商品布局；只用于限定同货架同层的识别候选。"""

    data = read_json(path)
    products = data.get("products")
    if not isinstance(products, list) or not products:
        raise ValueError(f"商品布局元数据缺少products：{path}")
    return data


def _layout_records() -> tuple[dict[str, Any], ...]:
    products = load_layout_metadata().get("products", [])
    return tuple(dict(item) for item in products if isinstance(item, Mapping))


def layout_record_for_product(
    product_id: str,
    *,
    shelf: int | None = None,
    layer: int | None = None,
    grasp_node: str | None = None,
) -> dict[str, Any]:
    """按商品、货架、层级或具体g点选择二维布局记录。"""

    key = str(product_id).strip()
    candidates = [
        item
        for item in _layout_records()
        if str(item.get("product_id", "")) == key
        and (shelf is None or int(item.get("shelf_face", -1)) == int(shelf))
        and (layer is None or int(item.get("layer_from_bottom", -1)) == int(layer))
        and (grasp_node is None or str(item.get("grasp_node", "")) == grasp_node)
    ]
    if not candidates:
        raise KeyError(
            "商品布局元数据中没有对应位置："
            f"ID={key}, shelf={shelf}, layer={layer}, g={grasp_node}"
        )
    exact_default = [
        item for item in candidates if str(item.get("grasp_node", "")) == f"g_{key}"
    ]
    marked_default = [
        item for item in candidates if bool(item.get("is_default_highest_location"))
    ]
    return dict((exact_default or marked_default or candidates)[0])


def layout_peer_product_ids(target_record: Mapping[str, Any]) -> tuple[str, ...]:
    """返回目标所在实体货架、同一层的全部可识别商品ID。"""

    shelf = int(target_record["shelf_face"])
    layer = int(target_record["layer_from_bottom"])
    product_ids = {
        str(item.get("product_id"))
        for item in _layout_records()
        if int(item.get("shelf_face", -1)) == shelf
        and int(item.get("layer_from_bottom", -1)) == layer
        and str(item.get("product_id", "")).isdigit()
    }
    return tuple(sorted(product_ids, key=int))


def _bounded_micro_step(
    remaining_m: float,
    preferred_step_m: float,
    *,
    minimum_step_m: float = 0.02,
) -> float:
    """不越过目标，并避免留下小于底盘最小步长的尾段。"""

    remaining = float(remaining_m)
    preferred = float(preferred_step_m)
    minimum = float(minimum_step_m)
    if remaining < minimum:
        return 0.0
    if remaining <= preferred + minimum:
        return remaining
    return min(preferred, remaining)


def _merge_grasp_arguments(
    defaults: Sequence[str],
    overrides: Sequence[str],
) -> tuple[str, ...]:
    """让后给的商品参数替换同名核心默认参数。"""

    default_values = [str(value) for value in defaults]
    override_values = [str(value) for value in overrides]
    override_flags = {value for value in override_values if value.startswith("--")}
    merged: list[str] = []
    index = 0
    while index < len(default_values):
        value = default_values[index]
        if value in override_flags:
            index += 2 if index + 1 < len(default_values) else 1
            continue
        merged.append(value)
        if value.startswith("--") and index + 1 < len(default_values):
            merged.append(default_values[index + 1])
            index += 2
        else:
            index += 1
    merged.extend(override_values)
    return tuple(merged)


def parse_args(default_scene: Path = DEFAULT_SCENE) -> RuntimeArgs:
    parser = argparse.ArgumentParser(
        description="按 shop_task.py 中的基础 Step 元组顺序执行。默认仅 dry-run。",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--scene",
        type=Path,
        default=default_scene,
        help="地图JSON完整路径；省略时使用Task15固定默认地图",
    )
    parser.add_argument("--initial-node", default="start_point")
    parser.add_argument("--linear-speed", type=float, default=0.2)
    parser.add_argument("--angular-speed", type=float, default=0.0)
    parser.add_argument("--nav-timeout", type=float, default=30.0)
    parser.add_argument("--pose-speed", type=float, default=0.1)
    parser.add_argument("--pose-acceleration", type=float, default=0.1)
    parser.add_argument("--pose-timeout", type=float, default=60.0)
    parser.add_argument(
        "--scan-node",
        default="ocr",
        help="小票拍摄导航点，V15默认使用ocr",
    )
    parser.add_argument("--scan-wait", type=float, default=10.0)
    parser.add_argument(
        "--ocr-timeout",
        type=float,
        default=60.0,
        help="PP-OCR TensorRT Engine首次加载和预热超时，单位秒",
    )
    parser.add_argument(
        "--ocr-api-url",
        default="http://127.0.0.1:8001/v1/chat/completions",
        help="Task15机内Qwen OpenAI兼容接口",
    )
    parser.add_argument(
        "--ocr-model",
        default="Qwen3-VL-4B-Instruct",
        help="Task15用于PP-OCR文字列表匹配的Qwen模型名",
    )
    parser.add_argument(
        "--ocr-backend",
        choices=("local-image", "local-text", "remote-api"),
        default="local-text",
        help=(
            "Task15识别接口：local-image=本地图片给本机Qwen；"
            "local-text=PP-OCR结果给本机Qwen；remote-api=原始远程/infer接口"
        ),
    )
    parser.add_argument(
        "--remote-ocr-api-url",
        default=DEFAULT_REMOTE_OCR_API_URL,
        help="原始远程OCR API根地址，默认http://127.0.0.1:8000",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--ocr-image", type=Path, help="上传已有图片，不从 ROS 相机拍照")
    source.add_argument("--ocr-response", type=Path, help="仅 dry-run：读取 OCR 响应 JSON")
    parser.add_argument(
        "--ocr-camera-topic",
        default=os.getenv("SHOP_OCR_CAMERA_TOPIC", DEFAULT_CAMERA_TOPIC),
        help="V15小票OCR相机topic；默认由Task15继承现场左手腕相机",
    )
    parser.add_argument("--ocr-capture-timeout", type=float, default=10.0)
    parser.add_argument("--ocr-capture-output", type=Path, help="可选：保留拍摄的 JPEG")
    parser.add_argument(
        "--product-id",
        dest="product_ids",
        action="append",
        default=[],
        help="V15手动商品ID，可重复1～2次；填写后跳过PP-OCR小票识别",
    )
    parser.add_argument(
        "--skipOCR",
        "--skip-ocr",
        dest="skip_ocr",
        action="store_true",
        help="跳过PP-OCR小票识别；必须同时使用--product-id指定商品",
    )
    parser.add_argument(
        "--layer",
        type=int,
        help="手动指定商品所在层（1～5）；省略时使用该商品最高层",
    )
    parser.add_argument("--check", action="store_true", help="只检查文件、商品表和全部 Step")
    parser.add_argument("--execute", action="store_true", help="实际控制机器人")
    values = parser.parse_args()

    if values.check and values.execute:
        parser.error("--check不能与--execute同时使用")
    if values.execute and values.ocr_response:
        parser.error("实机模式禁止使用伪造的--ocr-response")
    for label in ("linear_speed", "angular_speed"):
        if getattr(values, label) < 0:
            parser.error(f"--{label.replace('_', '-')}不能为负数")
    for label in (
        "nav_timeout",
        "pose_timeout",
        "ocr_timeout",
        "ocr_capture_timeout",
    ):
        if getattr(values, label) <= 0:
            parser.error(f"--{label.replace('_', '-')}必须大于0")
    for label in ("pose_speed", "pose_acceleration"):
        if not 0.0 < getattr(values, label) <= 1.0:
            parser.error(f"--{label.replace('_', '-')}必须在(0,1]范围内")
    if values.scan_wait < 0:
        parser.error("--scan-wait不能为负数")
    if len(values.product_ids) > 2:
        parser.error("--product-id最多填写两次")
    if values.skip_ocr and not values.product_ids:
        parser.error("--skipOCR必须同时使用--product-id指定至少一个商品")
    if any(not str(value).isdigit() for value in values.product_ids):
        parser.error("--product-id必须是纯数字")
    if len(set(values.product_ids)) != len(values.product_ids):
        parser.error("--product-id不能重复")
    if values.layer is not None:
        if values.layer not in {1, 2, 3, 4, 5}:
            parser.error("--layer必须是1～5")
        if len(values.product_ids) != 1:
            parser.error("--layer必须与且仅与一个--product-id一起使用")
    values.product_ids = tuple(str(value) for value in values.product_ids)
    return RuntimeArgs(**vars(values))


def read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.expanduser().read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"JSON必须是对象：{path}")
    return data


def project_path(value: str | Path) -> Path:
    """把 Step 中便于手写的相对路径解析到项目根目录。"""

    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def load_product_names(path: Path = PRODUCT_NAME_PATH) -> dict[str, str]:
    data = read_json(path)
    return {str(product_id): str(name) for product_id, name in data.items()}


# 每次程序启动只读取一次他人维护的视觉商品名称表。它只用于日志和人工查询，
# 导航与层级选择仍完全由 ID 命名规则和 PRODUCT_IDS_BY_LEVEL 决定。
PRODUCT_NAMES: dict[str, str] = load_product_names()


def load_product_grasp_config(
    path: Path = GRASP_PRODUCT_CONFIG_PATH,
) -> dict[str, dict[str, Any]]:
    """读取Task15集中抓取配置，并检查ID和名称没有与视觉商品表错位。"""

    raw = read_json(path)
    products = raw.get("products")
    if not isinstance(products, dict):
        raise ValueError(f"抓取配置缺少products对象：{path}")
    normalized: dict[str, dict[str, Any]] = {}
    for product_id, expected_name in PRODUCT_NAMES.items():
        profile = products.get(product_id)
        if not isinstance(profile, dict):
            raise ValueError(f"抓取配置缺少商品ID {product_id}={expected_name}")
        configured_name = str(profile.get("name", "")).strip()
        if configured_name != expected_name:
            raise ValueError(
                f"抓取配置商品名错位：{product_id}应为{expected_name}，"
                f"当前={configured_name}"
            )
        hand = str(profile.get("hand", "")).strip().lower()
        orientation = str(profile.get("orientation", "")).strip().lower()
        if hand not in {"left", "right"}:
            raise ValueError(f"商品{product_id} hand必须是left或right")
        if orientation not in {"heng", "shu"}:
            raise ValueError(
                f"商品{product_id} orientation必须是heng（横）或shu（竖）"
            )
        gripper = float(profile.get("gripper_close_value"))
        offset = float(profile.get("forward_offset_m"))
        if not 0.0 <= gripper <= 1.0:
            raise ValueError(f"商品{product_id}夹爪值必须在[0,1]：{gripper}")
        if offset < 0.0:
            raise ValueError(f"商品{product_id}前向偏移不能为负数：{offset}")
        normalized[product_id] = {
            "name": configured_name,
            "hand": hand,
            "orientation": orientation,
            "gripper_close_value": gripper,
            "forward_offset_m": offset,
        }
    extra = sorted(set(map(str, products)) - set(PRODUCT_NAMES))
    if extra:
        raise ValueError("抓取配置存在商品表外ID：" + "、".join(extra))
    return normalized


PRODUCT_GRASP_CONFIG: dict[str, dict[str, Any]] = load_product_grasp_config()


def product_grasp_profile(product_id: str) -> dict[str, Any]:
    try:
        return PRODUCT_GRASP_CONFIG[str(product_id)]
    except KeyError as exc:
        raise ValueError(f"抓取配置没有商品ID：{product_id}") from exc


def configured_right_hand_product_ids() -> frozenset[str]:
    return frozenset(
        product_id
        for product_id, profile in PRODUCT_GRASP_CONFIG.items()
        if profile["hand"] == "right"
    )


def normalize_exclusive_product_groups(
    groups: Iterable[Iterable[str]],
) -> tuple[tuple[str, ...], ...]:
    """规范化同系列口味互斥组，并拒绝表外ID或跨组重复。"""

    normalized: list[tuple[str, ...]] = []
    seen: set[str] = set()
    for index, raw_group in enumerate(groups, 1):
        if isinstance(raw_group, (str, bytes)):
            raise ValueError(f"商品互斥系列第{index}组必须是ID序列")
        group = tuple(dict.fromkeys(str(value) for value in raw_group))
        if len(group) < 2:
            raise ValueError(f"商品互斥系列第{index}组至少需要2个ID")
        unknown = [value for value in group if value not in PRODUCT_NAMES]
        if unknown:
            raise ValueError(f"商品互斥系列第{index}组包含表外ID：{unknown}")
        overlap = [value for value in group if value in seen]
        if overlap:
            raise ValueError(f"商品ID重复出现在多个互斥系列：{overlap}")
        normalized.append(group)
        seen.update(group)
    return tuple(normalized)


def product_family_key(
    product_id: str,
    groups: Sequence[Sequence[str]],
) -> str:
    """互斥组内共享系列键；未分组商品各自构成独立系列。"""

    value = str(product_id)
    for index, group in enumerate(groups):
        if value in group:
            return f"family_{index + 1}"
    return f"product_{value}"


def two_product_ids(
    response: dict[str, Any],
    mutually_exclusive_groups: Sequence[Sequence[str]] = (),
) -> tuple[str, str]:
    """按result[].type去重，并要求两个商品来自不同口味系列。"""

    if response.get("status") != "success" or response.get("error") not in (None, ""):
        raise ValueError(f"OCR响应失败：{response.get('error') or response}")
    result = response.get("result")
    if not isinstance(result, list):
        raise ValueError("OCR响应缺少result数组")

    product_ids: list[str] = []
    seen: set[str] = set()
    for index, item in enumerate(result, 1):
        if not isinstance(item, dict) or "type" not in item:
            raise ValueError(f"OCR result[{index}]缺少type")
        product_id = str(item["type"])
        if product_id not in seen:
            seen.add(product_id)
            product_ids.append(product_id)
    if len(product_ids) != 2:
        raise ValueError(
            f"OCR必须一次识别恰好两个不同商品，当前不同商品数量={len(product_ids)}"
        )
    family_keys = [
        product_family_key(product_id, mutually_exclusive_groups)
        for product_id in product_ids
    ]
    if family_keys[0] == family_keys[1]:
        names = [PRODUCT_NAMES.get(product_id, product_id) for product_id in product_ids]
        raise ValueError(
            f"OCR返回同系列不同口味，不能同时占用两个结果："
            f"{product_ids}={names}"
        )
    return product_ids[0], product_ids[1]


OCR_NOISE_MARKERS = (
    "谢谢惠顾",
    "欢迎下次",
    "谢谢惠",
    "日期：",
    "小票号",
    "欢迎光临",
)


def ocr_line_is_noise(text: str, score: float = 1.0) -> bool:
    value = str(text).strip()
    if len(value) <= 1:
        return True
    if score < 0.35 and len(value) <= 2:
        return True
    if not re.search(r"[\u4e00-\u9fff]", value) and re.fullmatch(
        r"[\d\s.:：/\-A-Za-z]+", value
    ):
        return True
    return any(marker in value for marker in OCR_NOISE_MARKERS)


def ocr_useful_texts(texts: Sequence[str], scores: Sequence[float] | None = None) -> list[str]:
    useful: list[str] = []
    for index, text in enumerate(texts):
        score = 1.0 if scores is None or index >= len(scores) else float(scores[index])
        value = str(text).strip()
        if value and not ocr_line_is_noise(value, score):
            useful.append(value)
    return useful


def ocr_text_product_score(
    texts: Sequence[str],
    product_names: Mapping[str, str] = PRODUCT_NAMES,
) -> float:
    blob = "".join(ocr_useful_texts(texts))
    if not blob:
        return 0.0
    best = 0
    for name in product_names.values():
        hits = 0
        for size in (2, 3):
            for start in range(0, max(0, len(name) - size + 1)):
                piece = name[start : start + size]
                if piece and piece in blob:
                    hits += size
        if hits > best:
            best = hits
    chinese_chunks = re.findall(r"[\u4e00-\u9fff]{2,}", blob)
    return float(best) + 0.25 * sum(len(chunk) for chunk in chinese_chunks)


def ocr_result_ids(
    response: Mapping[str, Any],
    mutually_exclusive_groups: Sequence[Sequence[str]] = (),
) -> list[str]:
    """允许1或2个已去重、且不属于同一口味系列的商品ID。"""

    if response.get("status") != "success" or response.get("error") not in (None, ""):
        raise ValueError(f"OCR响应失败：{response.get('error') or response}")
    result = response.get("result")
    if not isinstance(result, list) or not result:
        raise ValueError("OCR响应缺少result数组")
    product_ids: list[str] = []
    seen: set[str] = set()
    for index, item in enumerate(result, 1):
        if not isinstance(item, dict) or "type" not in item:
            raise ValueError(f"OCR result[{index}]缺少type")
        product_id = str(item["type"])
        if product_id in seen:
            continue
        seen.add(product_id)
        product_ids.append(product_id)
    if not product_ids:
        raise ValueError("OCR没有可用商品ID")
    if len(product_ids) >= 2:
        family_keys = [
            product_family_key(product_id, mutually_exclusive_groups)
            for product_id in product_ids[:2]
        ]
        if family_keys[0] == family_keys[1]:
            names = [PRODUCT_NAMES.get(product_id, product_id) for product_id in product_ids[:2]]
            raise ValueError(
                f"OCR返回同系列不同口味，不能同时占用两个结果："
                f"{product_ids[:2]}={names}"
            )
    return product_ids[:2]


def product_level_index(
    values: Mapping[int, Sequence[str]] = PRODUCT_IDS_BY_LEVEL,
) -> dict[str, int]:
    """把五个层级元组转换为 ``商品ID -> 层级``，并拒绝重复归属。

    多位置商品不能靠在两个层级元组里重复填写来选择位置，否则反向字典会静默
    覆盖。需要该能力时应使用下方独立的多位置覆盖接口。
    """

    result: dict[str, int] = {}
    for raw_level, product_ids in values.items():
        level = int(raw_level)
        if level not in {1, 2, 3, 4, 5}:
            raise ValueError(f"商品层级只允许1～5：{level}")
        for raw_product_id in product_ids:
            product_id = str(raw_product_id).strip()
            if not product_id:
                raise ValueError(f"第{level}层包含空商品ID")
            previous = result.get(product_id)
            if previous is not None:
                raise ValueError(
                    f"商品ID {product_id}重复归属第{previous}层和第{level}层"
                )
            result[product_id] = level
    return result


def product_shelf_index(
    values: Mapping[int, Sequence[str]] = PRODUCT_IDS_BY_SHELF,
) -> dict[str, int]:
    """把四个货架元组转换为 ``商品ID -> 货架``，并拒绝重复归属。"""

    result: dict[str, int] = {}
    for raw_shelf, product_ids in values.items():
        shelf = int(raw_shelf)
        if shelf not in {1, 2, 3, 4}:
            raise ValueError(f"货架只允许1～4：{shelf}")
        for raw_product_id in product_ids:
            product_id = str(raw_product_id).strip()
            if not product_id:
                raise ValueError(f"货架{shelf}包含空商品ID")
            previous = result.get(product_id)
            if previous is not None:
                raise ValueError(
                    f"商品ID {product_id}重复归属货架{previous}和货架{shelf}"
                )
            result[product_id] = shelf
    return result


def default_product_navigation_nodes(product_id: str) -> tuple[str, str]:
    """根据数字商品 ID 生成符合 navigation 正则的默认点名。

    navigation 要求每段名称都以小写字母开头，后面只能使用小写字母、数字和
    下划线，所以
    纯数字 ``80`` 不能直接作为节点名。商品抓取点增加 ``g_`` 前缀，商品准备点
    增加 ``p_`` 前缀，仍然只凭 ID 推导，无需商品表。
    """

    key = str(product_id).strip()
    if not key.isdigit():
        raise ValueError(f"商品ID必须是纯数字，无法生成默认导航点：{product_id}")
    return f"g_{key}", f"p_{key}"


def default_level_prepare_node(level: int) -> str:
    """兼容旧外部调用；新主流程应使用 default_shelf_prepare_node。"""

    value = int(level)
    if value not in {1, 2, 3, 4, 5}:
        raise ValueError(f"商品层级只允许1～5：{value}")
    return f"f{value}_prepare"


def default_shelf_prepare_node(shelf: int) -> str:
    """生成货架入口点，例如货架3为 ``f3_prepare``。"""

    value = int(shelf)
    if value not in {1, 2, 3, 4}:
        raise ValueError(f"货架只允许1～4：{value}")
    return f"f{value}_prepare"


def resolve_product_location_override(
    product_id: str,
    location: str | None = None,
    overrides: Mapping[str, Mapping[str, object]] = MULTI_LOCATION_PRODUCT_OVERRIDES,
) -> tuple[int, str, str, str]:
    """解析一个显式多位置覆盖，但不参与当前 OCR/TASK 主流程。

    返回 ``(level, node, prepare_node, location_key)``。接口提前保留，配置为空时
    不会改变任何正式行为；未来只有调用方显式传入位置才会使用它。
    """

    key = str(product_id).strip()
    config = overrides.get(key)
    if not isinstance(config, Mapping):
        raise KeyError(f"商品{key}没有多位置覆盖配置")
    locations = config.get("locations")
    if not isinstance(locations, Mapping) or not locations:
        raise ValueError(f"商品{key}.locations必须是非空映射")
    selected_key = str(location or config.get("default", "")).strip()
    if not selected_key:
        raise ValueError(f"商品{key}没有指定位置且未配置default")
    selected = locations.get(selected_key)
    if not isinstance(selected, Mapping):
        raise KeyError(f"商品{key}没有位置：{selected_key}")
    level = int(selected.get("level", 0))
    if level not in {1, 2, 3, 4, 5}:
        raise ValueError(f"商品{key}位置{selected_key}的level必须为1～5")
    node = str(selected.get("node", "")).strip()
    prepare_node = str(selected.get("prepare_node", "")).strip()
    if not node or not prepare_node:
        raise ValueError(
            f"商品{key}位置{selected_key}必须填写node和prepare_node"
        )
    return level, node, prepare_node, selected_key


def product_navigation_nodes_for_layer(
    product_id: str,
    layer: int,
    *,
    default_level: int,
) -> tuple[str, str]:
    """Return g/p nodes for an explicitly selected physical shelf layer.

    The highest/default location keeps the stable ``g_ID`` / ``p_ID`` names.
    Other recorded locations use ``g_ID_LAYER`` / ``p_ID_LAYER``.  This only
    selects an existing scene location; it never invents or moves map points.
    """

    selected_level = int(layer)
    if selected_level not in {1, 2, 3, 4, 5}:
        raise ValueError(f"商品层级只允许1～5：{selected_level}")
    node, prepare_node = default_product_navigation_nodes(product_id)
    if selected_level == int(default_level):
        return node, prepare_node
    return f"{node}_{selected_level}", f"{prepare_node}_{selected_level}"


def resolve_product(
    name_or_id: str,
    location: str | None = None,
    *,
    layer: int | None = None,
) -> Product:
    """按商品 ID 生成默认导航点，并根据层级数组选择 TASK 分支。

    当前主流程只传商品 ID 且不传 ``location``，因此根据货架得到
    ``f<货架号>_prepare``，并根据 ID 得到 ``p_ID`` 和 ``g_ID``。保留
    ``location`` 参数是为了旧接口和未来手动调试兼容；只有显式传入时才会读取
    独立覆盖配置，不会被 OCR 自动采用。
    """

    names = PRODUCT_NAMES
    raw_key = str(name_or_id).strip()
    if raw_key in names:
        product_id = raw_key
    else:
        matches = [key for key, name in names.items() if name == raw_key]
        if not matches:
            raise KeyError(f"视觉商品名称表中没有商品：{name_or_id}")
        if len(matches) != 1:
            raise ValueError(f"商品名称对应多个ID：{name_or_id}={matches}")
        product_id = matches[0]

    if location is not None and layer is not None:
        raise ValueError("location和layer不能同时指定")

    if location is None:
        levels = product_level_index()
        shelves = product_shelf_index()
        try:
            default_level = levels[product_id]
        except KeyError as exc:
            raise KeyError(f"商品ID {product_id}没有配置默认层级") from exc
        try:
            shelf = shelves[product_id]
        except KeyError as exc:
            raise KeyError(f"商品ID {product_id}没有配置默认货架") from exc
        level = default_level if layer is None else int(layer)
        node, prepare_node = product_navigation_nodes_for_layer(
            product_id,
            level,
            default_level=default_level,
        )
        selected_key = "default" if level == default_level else f"layer{level}"
    else:
        level, node, prepare_node, selected_key = resolve_product_location_override(
            product_id,
            location,
        )
        # 现有多位置接口还没有独立 shelf 字段，继续使用商品默认货架，避免破坏
        # 原接口。以后启用多位置 OCR 时再显式扩展该配置。
        try:
            shelf = product_shelf_index()[product_id]
        except KeyError as exc:
            raise KeyError(f"商品ID {product_id}没有配置默认货架") from exc

    return Product(
        product_id=product_id,
        node=node,
        prepare_node=prepare_node,
        shelf=str(shelf),
        gripper_close_value=float(
            product_grasp_profile(product_id)["gripper_close_value"]
        ),
        name=names[product_id],
        level=level,
        location=selected_key,
        # 字段名为兼容已有 TASK 不改名，值按货架而不是层级生成。
        level_prepare_node=default_shelf_prepare_node(shelf),
    )


# 保留旧 ``SUPPORTED_PRODUCTS[ID]`` 查询接口，但不再表示“只有这些商品能运行”。
# 它现在覆盖层级数组中的全部商品，节点均由 ID 命名规则自动生成。
SUPPORTED_PRODUCTS: dict[str, Product] = {
    product_id: resolve_product(product_id)
    for product_id in product_level_index()
}


def product_context(product: Product) -> dict[str, Any]:
    """保留旧调用需要的单商品扁平上下文，不隐藏任何动作。"""

    return {
        "product": product,
        "product_id": product.product_id,
        "product_name": product.name,
        "node": product.node,
        "prepare_node": product.prepare_node,
        "gripper_close_value": product.gripper_close_value,
        "level": product.level,
        "location": product.location,
        "level_prepare_node": product.level_prepare_node,
    }


def bind_product_slots(
    context: MutableMapping[str, Any],
    products: Sequence[Product],
) -> None:
    """把最多两个动态商品写入单一 TASK 使用的扁平槽位。

    这里只传递数据和布尔条件，不执行导航、位姿或抓取，也不生成子流程。
    默认商品使用左手；右手商品由本 runtime 的
    ``RIGHT_GRASP_ORIENTATION_BY_ID`` 数组选择横/竖终态。v2 流程已经为
    第四、五层增加右手终态，因此右手允许覆盖全部五层。
    """

    if len(products) > 2:
        raise ValueError(f"单一TASK最多接收两个商品，当前数量={len(products)}")
    overrides = context.get("product_overrides", {})
    if not isinstance(overrides, Mapping):
        raise ValueError("product_overrides必须是映射")
    default_grasp_arguments = context.get("default_grasp_arguments", ())
    if isinstance(default_grasp_arguments, (str, bytes)):
        raise ValueError("default_grasp_arguments必须是参数序列，不能是字符串")
    try:
        base_grasp_arguments = tuple(
            str(value) for value in default_grasp_arguments
        )
    except TypeError as exc:
        raise ValueError("default_grasp_arguments必须是可迭代参数序列") from exc
    default_visual_config = context.get("visual_approach_config", {})
    if not isinstance(default_visual_config, Mapping):
        raise ValueError("visual_approach_config必须是参数映射")
    visual_configs_by_shelf = context.get(
        "visual_approach_config_by_shelf",
        {},
    )
    if not isinstance(visual_configs_by_shelf, Mapping):
        raise ValueError("visual_approach_config_by_shelf必须是货架配置映射")

    def configured_ids(key: str) -> set[str]:
        raw = context.get(key, ())
        if isinstance(raw, (str, bytes)):
            raise ValueError(f"{key}必须是商品ID集合，不能是字符串")
        try:
            return {str(value) for value in raw}
        except TypeError as exc:
            raise ValueError(f"{key}必须是可迭代的商品ID集合") from exc

    right_ids = configured_ids("right_hand_product_ids")
    validate_right_grasp_strategies(right_ids)

    for index, product in enumerate(products, 1):
        prefix = f"product_{index}"
        override = overrides.get(product.product_id, {})
        if not isinstance(override, Mapping):
            raise ValueError(f"商品{product.product_id}覆盖配置必须是映射")
        if str(override.get("flow", "")).strip():
            raise ValueError(
                f"商品{product.product_id}仍配置旧flow；新TASK只允许覆盖抓取参数"
            )

        hand = "right" if product.product_id in right_ids else "left"
        orientation = (
            right_grasp_orientation(product.product_id)
            if hand == "right"
            else None
        )
        if hand == "left":
            variant = "left"
        elif product.level in (1, 4, 5):
            variant = "right"
        elif orientation == RIGHT_GRASP_HORIZONTAL:
            variant = "right_horizontal"
        else:
            variant = "right_vertical"
        shelf_visual_config = visual_configs_by_shelf.get(
            product.shelf,
            visual_configs_by_shelf.get(int(product.shelf), default_visual_config),
        )
        if not isinstance(shelf_visual_config, Mapping):
            raise ValueError(f"货架{product.shelf}视觉接近配置必须是参数映射")

        context.update(
            {
                f"has_{prefix}": True,
                f"{prefix}_id": product.product_id,
                f"{prefix}_name": product.name,
                f"{prefix}_node": product.node,
                f"{prefix}_prepare_node": product.prepare_node,
                f"{prefix}_level": product.level,
                f"{prefix}_location": product.location,
                f"{prefix}_level_prepare_node": product.level_prepare_node,
                f"{prefix}_hand": hand,
                f"{prefix}_pose_variant": variant,
                f"{prefix}_right_grasp_orientation": orientation,
                f"{prefix}_forward_offset_m": product_forward_offset_m(
                    product.product_id,
                    hand,
                ),
                f"{prefix}_visual_approach_config": dict(shelf_visual_config),
                f"{prefix}_gripper_close_value": float(
                    override.get(
                        "gripper_close_value",
                        product.gripper_close_value,
                    )
                ),
                f"{prefix}_grasp_arguments": _merge_grasp_arguments(
                    _merge_grasp_arguments(
                        base_grasp_arguments,
                        (
                            "--forward-offset-m",
                            f"{product_forward_offset_m(product.product_id, hand):g}",
                        ),
                    ),
                    tuple(
                        str(value)
                        for value in override.get("grasp_arguments", ())
                    ),
                ),
                f"{prefix}_id_{product.product_id}": True,
                f"{prefix}_level_{product.level}": True,
                f"{prefix}_level_{product.level}_{variant}": True,
            }
        )


def upper_shelf_pose_path() -> Path:
    """保留旧公开查询接口；新任务本身直接写 JSON 路径。"""

    matches = sorted(SHOP_POSE_ROOT.glob("商超*第四层*左手正身2.json"))
    if len(matches) != 1:
        raise RuntimeError(
            "第四层货架位姿必须唯一匹配 商超*第四层*左手正身2.json；"
            f"当前匹配：{[str(path) for path in matches]}"
        )
    return matches[0]


def third_shelf_pose_paths() -> tuple[Path, Path]:
    """保留旧公开查询接口。"""

    paths = (
        SHOP_POSE_ROOT / "商超_第三层_左手正身1.json",
        SHOP_POSE_ROOT / "商超_第三层_左手正身2.json",
    )
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise RuntimeError("第三层货架位姿不存在：" + "、".join(missing))
    return paths


def command_text(command: Sequence[str]) -> str:
    import shlex

    return " ".join(shlex.quote(str(value)) for value in command)


def pose_command(name: str) -> list[str]:
    """保留旧命令构造接口；新 runtime 不再启动这个子进程。"""

    return [sys.executable, str(RULE_SCRIPT), "pose", name, "--execute"]


def json_pose_command(path: Path) -> list[str]:
    """保留旧命令构造接口；新 runtime 直接复用共享 Station。"""

    return [sys.executable, str(RULE_SCRIPT), "json-pose", str(path), "--execute"]


def open_grippers_command() -> list[str]:
    return [
        sys.executable,
        str(RULE_SCRIPT),
        "gripper",
        "open",
        "--hand",
        "both",
        "--execute",
    ]


def grasp_pipeline_command(
    product_id: str,
    *,
    hand: str = "left",
    gripper_close_value: float = 0.7,
    arguments: Sequence[str] = (),
) -> list[str]:
    """生成正式抓取入口参数，并按商品策略选择前向偏移。"""

    forward_offset_m = product_forward_offset_m(product_id, hand)
    defaults = (
        "--yolo-confidence",
        "0.01",
        "--max-cartesian-segment-m",
        "0.08",
        "--max-forward-distance-m",
        "1",
        "--forward-offset-m",
        f"{forward_offset_m:g}",
    )
    # Task7和商品覆盖是唯一调参入口。同名参数先合并再构造命令，避免
    # argparse因“最后一次出现生效”而静默使用意外值。
    merged_arguments = _merge_grasp_arguments(defaults, arguments)

    return [
        sys.executable,
        str(GRASP_SCRIPT),
        str(product_id),
        "--hand",
        hand,
        "--skip-prepare",
        "--gripper-close-value",
        str(gripper_close_value),
        *merged_arguments,
        "--execute",
    ]


def grasp_command(product: Product) -> list[str]:
    """保留旧 ``grasp_command(Product)`` 接口。"""

    return grasp_pipeline_command(
        product.product_id,
        gripper_close_value=product.gripper_close_value,
    )


def _scene_nodes(scene_path: Path) -> set[str]:
    scene = read_json(scene_path)
    return {
        str(node.get("name"))
        for node in scene.get("robots", [])
        if isinstance(node, dict) and node.get("name")
    }


def runtime_scene_document(
    scene_document: Mapping[str, Any],
    *,
    protected_nodes: Iterable[str] = (),
) -> tuple[dict[str, Any], list[str]]:
    """为本次运行忽略无连边、且不是流程入口的孤立占位点。

    源场景保持不变，已录制但配对点尚未补齐的坐标不会丢失。动态商品绑定仍会
    在动作开始前校验完整的 f/p/g 节点，因此被忽略的商品不能误运行。
    """

    document = json.loads(json.dumps(scene_document, ensure_ascii=False))
    connected_ids = {
        edge[key]
        for edge in document.get("connections", [])
        if isinstance(edge, dict)
        for key in ("fromId", "toId")
        if key in edge
    }
    protected = {str(name) for name in protected_nodes}
    removed = [
        str(node.get("name"))
        for node in document.get("robots", [])
        if isinstance(node, dict)
        and node.get("id") not in connected_ids
        and str(node.get("name")) not in protected
    ]
    removed_set = set(removed)
    if removed_set:
        document["robots"] = [
            node
            for node in document.get("robots", [])
            if not (
                isinstance(node, dict)
                and str(node.get("name")) in removed_set
            )
        ]
    return document, removed


def static_preflight(
    scan_node: str,
    scene_path: Path = DEFAULT_SCENE,
) -> tuple[list[str], list[str]]:
    """只读取依赖，不创建导航、Station、相机或 YOLO。"""

    errors: list[str] = []
    warnings: list[str] = []
    resolved_scene = scene_path.expanduser().resolve()
    for path in (
        resolved_scene,
        RULE_SCRIPT,
        GRASP_SCRIPT,
        PRODUCT_NAME_PATH,
        LAYOUT_METADATA_PATH,
        OCR_POSE_PATH,
        POSES_PATH,
        DEFAULT_SAMPLE_RESPONSE,
    ):
        if not path.is_file():
            errors.append(f"依赖不存在：{path}")

    scene_nodes: set[str] = set()
    scene_edges: set[frozenset[str]] = set()
    if resolved_scene.is_file():
        try:
            scene_document = read_json(resolved_scene)
            id_to_name = {
                node.get("id"): str(node.get("name"))
                for node in scene_document.get("robots", [])
                if isinstance(node, dict) and node.get("name")
            }
            scene_nodes = set(id_to_name.values())
            scene_edges = {
                frozenset(
                    (
                        id_to_name[edge.get("fromId")],
                        id_to_name[edge.get("toId")],
                    )
                )
                for edge in scene_document.get("connections", [])
                if isinstance(edge, dict)
                and edge.get("fromId") in id_to_name
                and edge.get("toId") in id_to_name
            }
            runtime_document, ignored_isolated_nodes = runtime_scene_document(
                scene_document,
                protected_nodes=(
                    "start_point",
                    "prepare_ocr",
                    scan_node,
                ),
            )
            validate_navigation_scene(runtime_document, require_connected=True)
            if ignored_isolated_nodes:
                warnings.append(
                    "运行图已忽略无连边且当前不可用的孤点："
                    + "、".join(sorted(ignored_isolated_nodes))
                    + "；源场景坐标保留，补齐配对点和连边后会自动恢复"
                )
        except (OSError, ValueError, NavigationGraphError) as exc:
            errors.append(f"导航场景结构或连通性无效：{exc}")

        for label, node in (
            ("OCR准备", "prepare_ocr"),
            ("扫描", scan_node),
        ):
            if node not in scene_nodes:
                errors.append(f"{label}节点不存在：{node}")

    latest_names = load_product_names() if PRODUCT_NAME_PATH.is_file() else {}
    try:
        levels = product_level_index()
    except ValueError as exc:
        errors.append(str(exc))
        levels = {}
    try:
        shelves = product_shelf_index()
    except ValueError as exc:
        errors.append(str(exc))
        shelves = {}
    missing_levels = sorted(set(latest_names) - set(levels), key=int)
    missing_shelves = sorted(set(latest_names) - set(shelves), key=int)
    unknown_level_ids = sorted(set(levels) - set(latest_names), key=int)
    unknown_shelf_ids = sorted(set(shelves) - set(latest_names), key=int)
    if missing_levels:
        errors.append("以下视觉商品ID没有配置默认层级：" + "、".join(missing_levels))
    if missing_shelves:
        errors.append("以下视觉商品ID没有配置默认货架：" + "、".join(missing_shelves))
    if unknown_level_ids:
        errors.append(
            "层级数组包含视觉名称表中不存在的ID：" + "、".join(unknown_level_ids)
        )
    if unknown_shelf_ids:
        errors.append(
            "货架数组包含视觉名称表中不存在的ID：" + "、".join(unknown_shelf_ids)
        )
    if set(levels) != set(shelves):
        errors.append("商品层级数组与货架数组的商品ID集合不一致")

    # 新主流程使用货架入口 fN_prepare、商品准备点 p_ID、抓取点 g_ID。全商品目录
    # 尚未录完时只告警；实际 OCR/手动选中的商品仍由动态绑定在动作前硬阻断。
    expected_default_nodes = [
        default_shelf_prepare_node(shelf)
        for shelf in sorted(set(shelves.values()))
    ]
    for product_id in sorted(set(levels) & set(shelves), key=int):
        grasp_node, prepare_node = default_product_navigation_nodes(product_id)
        expected_default_nodes.extend((prepare_node, grasp_node))
    missing_default_nodes = [
        node
        for node in dict.fromkeys(expected_default_nodes)
        if node not in scene_nodes
    ]
    if missing_default_nodes:
        preview = "、".join(missing_default_nodes[:20])
        suffix = "……" if len(missing_default_nodes) > 20 else ""
        warnings.append(
            f"当前导航场景缺少{len(missing_default_nodes)}个默认点："
            f"{preview}{suffix}；仅允许运行已具备完整f/p/g点的商品"
        )

    # 节点齐全但连错同样危险：每个商品必须有货架入口到 p、p 到 g 的直接业务边。
    missing_default_edges: list[str] = []
    for product_id in sorted(set(levels) & set(shelves), key=int):
        grasp_node, prepare_node = default_product_navigation_nodes(product_id)
        shelf_node = default_shelf_prepare_node(shelves[product_id])
        for source, target in (
            (shelf_node, prepare_node),
            (prepare_node, grasp_node),
        ):
            if (
                source in scene_nodes
                and target in scene_nodes
                and frozenset((source, target)) not in scene_edges
            ):
                missing_default_edges.append(f"{source}<->{target}")
    if missing_default_edges:
        preview = "、".join(missing_default_edges[:20])
        suffix = "……" if len(missing_default_edges) > 20 else ""
        errors.append(
            f"当前导航场景缺少{len(missing_default_edges)}条默认业务边："
            f"{preview}{suffix}；必须保持 f→p→g 直接邻接"
        )

    # 多位置覆盖暂不参与 OCR/TASK，但一旦有人填写，也要尽早发现结构错误。
    for product_id in MULTI_LOCATION_PRODUCT_OVERRIDES:
        try:
            resolve_product_location_override(product_id)
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"多位置覆盖无效：{exc}")

    model_dir = PIPELINE_ROOT / "vision" / "models"
    missing_models = [
        model_dir / f"shelf{index}_yolo26l_best.pt"
        for index in (1, 2, 3, 4)
        if not (model_dir / f"shelf{index}_yolo26l_best.pt").is_file()
    ]
    if missing_models:
        warnings.append(
            "上传包未包含全部YOLO权重；实机前请恢复："
            + "、".join(path.name for path in missing_models)
        )
    return errors, warnings


def create_graph(
    args: RuntimeArgs,
    scene_path: Path | None = None,
) -> tuple[NavigationGraph, Optional[Any]]:
    controller: Optional[Any] = None
    current_map_response = None
    initial_map_pose = None
    if args.execute:
        controller = KnewbotChassisController({"nav_timeout": args.nav_timeout})
        if not controller.is_healthy():
            controller.close()
            raise RuntimeError("底盘健康检查失败")
        if not controller.is_localized():
            controller.close()
            raise RuntimeError("底盘尚未完成定位")
        current_map_response = controller.get_current_map()
        initial_map_pose = map_pose_from_response(controller.get_pose())
    try:
        route_path, _ = convert_scene(
            scene_path or args.scene,
            initial_node=args.initial_node,
            current_map_response=current_map_response,
            initial_map_pose=initial_map_pose,
        )
        graph = NavigationGraph(
            route_path,
            controller=controller,
            initial_node=args.initial_node,
            navigation_mode="move_by",
            linear_speed=args.linear_speed,
            angular_speed=args.angular_speed,
            compress_path=False,
        )
        return graph, controller
    except Exception:
        if controller is not None:
            controller.close()
        raise


def _load_named_pose(name: str) -> tuple[str, dict[str, Any]]:
    """只解析 poses.yaml；运动仍交给他人维护的 RuleBasedStation。"""

    import yaml

    data = yaml.safe_load(POSES_PATH.read_text(encoding="utf-8")) or {}
    poses = data.get("poses", {})
    aliases = data.get("aliases", {})
    key = aliases.get(name, name)
    if key not in poses:
        names = sorted(set(poses) | set(aliases))
        raise ValueError(f"未知位姿 {name!r}；可用位姿：{', '.join(names)}")
    return key, dict(poses[key])


VALID_STEP_KINDS = {
    "ocr",
    "navigate",
    "pose",
    "json_pose",
    "gripper",
    "grasp",
    "visual_approach",
    "recover_approach",
    "sleep",
    "wait",
    "ee_pose",
    "height",
}


def validate_steps(
    steps: Sequence[Step],
    *,
    scene_nodes: set[str] | None = None,
) -> None:
    """检查一个扁平 Step 元组，不执行任何动作。"""

    for index, step in enumerate(steps, 1):
        if step.kind not in VALID_STEP_KINDS:
            raise ValueError(f"第{index}步类型未知：{step.kind}")
        if step.kind in {"sleep", "wait"}:
            if step.seconds < 0:
                raise ValueError(f"第{index}步等待时间不能为负数")
            continue
        if step.kind in {"ee_pose", "recover_approach"}:
            continue
        if step.kind == "height":
            if step.number is None:
                raise ValueError(f"第{index}步height必须填写number")
            if not 0.455 <= float(step.number) <= 1.0:
                raise ValueError(
                    f"第{index}步height必须在[0.455,1.0]范围内"
                )
            continue
        if step.kind == "ocr":
            if (
                step.source
                or step.hand
                or step.arguments
                or step.number_source
                or step.arguments_source
            ):
                raise ValueError(f"第{index}步ocr包含不支持的参数")
            continue
        if not step.value and not step.source:
            raise ValueError(f"第{index}步{step.kind}必须填写value或source")
        if step.kind == "navigate" and step.value and scene_nodes is not None:
            if step.value not in scene_nodes:
                raise ValueError(f"第{index}步导航点不存在：{step.value}")
        elif step.kind == "pose" and step.value:
            _load_named_pose(step.value)
        elif step.kind == "json_pose" and step.value:
            pose_path = project_path(step.value)
            if not pose_path.is_file():
                raise FileNotFoundError(f"第{index}步JSON位姿不存在：{pose_path}")
            read_json(pose_path)
        elif step.kind == "gripper":
            if step.value not in {"open", "close", "set"}:
                raise ValueError(f"第{index}步夹爪动作不支持：{step.value}")
            if step.hand not in {"left", "right", "both"}:
                raise ValueError(f"第{index}步夹爪hand不支持：{step.hand}")
            if (
                step.value == "set"
                and step.number is None
                and not step.number_source
            ):
                raise ValueError(
                    f"第{index}步gripper set必须填写number或number_source"
                )
            if step.number is not None and not 0.0 <= step.number <= 1.0:
                raise ValueError(f"第{index}步夹爪number必须在[0,1]范围内")
        elif step.kind == "grasp":
            if step.hand not in {"left", "right"}:
                raise ValueError(f"第{index}步抓取hand必须为left或right")
            if step.number is not None and not 0.0 <= step.number <= 1.0:
                raise ValueError(f"第{index}步抓取number必须在[0,1]范围内")
        elif step.kind == "visual_approach":
            if step.hand not in {"left", "right"}:
                raise ValueError(f"第{index}步视觉接近hand必须为left或right")
            if not step.target_source:
                raise ValueError(f"第{index}步视觉接近必须填写target_source(g_ID)")
            if not step.config_source:
                raise ValueError(f"第{index}步视觉接近必须填写config_source")
            if not step.result_source:
                raise ValueError(f"第{index}步视觉接近必须填写result_source")


def validate_bound_navigation_steps(
    steps: Sequence[Step],
    context: Mapping[str, Any],
    scene_nodes: set[str],
) -> None:
    """校验当前已激活分支中通过 ``source`` 动态绑定的导航点。"""

    for index, step in enumerate(steps, 1):
        if step.when and not bool(context.get(step.when, False)):
            continue
        if step.kind == "navigate" and step.source:
            source_name = step.source
            source_value = context.get(source_name)
            target = str(
                source_value if source_value not in (None, "") else step.value
            )
            if not target:
                raise KeyError(f"第{index}步导航缺少上下文字段：{source_name}")
        elif step.kind == "visual_approach" and step.target_source:
            source_name = step.target_source
            source_value = context.get(source_name)
            target = str(source_value if source_value not in (None, "") else "")
            if not target:
                raise KeyError(
                    f"第{index}步视觉接近缺少边界字段：{source_name}"
                )
        else:
            continue
        if target not in scene_nodes:
            raise ValueError(
                f"第{index}步动态导航点不存在：{source_name}={target}"
            )


def validate_product_branch_bindings(
    steps: Sequence[Step],
    context: Mapping[str, Any],
) -> None:
    """确保每个已绑定商品恰好激活 TASK 中一条完整位姿分支。"""

    conditions = {step.when for step in steps if step.when}
    for slot in (1, 2):
        prefix = f"product_{slot}"
        if not bool(context.get(f"has_{prefix}", False)):
            continue
        level = context.get(f"{prefix}_level")
        variant = context.get(f"{prefix}_pose_variant")
        expected = f"{prefix}_level_{level}_{variant}"
        defined = {
            condition
            for condition in conditions
            if condition.startswith(f"{prefix}_level_")
        }
        active = sorted(
            condition for condition in defined if bool(context.get(condition, False))
        )
        if expected not in defined:
            raise RuntimeError(
                f"{prefix}绑定分支未在TASK中定义：{expected}"
            )
        if active != [expected]:
            raise RuntimeError(
                f"{prefix}必须恰好激活分支{expected}，当前={active}"
            )


class _BorrowedStation:
    """让正式抓取入口借用共享 Station，并禁止其退出时 shutdown。"""

    def __init__(
        self,
        station: Any,
        *,
        speed: float,
        acceleration: float,
        timeout: float,
    ) -> None:
        self.station = station
        self.values = (float(speed), float(acceleration), float(timeout))
        self.previous: tuple[float, float, float] | None = None

    def __enter__(self) -> Any:
        self.previous = (
            self.station.speed,
            self.station.acceleration,
            self.station.timeout,
        )
        (
            self.station.speed,
            self.station.acceleration,
            self.station.timeout,
        ) = self.values
        return self.station

    def __exit__(self, *_: Any) -> None:
        if self.previous is not None:
            (
                self.station.speed,
                self.station.acceleration,
                self.station.timeout,
            ) = self.previous


class ShopRuntime:
    """一次完整流程的资源所有者和基础动作执行器。"""

    ocr_pose = OCR_POSE_PATH

    def __init__(self, args: RuntimeArgs, *, require_ocr: bool = True) -> None:
        self.args = args
        self.require_ocr = require_ocr
        self.graph: NavigationGraph | None = None
        self.controller: Any | None = None
        self.station: Any | None = None
        self._navigation_tempdir: tempfile.TemporaryDirectory[str] | None = None
        self._step_index = 0
        self._visual_approach_recovery_pending = False
        self._visual_approach_origin_node: str | None = None
        self._visual_forward_direction_map: tuple[float, float] | None = None
        self._visual_forward_step_m: float | None = None
        self._visual_config: VisualApproachConfig | None = None
        self._visual_target_record: dict[str, Any] | None = None
        self._visual_detection_anchor_map_pose: dict[str, float] | None = None
        self._ocr_worker: subprocess.Popen[str] | None = None
        self._yolo_output_run_dir: Path | None = None
        self._yolo_detection_attempt = 0

    def __enter__(self) -> "ShopRuntime":
        errors, warnings = static_preflight(
            self.args.scan_node,
            self.args.scene,
        )
        for warning in warnings:
            print(f"[WARN] {warning}")
        if errors:
            raise RuntimeError("静态检查失败：\n- " + "\n- ".join(errors))

        if (
            self.args.execute
            and self.require_ocr
            and self.args.ocr_backend in {"local-image", "local-text"}
        ):
            self._start_ppocr_worker()
        if (
            self.args.execute
            and self.require_ocr
            and self.args.ocr_backend in {"local-image", "local-text"}
        ):
            from qwen_ocr_text_matcher_18 import QwenOcrTextMatcher

            health = QwenOcrTextMatcher(
                PRODUCT_NAMES,
                api_url=self.args.ocr_api_url,
                model=self.args.ocr_model,
                timeout=self.args.ocr_timeout,
            ).health()
            print(
                "机内Qwen OCR文字匹配服务："
                + json.dumps(health, ensure_ascii=False),
                flush=True,
            )
        if (
            self.args.execute
            and self.require_ocr
            and self.args.ocr_backend == "remote-api"
        ):
            health = OcrClient(
                self.args.remote_ocr_api_url,
                self.args.ocr_timeout,
            ).health()
            print(
                "原始远程OCR服务：" + json.dumps(health, ensure_ascii=False),
                flush=True,
            )

        # convert_scene 会在输入场景旁生成 route/graph JSON。为保证
        # navigation/ 受保护目录在 dry-run 和实机调用后都不被重写，先把场景
        # 复制到本次流程专用临时目录；NavigationGraph 的公开接口完全不变。
        self._navigation_tempdir = tempfile.TemporaryDirectory(
            prefix="shop_navigation_"
        )
        temporary_scene = (
            Path(self._navigation_tempdir.name)
            / self.args.scene.expanduser().resolve().name
        )
        source_scene = read_json(self.args.scene.expanduser().resolve())
        runtime_document, _ = runtime_scene_document(
            source_scene,
            protected_nodes=("start_point", "prepare_ocr", self.args.scan_node),
        )
        temporary_scene.write_text(
            json.dumps(runtime_document, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        try:
            self.graph, self.controller = create_graph(
                self.args,
                temporary_scene,
            )
        except BaseException:
            self._navigation_tempdir.cleanup()
            self._navigation_tempdir = None
            raise
        try:
            if self.args.execute:
                self.station = self._create_station()
                print("共享 RuleBasedStation 已初始化；本次流程不会重复创建。")
        except BaseException:
            if self.graph is not None:
                self.graph.close()
                self.graph = None
            if self.controller is not None:
                self.controller.close()
                self.controller = None
            if self._navigation_tempdir is not None:
                self._navigation_tempdir.cleanup()
                self._navigation_tempdir = None
            raise

        print(f"项目根目录：{ROOT}")
        print(f"执行模式：{'实机' if self.args.execute else 'dry-run'}")
        if not self.args.execute:
            print("不会导航、摆位姿、控制夹爪、拍照或调用 OCR/视觉服务。")
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        cleanup_error: BaseException | None = None
        for resource, close_name in (
            (self.station, "close"),
            (self.graph, "close"),
            (self.controller, "close"),
            (self._navigation_tempdir, "cleanup"),
        ):
            if resource is None:
                continue
            try:
                getattr(resource, close_name)()
            except BaseException as close_exc:
                if cleanup_error is None:
                    cleanup_error = close_exc
                if exc is not None:
                    print(f"[WARN] 资源释放失败：{close_exc}", file=sys.stderr)
        self.station = None
        self.graph = None
        self.controller = None
        self._navigation_tempdir = None
        if self._ocr_worker is not None:
            self._ocr_worker.terminate()
            try:
                self._ocr_worker.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._ocr_worker.kill()
                self._ocr_worker.wait(timeout=2.0)
            self._ocr_worker = None
        if exc is None and cleanup_error is not None:
            raise cleanup_error

    def _start_ppocr_worker(self) -> None:
        worker = ROOT / "ocr" / "ppocrv6_trt_10" / "worker.py"
        required = (
            PPOCR_PYTHON,
            worker,
            PRODUCT_NAME_PATH,
            Path("/home/robot/ppocr_trt/det_fp16.engine"),
            Path("/home/robot/ppocr_trt/rec_fp16_dynamic_w.engine"),
        )
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise ReceiptOcrError("PP-OCR部署文件不存在：" + "、".join(missing))
        environment = dict(os.environ)
        package_root = str(ROOT / "ocr" / "ppocrv6_trt_10")
        environment["PYTHONPATH"] = os.pathsep.join(
            (package_root, PPOCR_SYSTEM_PYTHONPATH)
        )
        print("正在加载PP-OCRv6 TensorRT FP16 Engine并预热…", flush=True)
        self._ocr_worker = subprocess.Popen(
            [str(PPOCR_PYTHON), str(worker), str(PRODUCT_NAME_PATH)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=environment,
        )
        deadline = time.monotonic() + self.args.ocr_timeout
        while time.monotonic() < deadline:
            if self._ocr_worker.poll() is not None:
                raise ReceiptOcrError(
                    f"PP-OCR worker启动失败，退出码={self._ocr_worker.returncode}"
                )
            assert self._ocr_worker.stdout is not None
            line = self._ocr_worker.stdout.readline()
            if not line:
                continue
            try:
                response = json.loads(line)
            except json.JSONDecodeError:
                print(f"[PP-OCR] {line.rstrip()}", flush=True)
                continue
            if response.get("status") == "ready":
                print("PP-OCRv6 TensorRT已就绪；本次任务Engine保持常驻。", flush=True)
                return
        raise ReceiptOcrError("等待PP-OCR worker预热超时")

    def _ppocr_recognize(
        self,
        image_paths: Sequence[Path],
        *,
        accumulate: bool = False,
        reset: bool = False,
    ) -> dict[str, Any]:
        worker = self._ocr_worker
        if worker is None or worker.stdin is None or worker.stdout is None:
            raise ReceiptOcrError("PP-OCR worker尚未初始化")
        worker.stdin.write(
            json.dumps(
                {
                    "images": [str(path) for path in image_paths],
                    "accumulate": accumulate,
                    "reset": reset,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        worker.stdin.flush()
        while True:
            line = worker.stdout.readline()
            if not line:
                raise ReceiptOcrError(
                    f"PP-OCR worker意外退出，退出码={worker.poll()}"
                )
            try:
                response = json.loads(line)
            except json.JSONDecodeError:
                print(f"[PP-OCR] {line.rstrip()}", flush=True)
                continue
            if response.get("status") != "success":
                raise ReceiptOcrError(str(response.get("error") or response))
            return response

    def _create_station(self) -> Any:
        if str(BASE_USE_ROOT) not in sys.path:
            sys.path.insert(0, str(BASE_USE_ROOT))
        from rule_based_moveit_station import RuleBasedStation

        return RuleBasedStation(
            "all",
            speed=self.args.pose_speed,
            acceleration=self.args.pose_acceleration,
            timeout=self.args.pose_timeout,
        )

    def _require_graph(self) -> NavigationGraph:
        if self.graph is None:
            raise RuntimeError("导航图尚未创建")
        return self.graph

    def _require_station(self) -> Any:
        if self.station is None:
            raise RuntimeError("实机模式尚未初始化共享 RuleBasedStation")
        return self.station

    def pose(self, name: str) -> None:
        key, pose = _load_named_pose(name)
        print(f"位姿：pose {pose.get('name', key)} ({key})")
        if self.args.execute:
            self._require_station().move_to_pose(pose)
        else:
            print("dry-run：跳过位姿执行")

    def json_pose(self, path: str | Path) -> None:
        resolved = project_path(path)
        pose = read_json(resolved)
        print(f"位姿：JSON pose {resolved}")
        if self.args.execute:
            self._require_station().move_to_json_pose(pose)
            print("位姿执行结束；固定 3 秒等待已暂时关闭", flush=True)
            # time.sleep(3.0)  # 暂时关闭，待连续位姿联调完成后再恢复。
        else:
            print("dry-run：跳过位姿执行")

    def body_height(self, height: float) -> None:
        """Adjust normalized body height while preserving current pitch/yaw."""

        target = float(height)
        if not 0.455 <= target <= 1.0:
            raise ValueError(f"height必须在[0.455,1.0]范围内：{target}")
        print(f"身体高度：height={target:.3f}，pitch/yaw保持当前值", flush=True)
        if not self.args.execute:
            print("dry-run：跳过身体高度执行")
            return

        if not TIENYI2_PRO_STATION_PATH.is_file():
            raise FileNotFoundError(
                f"身体高度接口不存在：{TIENYI2_PRO_STATION_PATH}"
            )
        module_name = "_shop_tienyi2_pro_station"
        body_module = sys.modules.get(module_name)
        if body_module is None:
            import importlib.util

            spec = importlib.util.spec_from_file_location(
                module_name,
                TIENYI2_PRO_STATION_PATH,
            )
            if spec is None or spec.loader is None:
                raise RuntimeError(
                    f"无法加载身体高度接口：{TIENYI2_PRO_STATION_PATH}"
                )
            body_module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = body_module
            spec.loader.exec_module(body_module)

        execute_pose = getattr(body_module, "execute_pose", None)
        if not callable(execute_pose):
            raise RuntimeError("tienyi2_pro_station缺少execute_pose接口")
        station_wrapper = self._require_station()
        raw_station = getattr(station_wrapper, "station", None)
        if raw_station is None:
            raise RuntimeError("共享RuleBasedStation缺少底层station")
        # 官方接口在只给height时读取当前腰部状态，并显式保持pitch和yaw。
        execute_pose(raw_station, {"height": target}, dry_run=False)

    def gripper(
        self,
        command: str,
        hand: str,
        value: float | None = None,
    ) -> None:
        print(f"夹爪：action={command} hand={hand} value={value}")
        if self.args.execute:
            self._require_station().control_gripper(command, hand, value)
        else:
            print("dry-run：跳过夹爪执行")

    def open_grippers(self) -> None:
        """保留旧调用接口。"""

        self.gripper("open", "both")

    def end_effector_pose(self) -> dict[str, list[float]] | None:
        if not self.args.execute:
            print("末端位姿：dry-run 不读取机器人状态")
            return None
        poses = self._require_station().get_end_effector_poses()
        print("末端位姿：" + json.dumps(poses, ensure_ascii=False))
        return poses

    def sleep(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("等待时间不能为负数")
        print(f"等待：{seconds:g} 秒")
        if self.args.execute:
            time.sleep(seconds)
        else:
            print("dry-run：跳过实际等待")

    def navigate(self, target: str) -> None:
        graph = self._require_graph()
        if self.args.execute:
            path = graph.shortestPath(target)
        else:
            dry_current = getattr(graph, "_shop_dry_current", None)
            if dry_current is None:
                _, node = graph.getState()
                if node is None:
                    raise RuntimeError("dry-run当前节点未知")
                dry_current = node.name
            if hasattr(graph, "route_path"):
                with NavigationGraph(
                    graph.route_path,
                    initial_node=dry_current,
                    navigation_mode="move_by",
                    linear_speed=graph.linear_speed,
                    angular_speed=graph.angular_speed,
                    compress_path=False,
                ) as planner:
                    path = planner.shortestPath(target)
            else:
                path = graph.shortestPath(target)
        print(f"导航：{' -> '.join(path)}", flush=True)
        if self.args.execute:
            graph.moveTo(target, rotate=True, correct=False, align=False)
            state, node = graph.getState()
            print(
                f"已到达：state={state.value}, node={node.name if node else None}",
                flush=True,
            )
        else:
            setattr(graph, "_shop_dry_current", target)

    def _visual_current_map_pose(self) -> dict[str, float]:
        graph = self._require_graph()
        diagnostics = graph.getStateError(epi=999.0)
        if diagnostics is None:
            raise RuntimeError("视觉接近要求底盘当前处于一个已知导航节点")
        actual = diagnostics.get("actual_map_pose")
        if not isinstance(actual, Mapping):
            raise RuntimeError("导航图未返回当前SLAM实测位姿")
        return {
            "x_m": float(actual["x_m"]),
            "y_m": float(actual["y_m"]),
            "yaw_rad": float(actual["yaw_rad"]),
        }

    def _recover_visual_approach_after_error(
        self,
        config: VisualApproachConfig,
    ) -> None:
        """视觉搜索失败且已经微步移动时，先恢复到原p点再抛出异常。"""

        if not self._visual_approach_recovery_pending:
            return
        graph = self._require_graph()
        previous_speed = graph.linear_speed
        try:
            graph.linear_speed = config.recovery_speed_mps
            print("视觉接近失败：正在恢复到第一次微步前记录的p点实测位姿…")
            graph.recoverState()
            self._visual_approach_recovery_pending = False
            self._visual_approach_origin_node = None
            self._visual_forward_direction_map = None
            self._visual_forward_step_m = None
            self._visual_config = None
            self._visual_target_record = None
            self._visual_detection_anchor_map_pose = None
            print("视觉接近失败恢复完成：底盘已回到p点。", flush=True)
        except Exception as recovery_exc:
            print(
                f"[WARN] 视觉接近失败后自动恢复p点也失败：{recovery_exc}",
                file=sys.stderr,
                flush=True,
            )
        finally:
            graph.linear_speed = previous_speed

    def _detect_layout_products_once(
        self,
        pipeline: Any,
        camera: Any,
        product_ids: Sequence[str],
        config: VisualApproachConfig,
    ) -> tuple[dict[str, list[dict[str, object]]], int]:
        """采集一组帧并识别目标同货架同层的全部商品。"""

        best_results: dict[str, list[dict[str, object]]] = {
            str(product_id): [] for product_id in product_ids
        }
        image_width = 0
        frames = camera.snapshots(config.frames_per_check)
        self._yolo_detection_attempt += 1
        attempt = self._yolo_detection_attempt
        for frame_index, (rgb_image, depth_image_m, intrinsics) in enumerate(frames, 1):
            image_width = int(intrinsics.width)
            results = pipeline.detect_products(
                rgb_image,
                depth_image_m,
                list(product_ids),
                nearest_only=False,
                confidence_threshold=config.yolo_confidence,
            )
            for detected_id, items in results.items():
                best_results.setdefault(str(detected_id), []).extend(
                    dict(item) for item in items
                )
            self._save_visual_yolo_frame(
                rgb_image,
                results,
                product_ids,
                attempt=attempt,
                frame_index=frame_index,
            )
        return best_results, image_width

    def _save_visual_yolo_frame(
        self,
        rgb_image: Any,
        results: Mapping[str, Sequence[Mapping[str, object]]],
        requested_ids: Sequence[str],
        *,
        attempt: int,
        frame_index: int,
    ) -> None:
        """保存商品搜索阶段每次YOLO输入的画框图和结构化输出。

        诊断落盘失败只打印警告，绝不改变原YOLO判断或阻断抓取流程。
        """

        try:
            import cv2

            if self._yolo_output_run_dir is None:
                self._yolo_output_run_dir = YOLO_OUTPUT_ROOT / (
                    "task13_search_"
                    + time.strftime("%Y%m%d_%H%M%S")
                    + f"_{os.getpid()}"
                )
                self._yolo_output_run_dir.mkdir(parents=True, exist_ok=False)
                print(
                    f"Task15商品搜索YOLO输出目录：{self._yolo_output_run_dir}",
                    flush=True,
                )

            stem = f"attempt_{attempt:04d}_frame_{frame_index:02d}"
            image_path = self._yolo_output_run_dir / f"{stem}.jpg"
            json_path = self._yolo_output_run_dir / f"{stem}.json"
            frame = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
            detection_count = 0
            serializable: dict[str, list[dict[str, object]]] = {}
            for product_id, items in results.items():
                normalized_items = [dict(item) for item in items]
                serializable[str(product_id)] = normalized_items
                for item in normalized_items:
                    bbox = tuple(int(value) for value in item.get("bbox", (0, 0, 0, 0)))
                    if len(bbox) != 4:
                        continue
                    x1, y1, x2, y2 = bbox
                    confidence = float(item.get("confidence", 0.0))
                    depth = item.get("average_depth")
                    label = f"ID {product_id} conf {confidence:.3f}"
                    if depth is not None:
                        label += f" depth {float(depth):.3f}m"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        label,
                        (x1, max(24, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )
                    detection_count += 1
            if detection_count == 0:
                label = "NOT DETECTED; requested=" + ",".join(map(str, requested_ids))
                cv2.rectangle(frame, (0, 0), (frame.shape[1], 52), (0, 0, 0), -1)
                cv2.putText(
                    frame,
                    label,
                    (12, 34),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
            if not cv2.imwrite(str(image_path), frame):
                raise OSError(f"cv2.imwrite返回false：{image_path}")
            json_path.write_text(
                json.dumps(
                    {
                        "attempt": attempt,
                        "frame": frame_index,
                        "requested_ids": [str(value) for value in requested_ids],
                        "detection_count": detection_count,
                        "detections": serializable,
                        "annotated_image": str(image_path),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            print(
                f"YOLO诊断已保存：attempt={attempt}, frame={frame_index}, "
                f"detections={detection_count}, image={image_path}",
                flush=True,
            )
        except Exception as exc:
            print(f"[WARN] YOLO诊断输出失败但不影响抓取：{exc}", flush=True)

    def _record_visual_detection_anchor(self, origin_node: str) -> None:
        """记录第一次确认目标时的实测底盘位置，供局部矩形搜索使用。"""

        self._visual_approach_origin_node = origin_node
        self._visual_detection_anchor_map_pose = self._visual_current_map_pose()
        pose = self._visual_detection_anchor_map_pose
        print(
            "已记录目标局部搜索锚点："
            f"x={pose['x_m']:.3f}, y={pose['y_m']:.3f}, "
            f"yaw={math.degrees(pose['yaw_rad']):.1f}°",
            flush=True,
        )

    def _lateral_probe_direction(
        self,
        target_record: Mapping[str, Any],
        wrong_products: Sequence[tuple[str, Mapping[str, object]]],
    ) -> float:
        """根据错ID的g点位置返回首选货架切向符号；无可靠ID时默认+1。"""

        if not wrong_products:
            return 1.0
        target_node = str(target_record["grasp_node"])
        graph = self._require_graph()
        target_pose = graph.getNodeMapPose(target_node)
        tangent_x = -math.sin(float(target_pose["yaw_rad"]))
        tangent_y = math.cos(float(target_pose["yaw_rad"]))
        shelf = int(target_record["shelf_face"])
        layer = int(target_record["layer_from_bottom"])
        for detected_id, _item in wrong_products:
            try:
                current_record = layout_record_for_product(
                    detected_id, shelf=shelf, layer=layer
                )
                current_pose = graph.getNodeMapPose(str(current_record["grasp_node"]))
            except (KeyError, NavigationGraphError):
                continue
            delta = (
                (float(target_pose["x_m"]) - float(current_pose["x_m"])) * tangent_x
                + (float(target_pose["y_m"]) - float(current_pose["y_m"])) * tangent_y
            )
            if abs(delta) >= 0.01:
                return 1.0 if delta > 0.0 else -1.0
        return 1.0

    def _lateral_limits(
        self,
        target_record: Mapping[str, Any],
        config: VisualApproachConfig,
    ) -> tuple[float, float, float, float]:
        """返回货架切向和横向硬边界。

        同层g点给出商品有效范围；每个货架靠prepare2的一端允许扩展到
        ``fN_prepare2 + outer_prepare2_margin_m``，但绝不越过该硬边界。
        """

        graph = self._require_graph()
        target_pose = graph.getNodeMapPose(str(target_record["grasp_node"]))
        yaw = float(target_pose["yaw_rad"])
        tangent_x, tangent_y = -math.sin(yaw), math.cos(yaw)
        shelf = int(target_record["shelf_face"])
        layer = int(target_record["layer_from_bottom"])
        projections: list[float] = []
        for record in _layout_records():
            if (
                int(record.get("shelf_face", -1)) != shelf
                or int(record.get("layer_from_bottom", -1)) != layer
            ):
                continue
            node = str(record.get("grasp_node", ""))
            if node not in graph.nodes:
                continue
            pose = graph.getNodeMapPose(node)
            projections.append(
                float(pose["x_m"]) * tangent_x + float(pose["y_m"]) * tangent_y
            )
        if not projections:
            center = (
                float(target_pose["x_m"]) * tangent_x
                + float(target_pose["y_m"]) * tangent_y
            )
            projections = [center]
        lower, upper = min(projections), max(projections)
        outer_prepare_node = f"f{shelf}_prepare2"
        if outer_prepare_node in graph.nodes:
            prepare = graph.getNodeMapPose(outer_prepare_node)
            prepare_projection = (
                float(prepare["x_m"]) * tangent_x
                + float(prepare["y_m"]) * tangent_y
            )
            target_projection = (
                float(target_pose["x_m"]) * tangent_x
                + float(target_pose["y_m"]) * tangent_y
            )
            outward_sign = 1.0 if prepare_projection >= target_projection else -1.0
            hard_boundary = (
                prepare_projection
                + outward_sign * config.outer_prepare2_margin_m
            )
            if outward_sign > 0.0:
                upper = max(target_projection, hard_boundary)
            else:
                lower = min(target_projection, hard_boundary)
        return tangent_x, tangent_y, lower, upper

    def _move_lateral_probe(
        self,
        direction_sign: float,
        distance_m: float,
        *,
        target_record: Mapping[str, Any],
        config: VisualApproachConfig,
        label: str,
    ) -> float:
        """沿货架横移并按边缘裁剪，返回有符号实际位移；0表示该方向被阻断。"""

        graph = self._require_graph()
        tangent_x, tangent_y, lower, upper = self._lateral_limits(
            target_record, config
        )
        current = self._visual_current_map_pose()
        current_projection = current["x_m"] * tangent_x + current["y_m"] * tangent_y
        wanted = (1.0 if direction_sign >= 0.0 else -1.0) * float(distance_m)
        destination = max(lower, min(upper, current_projection + wanted))
        signed_distance = destination - current_projection
        if abs(signed_distance) < config.minimum_move_m:
            print(
                f"{label}：该方向已到货架安全边界，跳过横移"
                f"(范围={lower:.3f}..{upper:.3f})",
                flush=True,
            )
            return 0.0
        world_dx = signed_distance * tangent_x
        world_dy = signed_distance * tangent_y
        body_direction = math.atan2(world_dy, world_dx) - current["yaw_rad"]
        step_x = abs(signed_distance) * math.cos(body_direction)
        step_y = abs(signed_distance) * math.sin(body_direction)
        print(
            f"{label}：货架切向={signed_distance:+.3f}m, "
            f"body_x={step_x:+.3f}m, body_y={step_y:+.3f}m",
            flush=True,
        )
        previous_speed = graph.linear_speed
        try:
            graph.linear_speed = config.lateral_speed_mps
            graph.moveBy(step_x, step_y, 0.0)
            self._visual_approach_recovery_pending = True
            if config.lateral_settle_seconds:
                time.sleep(config.lateral_settle_seconds)
        finally:
            graph.linear_speed = previous_speed
        return signed_distance

    def _smart_lateral_probe(
        self,
        target_product_id: str,
        wrong_products: Sequence[tuple[str, Mapping[str, object]]],
        *,
        target_record: Mapping[str, Any],
        pipeline: Any,
        camera: Any,
        config: VisualApproachConfig,
    ) -> bool:
        """先走错ID提示方向；未找到则越过原点试另一侧，最后回到横向原点。"""

        first_sign = self._lateral_probe_direction(target_record, wrong_products)
        first_move = self._move_lateral_probe(
            first_sign,
            config.lateral_probe_m,
            target_record=target_record,
            config=config,
            label="错ID首选方向试探",
        )
        if first_move:
            results, _ = self._detect_layout_products_once(
                pipeline, camera, (target_product_id,), config
            )
            if results.get(target_product_id):
                print("首选方向识别到目标，停止横移。", flush=True)
                return True

        # 从首选侧越过本轮原点到另一侧，因此距离是已走距离+10cm。
        second_move = self._move_lateral_probe(
            -first_sign,
            abs(first_move) + config.lateral_probe_m,
            target_record=target_record,
            config=config,
            label="首选方向无目标，反向越过原点试探",
        )
        if second_move:
            results, _ = self._detect_layout_products_once(
                pipeline, camera, (target_product_id,), config
            )
            if results.get(target_product_id):
                print("反方向识别到目标，停止横移。", flush=True)
                return True

        net_lateral = first_move + second_move
        if abs(net_lateral) >= config.minimum_move_m:
            self._move_lateral_probe(
                -1.0 if net_lateral > 0.0 else 1.0,
                abs(net_lateral),
                target_record=target_record,
                config=config,
                label="两侧均未找到，回到本轮横向原点",
            )
        return False

    @staticmethod
    def _visible_layout_products(
        results: Mapping[str, Sequence[Mapping[str, object]]],
    ) -> list[tuple[str, dict[str, object]]]:
        return [
            (str(product_id), dict(item))
            for product_id, items in results.items()
            for item in items
        ]

    def _lateral_align_from_wrong_product(
        self,
        target_product_id: str,
        wrong_products: Sequence[tuple[str, Mapping[str, object]]],
        *,
        target_record: Mapping[str, Any],
        origin_node: str,
        pipeline: Any,
        camera: Any,
        config: VisualApproachConfig,
        image_width: int,
    ) -> bool:
        """按“当前错ID g → 目标ID g”的货架平行偏差逐步横移。"""

        graph = self._require_graph()
        image_center_x = float(image_width) / 2.0

        def reference_key(
            entry: tuple[str, Mapping[str, object]],
        ) -> tuple[float, float, float]:
            _, item = entry
            center = item.get("center", (0, 0))
            center_x = float(center[0]) if isinstance(center, Sequence) else 0.0
            return (
                abs(center_x - image_center_x),
                -float(item.get("confidence", 0.0)),
                float(item.get("average_depth", 999.0)),
            )

        reference_id, reference_item = min(wrong_products, key=reference_key)
        shelf = int(target_record["shelf_face"])
        layer = int(target_record["layer_from_bottom"])
        reference_record = layout_record_for_product(
            reference_id,
            shelf=shelf,
            layer=layer,
        )
        reference_node = str(reference_record["grasp_node"])
        target_node = str(target_record["grasp_node"])
        if reference_node not in graph.nodes or target_node not in graph.nodes:
            raise NavigationGraphError(
                "错ID横移需要的g点不存在："
                f"current={reference_node}, target={target_node}"
            )
        reference_pose = graph.getNodeMapPose(reference_node)
        target_pose = graph.getNodeMapPose(target_node)
        map_dx = float(target_pose["x_m"]) - float(reference_pose["x_m"])
        map_dy = float(target_pose["y_m"]) - float(reference_pose["y_m"])
        # g点朝向货架，货架切向为其朝向逆时针90度。只取两个g点差在
        # 切向上的投影，排除地图残留的法向小偏差，确保底盘只平行货架横移。
        shelf_yaw = float(target_pose["yaw_rad"])
        tangent_x = -math.sin(shelf_yaw)
        tangent_y = math.cos(shelf_yaw)
        signed_lateral_m = map_dx * tangent_x + map_dy * tangent_y
        lateral_distance_m = abs(signed_lateral_m)
        if lateral_distance_m < config.minimum_move_m:
            raise RuntimeError(
                f"错ID {reference_id} 与目标 {target_product_id} 的g点"
                f"仅差{lateral_distance_m:.3f}m，无法执行2cm横移"
            )
        lateral_sign = 1.0 if signed_lateral_m >= 0.0 else -1.0
        direction_x = lateral_sign * tangent_x
        direction_y = lateral_sign * tangent_y
        print(
            "识别到非目标商品，开始沿货架横移："
            f"current={reference_id}, target={target_product_id}, "
            f"g点平移偏差={lateral_distance_m:.3f}m, "
            f"step={config.step_m:.3f}m, 参考框={reference_item.get('center')}",
            flush=True,
        )

        previous_speed = graph.linear_speed
        traveled = 0.0
        try:
            graph.linear_speed = config.lateral_speed_mps
            while True:
                distance = _bounded_micro_step(
                    lateral_distance_m - traveled,
                    config.step_m,
                    minimum_step_m=config.minimum_move_m,
                )
                if distance < config.minimum_move_m:
                    print(
                        "已走完两个商品g点的货架平行偏差，仍未识别到目标；"
                        "本商品将跳过。",
                        flush=True,
                    )
                    return False
                current_pose = self._visual_current_map_pose()
                world_direction = math.atan2(direction_y, direction_x)
                body_direction = world_direction - current_pose["yaw_rad"]
                step_x = distance * math.cos(body_direction)
                step_y = distance * math.sin(body_direction)
                print(
                    f"错ID横移：body_x={step_x:+.3f}m, "
                    f"body_y={step_y:+.3f}m, "
                    f"累计={traveled + distance:.3f}/{lateral_distance_m:.3f}m",
                    flush=True,
                )
                graph.moveBy(step_x, step_y, 0.0)
                traveled += distance
                self._visual_approach_recovery_pending = True
                self._visual_approach_origin_node = origin_node
                if config.lateral_settle_seconds:
                    time.sleep(config.lateral_settle_seconds)
                results, image_width = self._detect_layout_products_once(
                    pipeline,
                    camera,
                    (target_product_id,),
                    config,
                )
                if results.get(target_product_id):
                    best = max(
                        results[target_product_id],
                        key=lambda item: float(item.get("confidence", 0.0)),
                    )
                    print(
                        "横移识别到正确商品，立即停止并进入正式抓取："
                        f"ID={target_product_id}, "
                        f"conf={float(best.get('confidence', 0.0)):.3f}",
                        flush=True,
                    )
                    return True
        finally:
            graph.linear_speed = previous_speed

    def visual_approach(
        self,
        product_id: str,
        *,
        boundary_node: str,
        hand: str,
        config_values: Mapping[str, Any] | None,
        grasp_arguments: Sequence[str] = (),
    ) -> bool:
        """从p点按D微步靠近；见错ID则按两个g点偏差横移找目标。"""

        config = VisualApproachConfig.from_mapping(config_values)
        self._visual_config = config
        arguments = tuple(str(value) for value in grasp_arguments)
        forward_offset_m = cli_option_float(
            arguments,
            "--forward-offset-m",
            product_forward_offset_m(product_id, hand),
        )
        grasp_max_forward_m = cli_option_float(
            arguments, "--max-forward-distance-m", 1.0
        )
        if forward_offset_m < 0.0:
            raise ValueError("--forward-offset-m不能为负数")
        if grasp_max_forward_m <= 0.0:
            raise ValueError("--max-forward-distance-m必须大于0")
        if config.stop_forward_distance_m > grasp_max_forward_m:
            raise ValueError(
                "视觉停车阈值不能大于正式抓取前向硬上限："
                f"stop={config.stop_forward_distance_m:.3f}m, "
                f"max={grasp_max_forward_m:.3f}m"
            )

        graph = self._require_graph()
        if boundary_node not in graph.nodes:
            raise NavigationGraphError(f"视觉接近边界节点不存在：{boundary_node}")
        if self.args.execute:
            state, current_node = graph.getState()
            if current_node is None:
                raise RuntimeError(
                    f"视觉接近启动时底盘状态不是已知节点：{state.value}"
                )
            origin_node = current_node.name
        else:
            origin_node = str(
                getattr(graph, "_shop_dry_current", self.args.initial_node)
            )
            if origin_node not in graph.nodes:
                raise RuntimeError(f"dry-run视觉接近起点不存在：{origin_node}")
        if origin_node == boundary_node:
            raise RuntimeError("视觉接近起点不能与g点边界相同")
        g_map_pose = graph.getNodeMapPose(boundary_node)

        print(
            "视觉接近："
            f"product={product_id}, hand={hand}, p={origin_node}, "
            f"g_boundary={boundary_node}"
        )
        print(
            "视觉接近参数："
            f"D={config.step_m:.3f}m, "
            f"speed={config.linear_speed_mps:.3f}m/s, "
            f"YOLO>={config.yolo_confidence:.3f}, "
            f"商品搜索={config.search_rounds}轮, "
            f"每轮整体前进={config.search_round_forward_m:.3f}m, "
            f"左右试探={config.lateral_probe_m:.3f}m, "
            f"局部前向层={config.local_forward_multipliers}, "
            f"局部横向={config.local_lateral_offsets_m}, "
            f"局部候选上限={config.local_grasp_max_attempts}, "
            f"抓取硬上限={grasp_max_forward_m:.3f}m"
        )

        if not self.args.execute:
            p_pose = graph.nodes[origin_node].pose
            g_pose = graph.nodes[boundary_node].pose
            distance = math.hypot(
                float(g_pose["x_m"]) - float(p_pose["x_m"]),
                float(g_pose["y_m"]) - float(p_pose["y_m"]),
            )
            print(
                "dry-run：不启动相机或移动底盘；"
                f"p→g距离={distance:.3f}m，商品搜索最深可到g后"
                f"{config.forward_beyond_g_m:.3f}m，按D={config.step_m:.3f}m"
                f"按“当前位置识别→错ID方向/反方向横移→整轮向前"
                f"{config.search_round_forward_m:.3f}m→中心及左右复检”执行"
                f"{config.search_rounds}轮。"
            )
            self._visual_approach_recovery_pending = True
            self._visual_approach_origin_node = origin_node
            if distance > 0.0:
                self._visual_forward_direction_map = (
                    (float(g_pose["x_m"]) - float(p_pose["x_m"])) / distance,
                    (float(g_pose["y_m"]) - float(p_pose["y_m"])) / distance,
                )
            self._visual_forward_step_m = config.step_m
            self._visual_target_record = None
            self._visual_detection_anchor_map_pose = dict(p_pose)
            print("dry-run：假定视觉检测成功，以便校验后续抓取和恢复步骤")
            return True

        if self._visual_approach_recovery_pending:
            raise RuntimeError("上一次视觉接近尚未恢复p点，禁止开始新的视觉接近")

        shared_station = self._require_station()
        pipeline = self._load_grasp_pipeline()
        pipeline.require_yolo_runtime()
        pipeline.require_camera_service()
        vision_config = pipeline.load_vision_config(pipeline.DEFAULT_VISION_CONFIG)
        aliases = pipeline.aliases_from_mapping(vision_config)
        visual_product_id = pipeline.resolve_product_id(product_id)
        deprojector = pipeline.Deprojector(
            shared_station.station,
            pipeline.DEFAULT_CALIBRATION,
            hand,
        )
        camera_config = pipeline.camera_config_from_mapping(vision_config, hand)
        camera = pipeline.CalibrationCheckedCamera(
            pipeline.RosWristCamera(camera_config),
            deprojector.image_size,
        )
        previous_speed = graph.linear_speed
        origin_map_pose = self._visual_current_map_pose()
        total_dx = float(g_map_pose["x_m"]) - origin_map_pose["x_m"]
        total_dy = float(g_map_pose["y_m"]) - origin_map_pose["y_m"]
        base_distance = math.hypot(total_dx, total_dy)
        if base_distance < 0.02:
            raise RuntimeError(f"p→g偏差仅{base_distance:.3f}m，无法执行视觉微步")
        direction_x = total_dx / base_distance
        direction_y = total_dy / base_distance
        # 第一阶段商品搜索可以越过地图g点，但最多只越过配置的安全余量。
        # 后续每轮仍通过next_body_step_toward_map_target裁剪最后一步，绝不越界。
        search_forward_limit_from_p = (
            base_distance + config.forward_beyond_g_m
        )
        self._visual_forward_direction_map = (direction_x, direction_y)
        self._visual_forward_step_m = config.step_m
        target_record = layout_record_for_product(
            visual_product_id,
            grasp_node=boundary_node,
        )
        peer_ids = layout_peer_product_ids(target_record)
        if visual_product_id not in peer_ids:
            peer_ids = (*peer_ids, visual_product_id)
        try:
            graph.linear_speed = config.linear_speed_mps
            self._visual_target_record = dict(target_record)
            for cycle in range(1, config.search_rounds + 1):
                print(
                    f"商品视觉搜索第 {cycle}/{config.search_rounds} 轮；"
                    f"本轮整体前进={config.search_round_forward_m:.3f}m",
                    flush=True,
                )
                results, image_width = self._detect_layout_products_once(
                    pipeline,
                    camera,
                    peer_ids,
                    config,
                )
                target_items = results.get(visual_product_id, [])
                if target_items:
                    best = max(
                        target_items,
                        key=lambda item: float(item.get("confidence", 0.0)),
                    )
                    print(
                        "当前位置识别到正确商品，立即停止并进入正式抓取："
                        f"ID={visual_product_id}, "
                        f"conf={float(best.get('confidence', 0.0)):.3f}",
                        flush=True,
                    )
                    self._record_visual_detection_anchor(origin_node)
                    return True

                wrong_products = [
                    (detected_id, item)
                    for detected_id, items in results.items()
                    if detected_id != visual_product_id
                    for item in items
                ]
                if wrong_products:
                    print(
                        "当前位置识别到非目标ID："
                        + "、".join(sorted({item[0] for item in wrong_products}, key=int)),
                        flush=True,
                    )
                    if self._smart_lateral_probe(
                        visual_product_id,
                        wrong_products,
                        target_record=target_record,
                        pipeline=pipeline,
                        camera=camera,
                        config=config,
                    ):
                        self._record_visual_detection_anchor(origin_node)
                        return True

                # 本轮横向策略未找到目标后，整体向货架前进可调距离；
                # 到达新前向层后再检查中心和左右两侧。
                current_map_pose = self._visual_current_map_pose()
                current_forward_from_p = (
                    (current_map_pose["x_m"] - origin_map_pose["x_m"])
                    * direction_x
                    + (current_map_pose["y_m"] - origin_map_pose["y_m"])
                    * direction_y
                )
                remaining = max(
                    0.0,
                    search_forward_limit_from_p - current_forward_from_p,
                )
                if remaining < config.minimum_move_m:
                    print(
                        "已到商品搜索前向硬边界（g点后"
                        f"{config.forward_beyond_g_m:.3f}m），仍未找到目标。",
                        flush=True,
                    )
                    break
                forward_distance = min(config.search_round_forward_m, remaining)
                body_direction = (
                    math.atan2(direction_y, direction_x)
                    - float(current_map_pose["yaw_rad"])
                )
                step_x = forward_distance * math.cos(body_direction)
                step_y = forward_distance * math.sin(body_direction)
                print(
                    f"本轮横向搜索未找到目标，整体向前：body_x={step_x:+.3f}m, "
                    f"body_y={step_y:+.3f}m, 实际前进={forward_distance:.3f}m, "
                    f"移动前距搜索边界={remaining:.3f}m",
                    flush=True,
                )
                graph.moveBy(step_x, step_y, 0.0)
                self._visual_approach_recovery_pending = True
                self._visual_approach_origin_node = origin_node
                if config.settle_seconds:
                    time.sleep(config.settle_seconds)

                # 整轮前进后先检查中心；仍无ID才左右各试探一次。
                forward_results, _ = self._detect_layout_products_once(
                    pipeline, camera, peer_ids, config
                )
                if forward_results.get(visual_product_id):
                    print("本轮整体前进后识别到正确商品。", flush=True)
                    self._record_visual_detection_anchor(origin_node)
                    return True
                forward_wrong_products = [
                    (detected_id, item)
                    for detected_id, items in forward_results.items()
                    if detected_id != visual_product_id
                    for item in items
                ]
                if forward_wrong_products:
                    print(
                        "本轮整体前进后识别到非目标ID，按ID方向左右搜索。",
                        flush=True,
                    )
                else:
                    print("本轮整体前进后仍无任何ID，开始左右搜索。", flush=True)
                if self._smart_lateral_probe(
                    visual_product_id,
                    forward_wrong_products,
                    target_record=target_record,
                    pipeline=pipeline,
                    camera=camera,
                    config=config,
                ):
                    self._record_visual_detection_anchor(origin_node)
                    return True

            print(
                f"商品视觉搜索{config.search_rounds}轮仍未找到目标；"
                "恢复p点后跳过该商品。",
                flush=True,
            )
            self.recover_visual_approach(config_values)
            return False
        except BaseException:
            self._recover_visual_approach_after_error(config)
            raise
        finally:
            graph.linear_speed = previous_speed

    def recover_visual_approach(
        self,
        config_values: Mapping[str, Any] | None,
    ) -> None:
        """抓取成功后恢复到视觉搜索第一次微步前记录的p点。"""

        config = VisualApproachConfig.from_mapping(config_values)
        if not self._visual_approach_recovery_pending:
            print("视觉恢复：本次没有执行底盘微步，无需恢复p点")
            return
        if not self.args.execute:
            print("dry-run：将恢复到视觉接近前的p点；不发送实际底盘指令")
            self._visual_approach_recovery_pending = False
            self._visual_approach_origin_node = None
            self._visual_forward_direction_map = None
            self._visual_forward_step_m = None
            self._visual_config = None
            self._visual_target_record = None
            self._visual_detection_anchor_map_pose = None
            return

        graph = self._require_graph()
        previous_speed = graph.linear_speed
        origin_node = self._visual_approach_origin_node
        try:
            graph.linear_speed = config.recovery_speed_mps
            print(
                "抓取完成：底盘低速恢复到p点实测位姿"
                f"({origin_node or 'unknown'})…",
                flush=True,
            )
            graph.recoverState()
            state, node = graph.getState()
            if node is None or (origin_node is not None and node.name != origin_node):
                raise RuntimeError(
                    "底盘recoverState完成后未回到期望p点："
                    f"state={state.value}, node={node.name if node else None}, "
                    f"expected={origin_node}"
                )
            self._visual_approach_recovery_pending = False
            self._visual_approach_origin_node = None
            self._visual_forward_direction_map = None
            self._visual_forward_step_m = None
            self._visual_config = None
            self._visual_target_record = None
            self._visual_detection_anchor_map_pose = None
            print(f"底盘已恢复到{node.name}。", flush=True)
        finally:
            graph.linear_speed = previous_speed

    def _ocr_capture_path(self, attempt_dir: Path, attempt: int) -> Path:
        """取得本轮输入图片；实机拍新图，--ocr-image则复制留档。"""

        destination = attempt_dir / f"attempt_{attempt:02d}.jpg"
        if self.args.ocr_image:
            source = self.args.ocr_image.expanduser().resolve()
            if not source.is_file():
                raise OSError(f"OCR图片不存在：{source}")
            shutil.copy2(source, destination)
            return destination
        return capture_jpeg(
            self.args.ocr_camera_topic,
            destination,
            self.args.ocr_capture_timeout,
        )

    def _move_ocr_to_map_target(
        self,
        target_pose: Mapping[str, float],
        step_m: float,
        speed_mps: float,
        settle_seconds: float,
        label: str,
    ) -> bool:
        """按实时SLAM位姿分段走到一个绝对地图目标，返回是否实际移动。"""

        graph = self._require_graph()
        previous_speed = graph.linear_speed
        moved = False
        try:
            graph.linear_speed = speed_mps
            while True:
                current = self._visual_current_map_pose()
                step_x, step_y, remaining = next_body_step_toward_map_target(
                    current,
                    target_pose,
                    step_m,
                    minimum_step_m=0.02,
                )
                if math.hypot(step_x, step_y) < 0.02:
                    break
                print(
                    f"OCR矩形移动→{label}：body_x={step_x:+.3f}m, "
                    f"body_y={step_y:+.3f}m, 移动前剩余={remaining:.3f}m",
                    flush=True,
                )
                graph.moveBy(step_x, step_y, 0.0)
                moved = True
            if settle_seconds:
                time.sleep(settle_seconds)
        finally:
            graph.linear_speed = previous_speed
        return moved

    def _ocr_moving_frame_stream(
        self,
        target_pose: Mapping[str, float],
        step_m: float,
        speed_mps: float,
        settle_seconds: float,
        label: str,
        destination_dir: Path,
    ) -> Iterable[Path]:
        """向网格目标微步移动；每步结束立即产出一帧，供调用方识别后再继续。

        ``moveBy`` 本身是阻塞调用，所以这里不是在底盘振动中的曝光，而是“走一
        微步→立即拍一帧→识别→再走下一微步”。这样既不会错过沿途位置，也比
        真正运动曝光更清晰。即使本轮起终点重合，也保证至少产出一张图片。
        """

        if step_m < 0.02:
            raise ValueError("OCR移动识别微步不能小于底盘最小步长0.02m")
        graph = self._require_graph()
        previous_speed = graph.linear_speed
        frame_index = 0
        try:
            graph.linear_speed = speed_mps
            while True:
                current = self._visual_current_map_pose()
                step_x, step_y, remaining = next_body_step_toward_map_target(
                    current,
                    target_pose,
                    step_m,
                    minimum_step_m=0.02,
                )
                if math.hypot(step_x, step_y) < 0.02:
                    break
                print(
                    f"OCR边走边识别→{label}：body_x={step_x:+.3f}m, "
                    f"body_y={step_y:+.3f}m, 移动前剩余={remaining:.3f}m",
                    flush=True,
                )
                graph.moveBy(step_x, step_y, 0.0)
                frame_index += 1
                yield capture_jpeg(
                    self.args.ocr_camera_topic,
                    destination_dir / f"moving_{frame_index:03d}.jpg",
                    self.args.ocr_capture_timeout,
                )
            if settle_seconds:
                time.sleep(settle_seconds)
            frame_index += 1
            yield capture_jpeg(
                self.args.ocr_camera_topic,
                destination_dir / f"settled_{frame_index:03d}.jpg",
                self.args.ocr_capture_timeout,
            )
        finally:
            graph.linear_speed = previous_speed

    def _move_ocr_with_interval_capture(
        self,
        delta_forward: float,
        delta_lateral: float,
        *,
        speed_mps: float,
        interval_seconds: float,
        destination_dir: Path,
        label: str,
        rotate_cw_deg: int = 90,
    ) -> list[Path]:
        """单段移动期间由后台线程每隔固定时间保存一张相机图片。"""

        distance = math.hypot(delta_forward, delta_lateral)
        if distance < 0.005:
            return []
        if interval_seconds <= 0.0:
            raise ValueError("OCR移动采集间隔必须大于0秒")

        destination_dir.mkdir(parents=True, exist_ok=True)
        stop_event = threading.Event()
        paths: list[Path] = []
        errors: list[BaseException] = []

        def capture_worker() -> None:
            frame_index = 0
            next_capture = time.monotonic() + interval_seconds
            while True:
                if stop_event.wait(max(0.0, next_capture - time.monotonic())):
                    return
                frame_index += 1
                try:
                    paths.append(
                        capture_rotated_jpeg(
                            self.args.ocr_camera_topic,
                            destination_dir / f"moving_{frame_index:03d}.jpg",
                            self.args.ocr_capture_timeout,
                            rotate_cw_deg=rotate_cw_deg,
                        )
                    )
                except BaseException as exc:
                    errors.append(exc)
                    stop_event.set()
                    return
                next_capture += interval_seconds

        worker = threading.Thread(
            target=capture_worker,
            name=f"task15-ocr-moving-{len(paths) + 1}",
            daemon=True,
        )
        graph = self._require_graph()
        previous_speed = graph.linear_speed
        worker.start()
        try:
            graph.linear_speed = speed_mps
            print(
                f"Task18 OCR移动→{label}：body_x={delta_forward:+.3f}m, "
                f"body_y={delta_lateral:+.3f}m, distance={distance:.3f}m；"
                f"沿途每{interval_seconds:.2f}s采1张",
                flush=True,
            )
            graph.moveBy(delta_forward, delta_lateral, 0.0)
        finally:
            graph.linear_speed = previous_speed
            stop_event.set()
            worker.join(timeout=self.args.ocr_capture_timeout + interval_seconds + 1.0)

        if worker.is_alive():
            raise TimeoutError(f"OCR移动采集线程未能结束：{label}")
        if errors:
            raise RuntimeError(f"OCR移动过程中拍照失败：{errors[0]}") from errors[0]
        print(f"Task18 OCR沿途采集完成：{len(paths)}张", flush=True)
        return list(paths)

    def _ocr_grid_targets(
        self,
        rows: int,
        columns: int,
    ) -> list[tuple[str, dict[str, float]]]:
        """由prepare_ocr与ocr对角线生成与OCR朝向一致的3×3九点网格。"""

        graph = self._require_graph()
        if "prepare_ocr" not in graph.nodes or self.args.scan_node not in graph.nodes:
            raise NavigationGraphError("OCR矩形搜索要求prepare_ocr和ocr节点同时存在")
        origin = graph.getNodeMapPose("prepare_ocr")
        diagonal = graph.getNodeMapPose(self.args.scan_node)
        yaw = float(origin["yaw_rad"])
        dx = float(diagonal["x_m"]) - float(origin["x_m"])
        dy = float(diagonal["y_m"]) - float(origin["y_m"])
        # Map displacement -> body coordinates at prepare_ocr orientation.
        body_forward = dx * math.cos(yaw) + dy * math.sin(yaw)
        body_lateral = -dx * math.sin(yaw) + dy * math.cos(yaw)
        if abs(body_forward) < 0.02 or abs(body_lateral) < 0.02:
            raise NavigationGraphError(
                "prepare_ocr→ocr无法构成矩形对角线："
                f"body_forward={body_forward:+.3f}m, "
                f"body_lateral={body_lateral:+.3f}m"
            )

        def map_target(forward: float, lateral: float) -> dict[str, float]:
            return {
                "x_m": float(origin["x_m"])
                + forward * math.cos(yaw)
                - lateral * math.sin(yaw),
                "y_m": float(origin["y_m"])
                + forward * math.sin(yaw)
                + lateral * math.cos(yaw),
                "yaw_rad": yaw,
            }

        if rows < 2 or columns < 2:
            raise ValueError("OCR网格行列数必须至少为2")
        targets: list[tuple[str, dict[str, float]]] = []
        # Serpentine order shortens travel while visiting every grid point once.
        for row in range(rows):
            forward = body_forward * row / (rows - 1)
            column_indexes = range(columns) if row % 2 == 0 else range(columns - 1, -1, -1)
            for column in column_indexes:
                lateral = body_lateral * column / (columns - 1)
                targets.append(
                    (
                        f"网格({row + 1},{column + 1})",
                        map_target(forward, lateral),
                    )
                )
        print(
            "OCR九点网格几何："
            f"纵向={body_forward:+.3f}m, 横向={body_lateral:+.3f}m, "
            f"网格={rows}×{columns}, 点数={len(targets)}",
            flush=True,
        )
        return targets

    def _ocr_prepare_extended_relative_targets(
        self,
        rows: int,
        columns: int,
        behind_prepare_scale: float,
    ) -> list[tuple[str, float, float]]:
        """生成ocr、prepare及prepare后方均在范围内的Task13相对九点。"""

        if rows != 3 or columns != 3:
            raise ValueError("Task13当前固定使用3×3扩展九点")
        if not 0.0 < behind_prepare_scale <= 1.0:
            raise ValueError("prepare后方延伸比例必须在(0,1]范围内")
        graph = self._require_graph()
        if "prepare_ocr" not in graph.nodes or self.args.scan_node not in graph.nodes:
            raise NavigationGraphError("OCR扩展搜索要求prepare_ocr和ocr节点同时存在")
        prepare = graph.getNodeMapPose("prepare_ocr")
        ocr = graph.getNodeMapPose(self.args.scan_node)
        yaw = float(ocr["yaw_rad"])
        dx = float(ocr["x_m"]) - float(prepare["x_m"])
        dy = float(ocr["y_m"]) - float(prepare["y_m"])
        reference_forward = dx * math.cos(yaw) + dy * math.sin(yaw)
        reference_lateral = -dx * math.sin(yaw) + dy * math.cos(yaw)
        original_diagonal = math.hypot(reference_forward, reference_lateral)
        extended_factor = 1.0 + behind_prepare_scale
        extended_diagonal = original_diagonal * extended_factor

        # read_receipt开始时底盘位于ocr，因此所有坐标均相对ocr表示。
        # 三档不是等距插值：0=ocr；-reference=prepare；
        # -reference*(1+scale)=prepare沿远离ocr方向再后退scale。
        forward_levels = (
            0.0,
            -reference_forward,
            -extended_factor * reference_forward,
        )
        lateral_levels = (
            0.0,
            -reference_lateral,
            -extended_factor * reference_lateral,
        )
        targets: list[tuple[str, float, float]] = []
        for row, forward in enumerate(forward_levels):
            column_indexes = range(columns) if row % 2 == 0 else range(columns - 1, -1, -1)
            for column in column_indexes:
                lateral = lateral_levels[column]
                if row == 0 and column == 0:
                    label = "ocr点"
                elif row == 1 and column == 1:
                    label = "prepare_ocr点"
                elif row == 2 and column == 2:
                    label = "prepare后方1/3角点"
                else:
                    label = f"扩展网格({row + 1},{column + 1})"
                targets.append((label, forward, lateral))
        print(
            "Task13 OCR扩展九点几何："
            f"prepare→ocr={original_diagonal:.3f}m，prepare后方延伸="
            f"{behind_prepare_scale:.3f}倍，总对角线={extended_diagonal:.3f}m"
            f"({extended_factor:.3f}倍)，明确采集ocr与prepare_ocr",
            flush=True,
        )
        return targets

    def _ocr_scene_nodes(self) -> dict[str, Mapping[str, Any]]:
        document = read_json(Path(self.args.scene).expanduser().resolve())
        nodes: dict[str, Mapping[str, Any]] = {}
        for node in document.get("robots", []):
            if isinstance(node, dict) and node.get("name"):
                nodes[str(node["name"])] = node
        return nodes

    def _ocr_shelf_axes(self) -> tuple[tuple[float, float], tuple[float, float], float]:
        """由各货架p点主方向平均得到地图切向/法向，不使用ocr1～ocr4。"""

        nodes = self._ocr_scene_nodes()
        doubled_x = 0.0
        doubled_y = 0.0
        shelf_count = 0
        for product_ids in PRODUCT_IDS_BY_SHELF.values():
            xs: list[float] = []
            ys: list[float] = []
            for product_id in product_ids:
                node = nodes.get(f"p_{product_id}")
                if not node:
                    continue
                xs.append(float(node["x"]))
                ys.append(float(node["y"]))
            if len(xs) < 2:
                continue
            mean_x = sum(xs) / len(xs)
            mean_y = sum(ys) / len(ys)
            cxx = sum((x - mean_x) ** 2 for x in xs) / len(xs)
            cyy = sum((y - mean_y) ** 2 for y in ys) / len(ys)
            cxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / len(xs)
            heading = 0.5 * math.atan2(2.0 * cxy, cxx - cyy)
            weight = float(len(xs))
            doubled_x += math.cos(2.0 * heading) * weight
            doubled_y += math.sin(2.0 * heading) * weight
            shelf_count += 1
        if shelf_count < 1 or math.hypot(doubled_x, doubled_y) < 1e-9:
            raise NavigationGraphError("Task18无法从货架p点估计平均方向")
        tangent_heading = 0.5 * math.atan2(doubled_y, doubled_x)
        ocr = nodes.get(self.args.scan_node) or nodes.get("ocr")
        if ocr is None:
            raise NavigationGraphError("Task18场景缺少ocr节点")
        yaw = math.radians(float(ocr["angle"]))
        body_left_heading = yaw + math.pi / 2.0
        delta = (tangent_heading - body_left_heading + math.pi) % math.pi - math.pi / 2.0
        if abs(delta) > math.pi / 4.0:
            tangent_heading += math.pi
        tangent = (math.cos(tangent_heading), math.sin(tangent_heading))
        normal = (-tangent[1], tangent[0])
        body_forward = (math.cos(yaw), math.sin(yaw))
        if normal[0] * body_forward[0] + normal[1] * body_forward[1] < 0.0:
            normal = (-normal[0], -normal[1])
        return tangent, normal, tangent_heading

    def _ocr_task18_square_relative_targets(
        self,
        side_m: float,
    ) -> list[tuple[str, float, float]]:
        """以ocr为中心生成货架平行正方形：中心 + 四角，朝向不变。"""

        if side_m <= 0.0:
            raise ValueError(f"Task18 OCR正方形边长必须大于0：{side_m:.3f}m")
        nodes = self._ocr_scene_nodes()
        ocr = nodes.get(self.args.scan_node) or nodes.get("ocr")
        if ocr is None:
            raise NavigationGraphError("Task18场景缺少ocr节点")
        yaw = math.radians(float(ocr["angle"]))
        tangent, normal, tangent_heading = self._ocr_shelf_axes()
        half = side_m / 2.0

        def map_offset_to_body(dx: float, dy: float) -> tuple[float, float]:
            return (
                dx * math.cos(yaw) + dy * math.sin(yaw),
                -dx * math.sin(yaw) + dy * math.cos(yaw),
            )

        # +normal≈机头前方，+tangent≈货架切向且靠近机身左侧。
        named_map = (
            ("OCR中心", (0.0, 0.0)),
            (
                "OCR前右",
                (
                    -half * tangent[0] + half * normal[0],
                    -half * tangent[1] + half * normal[1],
                ),
            ),
            (
                "OCR后右",
                (
                    -half * tangent[0] - half * normal[0],
                    -half * tangent[1] - half * normal[1],
                ),
            ),
            (
                "OCR后左",
                (
                    half * tangent[0] - half * normal[0],
                    half * tangent[1] - half * normal[1],
                ),
            ),
            (
                "OCR前左",
                (
                    half * tangent[0] + half * normal[0],
                    half * tangent[1] + half * normal[1],
                ),
            ),
        )
        targets = [
            (name, *map_offset_to_body(*offset))
            for name, offset in named_map
        ]
        print(
            "Task18 OCR正方形几何：source=ocr中心+四角；"
            f"边长={side_m:.3f}m；货架切向={math.degrees(tangent_heading):.3f}°；"
            f"ocr朝向保持={float(ocr['angle']):.3f}°；不使用ocr1～ocr4；"
            + "，".join(
                f"{name}=(body_x={forward:+.3f},body_y={lateral:+.3f})"
                for name, forward, lateral in targets
            ),
            flush=True,
        )
        return targets

    def _read_receipt_task9_legacy(
        self,
        default_product_ids: Sequence[str] = (),
        search_config: Mapping[str, Any] | None = None,
    ) -> tuple[Product, Product]:
        """Task9旧选择器，仅保留用于对照；Task13流程不会调用。"""

        config = dict(search_config or {})
        grid_rows = int(config.get("grid_rows", 3))
        grid_columns = int(config.get("grid_columns", 3))
        step_m = float(config.get("step_m", 0.50))
        speed_mps = float(config.get("speed_mps", 0.04))
        settle_seconds = float(config.get("settle_seconds", 0.30))
        capture_fps = float(config.get("capture_fps", 10.0))
        frames_per_grid_point = int(config.get("frames_per_grid_point", 10))
        minimum_frame_hits = int(config.get("minimum_frame_hits", 2))
        minimum_match_confidence = float(
            config.get("minimum_match_confidence", 0.60)
        )
        unique_match_min_confidence = float(
            config.get("unique_match_min_confidence", 0.52)
        )
        unique_match_min_margin = float(config.get("unique_match_min_margin", 0.06))
        ambiguous_fallback_min_ocr_confidence = float(
            config.get("ambiguous_fallback_min_ocr_confidence", 0.85)
        )
        result_root = Path(str(config.get("result_root", "~/OCR_result"))).expanduser()
        if (
            grid_rows < 2
            or grid_columns < 2
            or step_m < 0.02
            or not 0.0 < speed_mps <= 1.0
            or capture_fps <= 0.0
            or frames_per_grid_point < 1
            or minimum_frame_hits < 1
            or not 0.0 <= minimum_match_confidence <= 1.0
            or not 0.0 <= unique_match_min_confidence <= minimum_match_confidence
            or unique_match_min_margin < 0.0
            or not 0.0 <= ambiguous_fallback_min_ocr_confidence <= 1.0
        ):
            raise ValueError("Task13 OCR搜索参数范围无效")
        run_dir = result_root / time.strftime("%Y%m%d_%H%M%S")
        run_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"OCR搜索参数：网格={grid_rows}×{grid_columns}, "
            f"移动最大步长={step_m:.3f}m, "
            f"每点稳定={settle_seconds:.2f}s后采集"
            f"{frames_per_grid_point}帧@{capture_fps:.1f}FPS, "
            f"结果目录={run_dir}",
            flush=True,
        )
        moved = False
        last_error: BaseException | None = None
        product_ids: tuple[str, str] | None = None
        grid_targets = self._ocr_grid_targets(grid_rows, grid_columns)
        try:
            for attempt, (target_label, target_pose) in enumerate(
                grid_targets, start=1
            ):
                print(
                    f"OCR网格点 {attempt}/{len(grid_targets)}：{target_label}",
                    flush=True,
                )
                try:
                    if self.args.ocr_response:
                        response = read_json(self.args.ocr_response)
                    elif not self.args.execute and not self.args.ocr_image:
                        response = read_json(DEFAULT_SAMPLE_RESPONSE)
                    else:
                        position_dir = run_dir / f"position_{attempt:02d}"
                        if self.args.ocr_image:
                            image_path = self._ocr_capture_path(position_dir, 1)
                            image_paths = [image_path]
                        else:
                            moved = self._move_ocr_to_map_target(
                                target_pose,
                                step_m,
                                speed_mps,
                                0.0,
                                target_label,
                            ) or moved
                            if settle_seconds:
                                print(
                                    f"{target_label}稳定等待{settle_seconds:.2f}s…",
                                    flush=True,
                                )
                                time.sleep(settle_seconds)
                            image_paths = capture_jpeg_sequence(
                                self.args.ocr_camera_topic,
                                position_dir,
                                frames_per_grid_point,
                                capture_fps,
                                self.args.ocr_capture_timeout,
                            )
                        print(
                            f"停车采集并送入OCR：{len(image_paths)}张，开始PP-OCR推理…",
                            flush=True,
                        )
                        response = self._ppocr_recognize(
                            image_paths,
                            accumulate=True,
                            reset=attempt == 1,
                        )
                        all_ranked = list(response.get("candidates", []))
                        ranked = [
                            candidate
                            for candidate in all_ranked
                            if int(candidate.get("frame_hits", 0)) >= minimum_frame_hits
                            and not bool(candidate.get("ambiguous", False))
                        ]
                        for index, candidate in enumerate(ranked):
                            next_score = (
                                float(ranked[index + 1].get("confidence", 0.0))
                                if index + 1 < len(ranked)
                                else 0.0
                            )
                            score = float(candidate.get("confidence", 0.0))
                            candidate["lead_margin"] = score - next_score
                            candidate["accepted_by_unique_margin"] = (
                                score >= unique_match_min_confidence
                                and score - next_score >= unique_match_min_margin
                            )
                        candidates = [
                            candidate
                            for candidate in ranked
                            if float(candidate.get("confidence", 0.0))
                            >= minimum_match_confidence
                            or bool(candidate.get("accepted_by_unique_margin", False))
                        ]
                        # 若小票只写品牌而没有口味，匹配器会给同分组指定一个
                        # fallback_preferred。它可绕过多帧门槛，但必须有较高OCR
                        # 置信度；若其证据已被更具体的正常候选覆盖，则不重复选。
                        accepted_evidence = [
                            normalize_receipt_evidence(
                                str(candidate.get("evidence", ""))
                            )
                            for candidate in candidates
                        ]
                        for candidate in all_ranked:
                            if len(candidates) >= 2:
                                break
                            if not bool(candidate.get("fallback_preferred", False)):
                                continue
                            if float(candidate.get("ocr_confidence", 0.0)) < (
                                ambiguous_fallback_min_ocr_confidence
                            ):
                                continue
                            if float(candidate.get("confidence", 0.0)) < (
                                unique_match_min_confidence
                            ):
                                continue
                            evidence = normalize_receipt_evidence(
                                str(candidate.get("evidence", ""))
                            )
                            if evidence and any(
                                evidence in accepted or accepted in evidence
                                for accepted in accepted_evidence
                                if accepted
                            ):
                                continue
                            selected = dict(candidate)
                            selected["accepted_by_brand_fallback"] = True
                            candidates.append(selected)
                            accepted_evidence.append(evidence)
                        response["accepted_candidates"] = candidates
                        response["result"] = [
                            {"type": item["type"], "name": item["name"]}
                            for item in candidates[:2]
                        ]
                        # Always persist and print raw per-frame OCR plus all whitelist
                        # candidates before validating the final two products. This is
                        # deliberately before the exception path so failed runs remain
                        # diagnosable at the command line and in ~/OCR_result.
                        raw_path = run_dir / f"attempt_{attempt:02d}_ppocr_raw.json"
                        raw_path.write_text(
                            json.dumps(response, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8",
                        )
                        print("PP-OCR逐帧原始输出与白名单候选：", flush=True)
                        print(json.dumps(response, ensure_ascii=False, indent=2), flush=True)
                        if len(response["result"]) != 2:
                            raise ReceiptOcrError(
                                "PP-OCR跨帧白名单匹配未得到两个有效商品："
                                f"候选数={len(response['result'])}；原始输出={raw_path}"
                            )
                    (run_dir / f"attempt_{attempt:02d}_result.json").write_text(
                        json.dumps(response, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    print("OCR最终识别结果：")
                    print(json.dumps(response, ensure_ascii=False, indent=2), flush=True)
                    product_ids = two_product_ids(response)
                    break
                except (OSError, ValueError, ReceiptOcrError) as exc:
                    last_error = exc
                    error_record = {
                        "attempt": attempt,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                    (run_dir / f"attempt_{attempt:02d}_error.json").write_text(
                        json.dumps(error_record, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    print("OCR本轮识别失败：")
                    print(json.dumps(error_record, ensure_ascii=False, indent=2), flush=True)
        finally:
            if moved:
                graph = self._require_graph()
                previous_speed = graph.linear_speed
                try:
                    graph.linear_speed = speed_mps
                    print("OCR搜索结束，恢复到prepare_ocr实测起点…", flush=True)
                    graph.recoverState()
                finally:
                    graph.linear_speed = previous_speed

        if product_ids is None:
            exc = last_error or ReceiptOcrError("OCR多次尝试仍无有效结果")
            if self.args.execute:
                raise ReceiptOcrError(
                    f"OCR九点网格搜索{len(grid_targets)}个位置仍失败；"
                    f"完整记录：{run_dir}；最后错误：{exc}"
                ) from exc
            fallback = tuple(str(value) for value in default_product_ids)
            if len(fallback) != 2 or fallback[0] == fallback[1]:
                raise ValueError(
                    "测试环境OCR回退必须配置两个不同的默认商品ID"
                ) from exc
            product_ids = (fallback[0], fallback[1])
            print(
                "[WARN] 测试环境未得到两个有效OCR商品，改用默认ID："
                + "、".join(product_ids)
                + f"；原错误：{exc}",
                file=sys.stderr,
            )

        products: list[Product] = []
        latest_names = load_product_names()
        for product_id in product_ids:
            try:
                product = resolve_product(product_id)
            except KeyError as exc:
                raise ValueError(
                    f"商品层级数组中没有OCR商品ID：{product_id}"
                ) from exc
            if latest_names.get(product_id) != product.name:
                raise RuntimeError(
                    f"商品名不一致：{product_id}="
                    f"{product.name}/{latest_names.get(product_id)}"
                )
            products.append(product)

        print(
            "OCR选择两个商品："
            + "，".join(
                f"{product.product_id}={product.name}" for product in products
            )
        )
        return products[0], products[1]

    @staticmethod
    def _set_ros_parameter(node: str, parameter: str, value: object) -> None:
        """通过用户已验证的ros2 param接口修改D405运行时参数。"""

        # Task13可能从eai/PP-OCR虚拟环境启动。此时直接执行ros2会继承被覆盖的
        # PYTHONPATH，/opt/ros/jazzy/bin/ros2虽然存在，却会找不到ros2cli。
        # 固定使用系统Python并把ROS Jazzy包路径放回最前面，避免OCR结束时
        # “恢复自动曝光”静默失败、相机长期停留在手动曝光。
        ros2 = Path("/opt/ros/jazzy/bin/ros2")
        system_python = Path("/usr/bin/python3")
        ros_python_path = "/opt/ros/jazzy/lib/python3.12/site-packages"
        if not ros2.is_file() or not system_python.is_file():
            raise ReceiptOcrError(
                f"ROS 2参数工具不存在：python={system_python}, ros2={ros2}"
            )
        environment = dict(os.environ)
        existing_python_path = environment.get("PYTHONPATH", "")
        python_path_parts = [
            item for item in existing_python_path.split(os.pathsep) if item
        ]
        environment["PYTHONPATH"] = os.pathsep.join(
            [ros_python_path]
            + [item for item in python_path_parts if item != ros_python_path]
        )
        for variable, required_paths in {
            "LD_LIBRARY_PATH": (
                "/opt/ros/jazzy/lib/aarch64-linux-gnu",
                "/opt/ros/jazzy/lib",
            ),
            "AMENT_PREFIX_PATH": ("/opt/ros/jazzy",),
            "PATH": ("/opt/ros/jazzy/bin",),
        }.items():
            existing_parts = [
                item
                for item in environment.get(variable, "").split(os.pathsep)
                if item
            ]
            environment[variable] = os.pathsep.join(
                list(required_paths)
                + [item for item in existing_parts if item not in required_paths]
            )
        environment.pop("PYTHONHOME", None)
        if isinstance(value, bool):
            serialized = "true" if value else "false"
        else:
            serialized = str(value)
        command = [
            str(system_python),
            str(ros2),
            "param",
            "set",
            node,
            parameter,
            serialized,
        ]
        try:
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=10.0,
                env=environment,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ReceiptOcrError(
                f"D405参数设置命令执行失败：{parameter}={serialized}；{exc}"
            ) from exc
        output = " ".join(
            item.strip() for item in (completed.stdout, completed.stderr) if item.strip()
        )
        if completed.returncode != 0 or "successful" not in output.lower():
            raise ReceiptOcrError(
                f"D405参数设置失败：{parameter}={serialized}；"
                f"exit={completed.returncode}；output={output or '<empty>'}"
            )
        print(f"D405参数已设置：{parameter}={serialized}", flush=True)

    def _enable_ocr_manual_exposure(
        self,
        config: Mapping[str, Any],
        run_dir: Path,
        rotate_cw_deg: int = 90,
    ) -> bool:
        """进入OCR手动曝光，并采集不参与识别的稳定帧。"""

        node = str(config.get(
            "camera_parameter_node", "/realcam_right_hand/realcam_right_hand"
        ))
        auto_parameter = str(config.get(
            "auto_exposure_parameter", "depth_module.enable_auto_exposure"
        ))
        exposure_parameter = str(config.get(
            "exposure_parameter", "depth_module.exposure"
        ))
        gain_parameter = str(config.get("gain_parameter", "depth_module.gain"))
        exposure = int(config.get("manual_exposure", 3000))
        gain = int(config.get("manual_gain", 16))
        warmup_frames = int(config.get("exposure_warmup_frames", 8))
        warmup_fps = float(config.get("exposure_warmup_fps", 10.0))
        if exposure <= 0 or gain < 0 or warmup_frames < 0 or warmup_fps <= 0.0:
            raise ValueError(
                "D405 OCR曝光配置要求exposure>0、gain>=0、warmup_frames>=0、warmup_fps>0"
            )

        auto_disabled = False
        try:
            self._set_ros_parameter(node, auto_parameter, False)
            auto_disabled = True
            self._set_ros_parameter(node, exposure_parameter, exposure)
            self._set_ros_parameter(node, gain_parameter, gain)
            print(
                f"D405 OCR手动曝光已启用：node={node}, exposure={exposure}, "
                f"gain={gain}, 稳定帧={warmup_frames}",
                flush=True,
            )
            if warmup_frames:
                warmup_paths = capture_jpeg_sequence(
                    self.args.ocr_camera_topic,
                    run_dir / "exposure_warmup",
                    warmup_frames,
                    warmup_fps,
                    self.args.ocr_capture_timeout,
                    rotate_cw_deg=rotate_cw_deg,
                )
                print(
                    f"D405曝光稳定完成：已丢弃{len(warmup_paths)}帧；"
                    f"排查图片={run_dir / 'exposure_warmup'}",
                    flush=True,
                )
            return True
        except BaseException as exc:
            if auto_disabled:
                try:
                    self._set_ros_parameter(node, auto_parameter, True)
                    print("D405曝光初始化失败，已恢复自动曝光。", flush=True)
                except Exception as restore_exc:
                    print(
                        f"[WARN] D405曝光初始化失败后无法恢复自动曝光：{restore_exc}",
                        file=sys.stderr,
                        flush=True,
                    )
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            print(
                "D405手动曝光初始化失败，改用自动曝光继续OCR："
                f"{exc}",
                flush=True,
            )
            time.sleep(0.8)
            return False

    def _restore_ocr_auto_exposure(self, config: Mapping[str, Any]) -> None:
        """OCR结束后恢复自动曝光；恢复失败只告警，不掩盖OCR原始结果。"""

        node = str(config.get(
            "camera_parameter_node", "/realcam_right_hand/realcam_right_hand"
        ))
        parameter = str(config.get(
            "auto_exposure_parameter", "depth_module.enable_auto_exposure"
        ))
        try:
            self._set_ros_parameter(node, parameter, True)
            print("D405 OCR结束：已恢复自动曝光。", flush=True)
        except Exception as exc:
            print(
                f"[WARN] D405 OCR结束后恢复自动曝光失败，请手动检查：{exc}",
                file=sys.stderr,
                flush=True,
            )

    def read_receipt(
        self,
        default_product_ids: Sequence[str] = (),
        search_config: Mapping[str, Any] | None = None,
    ) -> tuple[Product, Product]:
        """Task18三后端入口：本地图像Qwen、本地文字Qwen、原始远程API。"""

        config = dict(search_config or {})
        square_side_m = float(config.get("square_side_m", 0.10))
        speed_mps = float(config.get("speed_mps", 0.04))
        settle_seconds = float(config.get("settle_seconds", 0.50))
        capture_fps = float(config.get("capture_fps", 10.0))
        rotate_cw_deg = int(config.get("image_rotate_cw_deg", 90))
        frames_per_point = int(config.get("frames_per_point", 3))
        move_capture_interval_seconds = float(
            config.get("move_capture_interval_seconds", 0.50)
        )
        path_recheck_enabled = bool(config.get("path_recheck_enabled", True))
        path_recheck_min_text_frames = int(
            config.get("path_recheck_min_text_frames", 3)
        )
        path_recheck_frames_at_point = int(
            config.get("path_recheck_frames_at_point", frames_per_point)
        )
        qwen_min_product_score = float(config.get("qwen_min_product_score", 1.0))
        min_family_votes = int(config.get("min_family_votes", 2))
        use_manual_exposure = bool(config.get("use_manual_exposure", False))
        raw_exclusive_groups = config.get("mutually_exclusive_product_groups", ())
        if isinstance(raw_exclusive_groups, (str, bytes)):
            raise ValueError("mutually_exclusive_product_groups必须是二维ID序列")
        exclusive_groups = normalize_exclusive_product_groups(raw_exclusive_groups)
        result_root = Path(str(config.get("result_root", "~/OCR_result"))).expanduser()
        backend = self.args.ocr_backend
        run_dir = result_root / time.strftime("%Y%m%d_%H%M%S")
        run_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"Task18 OCR后端={backend}；五点=ocr中心+货架平行正方形四角；"
            f"边长={square_side_m:.3f}m；朝向保持ocr节点不变；"
            f"每点稳定={settle_seconds:.2f}s后采{frames_per_point}张"
            f"@{capture_fps:.1f}FPS；移动中每{move_capture_interval_seconds:.2f}s采1张；"
            f"路径复检={'开启' if path_recheck_enabled else '关闭'}"
            f"(商品文字帧>={path_recheck_min_text_frames})；"
            f"Qwen提交门槛={qwen_min_product_score:.1f}；"
            f"曝光模式={'手动临时覆盖' if use_manual_exposure else '保持相机当前状态'}；"
            f"采图旋转=顺时针{rotate_cw_deg}°；"
            f"口味互斥系列={len(exclusive_groups)}组；"
            f"结果目录={run_dir}",
            flush=True,
        )

        if self.args.ocr_response:
            response = read_json(self.args.ocr_response)
            product_ids = two_product_ids(response, exclusive_groups)
        elif not self.args.execute and not self.args.ocr_image:
            response = read_json(DEFAULT_SAMPLE_RESPONSE)
            product_ids = two_product_ids(response, exclusive_groups)
        else:
            # Task18已经由流程导航到ocr；目标是相对ocr中心的货架平行正方形。
            all_ocr_frames: list[list[dict[str, Any]]] = []
            response: dict[str, Any] | None = None
            position_responses: list[dict[str, Any]] = []
            confirmed_response: dict[str, Any] | None = None
            moved = not bool(self.args.ocr_image)
            targets = self._ocr_task18_square_relative_targets(square_side_m)
            (run_dir / "ocr_relative_points.json").write_text(
                json.dumps(
                    [
                        {
                            "index": index,
                            "name": label,
                            "body_x_m": forward,
                            "body_y_m": lateral,
                        }
                        for index, (label, forward, lateral) in enumerate(targets, 1)
                    ],
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            if frames_per_point < 1:
                raise ValueError("Task18每点静止采集张数必须至少为1")
            if move_capture_interval_seconds <= 0.0:
                raise ValueError("Task18移动采集间隔必须大于0秒")
            if path_recheck_min_text_frames < 1:
                raise ValueError("Task18路径复检文字帧阈值必须至少为1")
            if path_recheck_frames_at_point < 1:
                raise ValueError("Task18路径复检到点采集张数必须至少为1")
            local_matcher: Any | None = None
            from qwen_ocr_text_matcher_18 import (
                QwenTextMatchError,
                ocr_match_texts_to_ids,
            )

            if backend in {"local-image", "local-text"}:
                from qwen_ocr_text_matcher_18 import QwenOcrTextMatcher, ocr_match_texts_to_ids

                local_matcher = QwenOcrTextMatcher(
                    PRODUCT_NAMES,
                    api_url=self.args.ocr_api_url,
                    model=self.args.ocr_model,
                    timeout=self.args.ocr_timeout,
                    mutually_exclusive_groups=exclusive_groups,
                )
            manual_exposure_active = False
            try:
                if not self.args.ocr_image and use_manual_exposure:
                    manual_exposure_active = self._enable_ocr_manual_exposure(
                        config, run_dir, rotate_cw_deg=rotate_cw_deg
                    )
                    if not manual_exposure_active:
                        print(
                            "D405手动曝光未生效，五点OCR在自动曝光下继续。",
                            flush=True,
                        )
                elif not self.args.ocr_image:
                    print(
                        "D405 OCR曝光模式：保持相机当前状态，不关闭自动曝光，"
                        "不设置曝光/增益。",
                        flush=True,
                    )
                previous_forward = 0.0
                previous_lateral = 0.0
                graph = self._require_graph()
                for index, (label, target_forward, target_lateral) in enumerate(targets, 1):
                    print(
                        f"Task18 OCR位置 {index}/{len(targets)}：{label}；"
                        f"到点静止采集={frames_per_point}张",
                        flush=True,
                    )
                    position_dir = run_dir / f"position_{index:02d}"
                    position_dir.mkdir(parents=True, exist_ok=True)
                    if self.args.ocr_image:
                        paths = [
                            self._ocr_capture_path(position_dir, 1)
                        ]
                        segment_start_forward = target_forward
                        segment_start_lateral = target_lateral
                        delta_forward = 0.0
                        delta_lateral = 0.0
                        distance = 0.0
                    else:
                        segment_start_forward = previous_forward
                        segment_start_lateral = previous_lateral
                        delta_forward = target_forward - previous_forward
                        delta_lateral = target_lateral - previous_lateral
                        distance = math.hypot(delta_forward, delta_lateral)
                        moving_paths: list[Path] = []
                        if distance >= 0.005:
                            moving_paths = self._move_ocr_with_interval_capture(
                                delta_forward,
                                delta_lateral,
                                speed_mps=speed_mps,
                                interval_seconds=move_capture_interval_seconds,
                                destination_dir=position_dir,
                                label=label,
                                rotate_cw_deg=rotate_cw_deg,
                            )
                        previous_forward = target_forward
                        previous_lateral = target_lateral
                        if settle_seconds:
                            time.sleep(settle_seconds)
                        settled_paths = capture_jpeg_sequence(
                            self.args.ocr_camera_topic,
                            position_dir,
                            frames_per_point,
                            capture_fps,
                            self.args.ocr_capture_timeout,
                            rotate_cw_deg=rotate_cw_deg,
                        )
                        print(
                            f"本点静止采集完成：{len(settled_paths)}张；"
                            f"本段沿途={len(moving_paths)}张",
                            flush=True,
                        )
                        paths = [*moving_paths, *settled_paths]

                    last_image: Path | None = None
                    round_ppocr: list[dict[str, Any]] = []
                    round_response: dict[str, Any] | None = None
                    text_frame_count = 0
                    product_text_frame_count = 0
                    scored_frames: list[dict[str, Any]] = []

                    for frame_number, image_path in enumerate(paths, 1):
                        last_image = image_path
                        if backend not in {"local-image", "local-text"}:
                            continue
                        ppocr = self._ppocr_recognize(
                            [image_path], accumulate=False, reset=False
                        )
                        round_ppocr.append(ppocr)
                        frames = list(ppocr.get("frames", []))
                        all_ocr_frames.extend(frames)
                        candidates_by_frame = list(ppocr.get("frame_candidates", []))
                        candidates = (
                            list(candidates_by_frame[0]) if candidates_by_frame else []
                        )
                        frame_items = list(frames[0]) if frames else []
                        frame_text = [str(item.get("text", "")) for item in frame_items]
                        frame_scores = [
                            float(item.get("score") or 0.0) for item in frame_items
                        ]
                        candidate_ids = [
                            str(item.get("type", ""))
                            for item in candidates
                            if str(item.get("type", ""))
                        ]
                        useful_text = ocr_useful_texts(frame_text, frame_scores)
                        product_score = ocr_text_product_score(useful_text)
                        rotation_note = (
                            f"，落盘旋转=顺时针{rotate_cw_deg}°"
                            if rotate_cw_deg
                            else ""
                        )
                        print(
                            f"采集帧#{frame_number} PP-OCR：text={frame_text}，"
                            f"useful={useful_text}，score={product_score:.2f}，"
                            f"candidate_ids={candidate_ids}{rotation_note}",
                            flush=True,
                        )
                        if any(text.strip() for text in frame_text):
                            text_frame_count += 1
                        if useful_text:
                            product_text_frame_count += 1
                        scored_frames.append(
                            {
                                "path": image_path,
                                "text": frame_text,
                                "useful_text": useful_text,
                                "score": product_score,
                                "candidate_ids": candidate_ids,
                            }
                        )

                    print(
                        f"Task18本段原始文字帧={text_frame_count}/{len(paths)}，"
                        f"商品文字帧={product_text_frame_count}；"
                        f"Qwen门槛={qwen_min_product_score:.1f}，"
                        f"复检阈值={path_recheck_min_text_frames}",
                        flush=True,
                    )

                    if last_image is None:
                        raise ReceiptOcrError(f"OCR第{index}轮没有采集到图片")

                    (run_dir / f"position_{index:02d}_ppocr.json").write_text(
                        json.dumps(round_ppocr, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    best_frame = max(
                        scored_frames,
                        key=lambda item: (
                            float(item["score"]),
                            len(item["useful_text"]),
                            len(item["candidate_ids"]),
                        ),
                        default=None,
                    )
                    merged_useful = list(
                        dict.fromkeys(
                            text
                            for item in scored_frames
                            for text in item["useful_text"]
                        )
                    )
                    family_by_id: dict[str, int] = {}
                    for family_index, group in enumerate(exclusive_groups):
                        for product_id in group:
                            family_by_id[str(product_id)] = family_index
                    local_ids = ocr_match_texts_to_ids(
                        merged_useful, PRODUCT_NAMES, family_by_id
                    )
                    merged_candidates = list(
                        dict.fromkeys(
                            [
                                *local_ids,
                                *(
                                    product_id
                                    for item in scored_frames
                                    for product_id in item["candidate_ids"]
                                ),
                            ]
                        )
                    )
                    if local_ids:
                        print(
                            "Task18 PP-OCR近义词本地候选："
                            + "，".join(
                                f"{product_id}={PRODUCT_NAMES[product_id]}"
                                for product_id in local_ids
                            ),
                            flush=True,
                        )
                    should_submit = bool(
                        best_frame is not None
                        and local_matcher is not None
                        and (
                            float(best_frame["score"]) >= qwen_min_product_score
                            or merged_candidates
                            or len(merged_useful) >= 2
                        )
                    )
                    if should_submit and best_frame is not None:
                        submit_path = Path(best_frame["path"])
                        print(
                            "Task18按文字完整度提交Qwen一次："
                            f"{submit_path}，score={float(best_frame['score']):.2f}，"
                            f"useful={merged_useful}",
                            flush=True,
                        )
                        try:
                            if backend == "local-image":
                                round_response = local_matcher.match_images(
                                    [submit_path],
                                    ocr_hints=merged_useful or best_frame["useful_text"],
                                    candidate_ids=merged_candidates
                                    or best_frame["candidate_ids"],
                                )
                            else:
                                round_response = local_matcher.match(all_ocr_frames)
                            ocr_result_ids(round_response, exclusive_groups)
                            round_response["ppocr_selected_text"] = merged_useful
                            round_response["ppocr_selected_image"] = str(submit_path)
                            round_response["ppocr_product_score"] = float(
                                best_frame["score"]
                            )
                        except (
                            OSError,
                            ValueError,
                            ReceiptOcrError,
                            QwenTextMatchError,
                        ) as exc:
                            print(f"本轮完整度最高帧Qwen未落地商品：{exc}", flush=True)
                            round_response = None
                        qwen_ids: list[str] = []
                        if round_response is not None:
                            qwen_ids = ocr_result_ids(round_response, exclusive_groups)
                        merged_ids: list[str] = []
                        for product_id in [*local_ids, *qwen_ids]:
                            if product_id in merged_ids:
                                continue
                            family = product_family_key(product_id, exclusive_groups)
                            if any(
                                product_family_key(existing, exclusive_groups) == family
                                for existing in merged_ids
                            ):
                                continue
                            merged_ids.append(product_id)
                            if len(merged_ids) >= 2:
                                break
                        if merged_ids:
                            round_response = {
                                **(round_response or {}),
                                "status": "success",
                                "error": None,
                                "result": [
                                    {
                                        "type": product_id,
                                        "name": PRODUCT_NAMES[product_id],
                                    }
                                    for product_id in merged_ids
                                ],
                                "ppocr_selected_text": merged_useful,
                                "ocr_grounded_ids": list(local_ids),
                                "source": "ppocr_local+qwen"
                                if qwen_ids
                                else "ppocr_local_synonym",
                            }
                            print(
                                "Task18本轮落地商品："
                                + "，".join(
                                    f"{product_id}={PRODUCT_NAMES[product_id]}"
                                    for product_id in merged_ids
                                )
                                + f"；来源={round_response['source']}",
                                flush=True,
                            )
                    elif local_ids:
                        round_response = {
                            "status": "success",
                            "error": None,
                            "result": [
                                {"type": product_id, "name": PRODUCT_NAMES[product_id]}
                                for product_id in local_ids
                            ],
                            "ppocr_selected_text": merged_useful,
                            "ocr_grounded_ids": list(local_ids),
                            "source": "ppocr_local_synonym",
                        }
                        print(
                            "Task18Qwen未提交，使用PP-OCR近义词候选："
                            + "，".join(
                                f"{product_id}={PRODUCT_NAMES[product_id]}"
                                for product_id in local_ids
                            ),
                            flush=True,
                        )
                    else:
                        print(
                            "Task18本位置商品文字完整度不足，跳过Qwen，避免噪声假召回",
                            flush=True,
                        )

                    # 本段出现足够多的非空文字帧且第一次Qwen已得到合法双商品时，
                    # 退回上一搜索点，再沿完全相同的位移重走一次。复检只使用重走
                    # 期间新采集的图片/文字，避免把第一次证据带入第二次判断。
                    # 小票文字已经直接落地两个商品时不再复检，避免宽文本把TensorRT拉崩。
                    grounded_ids = [
                        str(value)
                        for value in (round_response or {}).get("ocr_grounded_ids", [])
                    ]
                    would_recheck = (
                        path_recheck_enabled
                        and not self.args.ocr_image
                        and distance >= 0.005
                        and product_text_frame_count >= path_recheck_min_text_frames
                        and round_response is not None
                        and len(ocr_result_ids(round_response, exclusive_groups)) == 2
                    )
                    if would_recheck and len(grounded_ids) >= 2:
                        print(
                            "Task18两个商品均已被小票文字直接落地，跳过路径复检",
                            flush=True,
                        )
                    if would_recheck and len(grounded_ids) < 2:
                        first_ids = tuple(
                            sorted(ocr_result_ids(round_response, exclusive_groups))
                        )
                        replay_dir = position_dir / "path_recheck"
                        replay_dir.mkdir(parents=True, exist_ok=True)
                        print(
                            "Task18触发路径复检："
                            f"文字帧={text_frame_count}，先从{label}退回上一点"
                            f"({segment_start_forward:+.3f},"
                            f"{segment_start_lateral:+.3f})，再重走本段；"
                            f"首次IDs={first_ids}",
                            flush=True,
                        )
                        previous_speed = graph.linear_speed
                        try:
                            graph.linear_speed = speed_mps
                            graph.moveBy(-delta_forward, -delta_lateral, 0.0)
                        finally:
                            graph.linear_speed = previous_speed

                        replay_moving_paths = self._move_ocr_with_interval_capture(
                            delta_forward,
                            delta_lateral,
                            speed_mps=speed_mps,
                            interval_seconds=move_capture_interval_seconds,
                            destination_dir=replay_dir,
                            label=f"{label}路径复检",
                            rotate_cw_deg=rotate_cw_deg,
                        )
                        if settle_seconds:
                            time.sleep(settle_seconds)
                        replay_settled_paths = capture_jpeg_sequence(
                            self.args.ocr_camera_topic,
                            replay_dir,
                            path_recheck_frames_at_point,
                            capture_fps,
                            self.args.ocr_capture_timeout,
                            rotate_cw_deg=rotate_cw_deg,
                        )
                        replay_paths = [*replay_moving_paths, *replay_settled_paths]
                        replay_frames: list[list[dict[str, Any]]] = []
                        replay_ppocr: list[dict[str, Any]] = []
                        replay_scored: list[dict[str, Any]] = []
                        for replay_path in replay_paths:
                            try:
                                ppocr = self._ppocr_recognize(
                                    [replay_path], accumulate=False, reset=False
                                )
                            except ReceiptOcrError as exc:
                                print(
                                    "Task18路径复检PP-OCR失败，保留首次结果："
                                    f"{exc}",
                                    flush=True,
                                )
                                replay_scored = []
                                break
                            replay_ppocr.append(ppocr)
                            frames = list(ppocr.get("frames", []))
                            replay_frames.extend(frames)
                            all_ocr_frames.extend(frames)
                            frame_items = list(frames[0]) if frames else []
                            frame_text = [
                                str(item.get("text", "")) for item in frame_items
                            ]
                            frame_scores = [
                                float(item.get("score") or 0.0) for item in frame_items
                            ]
                            candidates_by_frame = list(
                                ppocr.get("frame_candidates", [])
                            )
                            candidates = (
                                list(candidates_by_frame[0])
                                if candidates_by_frame
                                else []
                            )
                            useful_text = ocr_useful_texts(frame_text, frame_scores)
                            replay_scored.append(
                                {
                                    "path": replay_path,
                                    "useful_text": useful_text,
                                    "score": ocr_text_product_score(useful_text),
                                    "candidate_ids": [
                                        str(item.get("type", ""))
                                        for item in candidates
                                        if str(item.get("type", ""))
                                    ],
                                }
                            )
                        (replay_dir / "ppocr.json").write_text(
                            json.dumps(replay_ppocr, ensure_ascii=False, indent=2)
                            + "\n",
                            encoding="utf-8",
                        )
                        best_replay = max(
                            replay_scored,
                            key=lambda item: (
                                float(item["score"]),
                                len(item["useful_text"]),
                            ),
                            default=None,
                        )
                        print(
                            "Task18路径复检采集完成："
                            f"图片={len(replay_paths)}，"
                            f"商品文字帧="
                            f"{sum(1 for item in replay_scored if item['useful_text'])}",
                            flush=True,
                        )
                        replay_response: dict[str, Any] | None = None
                        if (
                            best_replay is not None
                            and (
                                float(best_replay["score"]) >= qwen_min_product_score
                                or best_replay["useful_text"]
                                or best_replay["candidate_ids"]
                            )
                        ):
                            try:
                                if backend == "local-image":
                                    replay_response = local_matcher.match_images(
                                        [best_replay["path"]],
                                        ocr_hints=best_replay["useful_text"],
                                        candidate_ids=best_replay["candidate_ids"],
                                    )
                                elif backend == "local-text":
                                    replay_response = local_matcher.match(replay_frames)
                                if replay_response is not None:
                                    replay_ids = tuple(
                                        sorted(
                                            ocr_result_ids(
                                                replay_response, exclusive_groups
                                            )
                                        )
                                    )
                                    print(
                                        "Task18路径复检Qwen结果："
                                        f"首次={first_ids}，复检={replay_ids}",
                                        flush=True,
                                    )
                                    if replay_ids == first_ids and len(replay_ids) == 2:
                                        round_response["path_recheck_confirmed"] = True
                                        round_response["path_recheck_ids"] = list(
                                            replay_ids
                                        )
                                        round_response["path_recheck_response"] = (
                                            replay_response
                                        )
                                        confirmed_response = round_response
                                        print(
                                            "Task18两次OCR结果一致，提前结束五点搜索；"
                                            "随后返回prepare_ocr。",
                                            flush=True,
                                        )
                            except (
                                OSError,
                                ValueError,
                                ReceiptOcrError,
                                QwenTextMatchError,
                            ) as exc:
                                print(f"Task18路径复检未得到可落地商品：{exc}", flush=True)
                    if round_response is not None:
                        round_ids = ocr_result_ids(round_response, exclusive_groups)
                        round_response["position_round"] = index
                        round_response["position_label"] = label
                        position_responses.append(round_response)
                        print(
                            f"Task18 OCR位置{index}完成计票：ids={round_ids}；"
                            f"继续完成剩余位置",
                            flush=True,
                        )
                    if confirmed_response is not None:
                        break
                    if self.args.ocr_image:
                        break

                if confirmed_response is not None:
                    response = confirmed_response
                elif position_responses:
                    # 先按系列累加九点票数，避免同一商品的多个口味彼此分票并挤掉
                    # 第二种商品；选出两个系列后，再在各系列内选具体ID。
                    family_votes: dict[str, int] = {}
                    family_first_seen: dict[str, int] = {}
                    id_votes: dict[str, int] = {}
                    id_first_seen: dict[str, int] = {}
                    vote_index = 0
                    for candidate_response in position_responses:
                        ids = ocr_result_ids(candidate_response, exclusive_groups)
                        grounded = {
                            str(value)
                            for value in candidate_response.get("ocr_grounded_ids", [])
                        }
                        for product_id in ids:
                            family = product_family_key(product_id, exclusive_groups)
                            increment = (
                                min_family_votes if product_id in grounded else 1
                            )
                            family_votes[family] = family_votes.get(family, 0) + increment
                            family_first_seen.setdefault(family, vote_index)
                            id_votes[product_id] = id_votes.get(product_id, 0) + increment
                            id_first_seen.setdefault(product_id, vote_index)
                            vote_index += 1
                    winning_families = [
                        family
                        for family in sorted(
                            family_votes,
                            key=lambda family: (
                                -family_votes[family],
                                family_first_seen[family],
                            ),
                        )
                        if family_votes[family] >= min_family_votes
                    ][:2]
                    if len(winning_families) != 2:
                        raise ReceiptOcrError(
                            f"五点OCR只有{len(winning_families)}个有效商品系列"
                        )
                    winning_ids: list[str] = []
                    for family in winning_families:
                        members = [
                            product_id
                            for product_id in id_votes
                            if product_family_key(product_id, exclusive_groups) == family
                        ]
                        winning_ids.append(
                            min(
                                members,
                                key=lambda product_id: (
                                    -id_votes[product_id],
                                    id_first_seen[product_id],
                                    int(product_id),
                                ),
                            )
                        )
                    response = {
                        "status": "success",
                        "error": None,
                        "result": [
                            {"type": product_id, "name": PRODUCT_NAMES[product_id]}
                            for product_id in winning_ids
                        ],
                        "family_vote_summary": family_votes,
                        "product_vote_summary": id_votes,
                        "winning_families": winning_families,
                        "winning_ids": winning_ids,
                        "valid_position_results": len(position_responses),
                        "position_results": [
                            {
                                "position_round": item.get("position_round"),
                                "position_label": item.get("position_label"),
                                "ids": list(
                                    ocr_result_ids(item, exclusive_groups)
                                ),
                            }
                            for item in position_responses
                        ],
                        "qwen_raw": json.dumps(
                            [item.get("qwen_raw", item) for item in position_responses],
                            ensure_ascii=False,
                        ),
                    }
                    print(
                        "Task18五点完成系列聚合："
                        f"family_votes={family_votes}，id_votes={id_votes}，"
                        f"winner={winning_ids}",
                        flush=True,
                    )

                if response is None:
                    raise ReceiptOcrError(
                        f"Task18后端{backend}未得到两个有效商品；记录={run_dir}"
                    )
                print("Task18模型原始输出：", flush=True)
                print(str(response.get("qwen_raw", response)), flush=True)
                print("Task18程序白名单校验结果：", flush=True)
                print(json.dumps(response.get("result", []), ensure_ascii=False, indent=2), flush=True)
                (run_dir / "all_ocr_text.json").write_text(
                    json.dumps(all_ocr_frames, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                (run_dir / "qwen_raw.txt").write_text(
                    str(response.get("qwen_raw", "")) + "\n", encoding="utf-8"
                )
                (run_dir / "final_result.json").write_text(
                    json.dumps(response, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                product_ids = two_product_ids(response, exclusive_groups)
            except (OSError, ValueError, ReceiptOcrError) as exc:
                if self.args.execute:
                    raise
                fallback = tuple(str(value) for value in default_product_ids)
                if len(fallback) != 2 or fallback[0] == fallback[1]:
                    raise
                product_ids = (fallback[0], fallback[1])
                print(f"[WARN] Task18 dry-run回退默认ID：{product_ids}；{exc}")
            finally:
                if manual_exposure_active:
                    self._restore_ocr_auto_exposure(config)
                if moved:
                    graph = self._require_graph()
                    previous_speed = graph.linear_speed
                    try:
                        graph.linear_speed = speed_mps
                        print(
                            "Task18五点OCR结束，先恢复到OCR相对移动起点；"
                            "随后流程将明确导航到prepare_ocr…",
                            flush=True,
                        )
                        graph.recoverState()
                    finally:
                        graph.linear_speed = previous_speed

        products: list[Product] = []
        for product_id in product_ids:
            product = resolve_product(product_id)
            products.append(product)
        print(
            "Task18 OCR选择两个商品："
            + "，".join(f"{item.product_id}={item.name}" for item in products),
            flush=True,
        )
        return products[0], products[1]

    def _load_grasp_pipeline(self) -> Any:
        # navigation/agent 已经在 sys.modules 中；追加 perception 路径即可让
        # 原 grasp_pipeline 的 ``from agent.perception`` 保持不变。
        import agent

        perception_package = str(PIPELINE_ROOT / "agent")
        if perception_package not in agent.__path__:
            agent.__path__.append(perception_package)
        for path in (PIPELINE_ROOT, BASE_USE_ROOT):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        import grasp_pipeline

        return grasp_pipeline

    def grasp(
        self,
        product_id: str,
        *,
        hand: str = "left",
        gripper_close_value: float = 0.7,
        arguments: Sequence[str] = (),
    ) -> None:
        command = grasp_pipeline_command(
            product_id,
            hand=hand,
            gripper_close_value=gripper_close_value,
            arguments=arguments,
        )
        print(f"抓取命令接口：{command_text(command)}", flush=True)
        if not self.args.execute:
            print("dry-run：跳过 RGB-D、YOLO、反投影及TCP局部-Z前向抓取")
            return

        shared_station = self._require_station()
        pipeline = self._load_grasp_pipeline()
        original_station = pipeline.RuleBasedStation
        original_argv = sys.argv[:]

        def borrowed_station(
            mode: str = "all",
            speed: float = 0.1,
            acceleration: float = 0.1,
            timeout: float = 60.0,
        ) -> _BorrowedStation:
            del mode
            return _BorrowedStation(
                shared_station,
                speed=speed,
                acceleration=acceleration,
                timeout=timeout,
            )

        try:
            pipeline.RuleBasedStation = borrowed_station
            sys.argv = [str(GRASP_SCRIPT), *command[2:]]
            try:
                return_code = pipeline.main()
            except SystemExit as exit_error:
                code = exit_error.code
                return_code = 0 if code is None else int(code)
            if return_code:
                # 与旧 subprocess.run(check=True) 一样把非零退出视为失败，
                # 保留 CalledProcessError 类型供原有上层捕获。
                raise subprocess.CalledProcessError(return_code, command)
        finally:
            pipeline.RuleBasedStation = original_station
            sys.argv = original_argv

    @staticmethod
    def _is_retryable_grasp_error(exc: BaseException) -> bool:
        """只对定位/规划不可达错误做一次底盘前进重试。"""

        if isinstance(exc, subprocess.CalledProcessError):
            # grasp_pipeline 返回2通常表示没有识别到目标，不属于不可达重试。
            return False
        if not isinstance(exc, RuntimeError):
            return False
        message = str(exc)
        markers = (
            "Cartesian Path",
            "无法到达",
            "不可达",
            "Z轴",
            "Z分量",
            "超过硬上限",
            "没有可规划路径",
            "规划失败",
            "执行失败",
        )
        return any(marker in message for marker in markers)

    def grasp_with_forward_retry(
        self,
        product_id: str,
        *,
        hand: str = "left",
        gripper_close_value: float = 0.7,
        arguments: Sequence[str] = (),
    ) -> bool:
        """目标已出现后，在受限矩形范围内换底盘位置重试抓取。"""

        if not self.args.execute:
            self.grasp(
                product_id,
                hand=hand,
                gripper_close_value=gripper_close_value,
                arguments=arguments,
            )
            return True
        direction = self._visual_forward_direction_map
        step_m = self._visual_forward_step_m
        config = self._visual_config
        anchor = self._visual_detection_anchor_map_pose
        if direction is None or step_m is None or config is None or anchor is None:
            raise RuntimeError("正式抓取缺少V7目标锚点或视觉搜索状态")
        graph = self._require_graph()
        target_record = self._visual_target_record
        origin_node = self._visual_approach_origin_node
        if target_record is None or origin_node is None:
            raise RuntimeError("V7局部搜索缺少商品记录或p点")

        p_pose = graph.getNodeMapPose(origin_node)
        g_pose = graph.getNodeMapPose(str(target_record["grasp_node"]))
        pg_dx = float(g_pose["x_m"]) - float(p_pose["x_m"])
        pg_dy = float(g_pose["y_m"]) - float(p_pose["y_m"])
        pg_distance = math.hypot(pg_dx, pg_dy)
        max_from_p = local_forward_limit_m(
            pg_distance,
            beyond_g_m=config.forward_beyond_g_m,
        )
        anchor_from_p = (
            (anchor["x_m"] - float(p_pose["x_m"])) * direction[0]
            + (anchor["y_m"] - float(p_pose["y_m"])) * direction[1]
        )
        tangent_x, tangent_y, lateral_lower, lateral_upper = self._lateral_limits(
            target_record, config
        )
        anchor_lateral_projection = (
            anchor["x_m"] * tangent_x + anchor["y_m"] * tangent_y
        )

        forward_offsets = [
            multiplier * step_m for multiplier in config.local_forward_multipliers
        ]
        # 倍率层用于逐步试探，但最后一层必须真的能够到达统一的g后边界。
        # 例如p→g=10cm、锚点在p后3cm、D=12cm时，单纯1.5D只能到
        # p后15cm；这里会把最后一层扩展到p后20cm，即g后10cm。
        boundary_offset_from_anchor = max(0.0, max_from_p - anchor_from_p)
        if forward_offsets and boundary_offset_from_anchor > forward_offsets[-1]:
            forward_offsets[-1] = boundary_offset_from_anchor

        candidate_offsets: list[tuple[float, float]] = [(0.0, 0.0)]
        for forward_offset in forward_offsets:
            for lateral in config.local_lateral_offsets_m:
                candidate_offsets.append((forward_offset, lateral))
        candidate_offsets = candidate_offsets[: config.local_grasp_max_attempts]
        print(
            "V7局部可达性搜索："
            f"锚点距p投影={anchor_from_p:.3f}m, p→g={pg_distance:.3f}m, "
            f"最深距p={max_from_p:.3f}m, "
            f"前向层={tuple(round(value, 3) for value in forward_offsets)}, "
            f"候选={len(candidate_offsets)}个",
            flush=True,
        )

        for attempt, (forward_offset, lateral_offset) in enumerate(
            candidate_offsets, 1
        ):
            target_forward_from_p = min(
                max_from_p,
                max(0.0, anchor_from_p + forward_offset),
            )
            actual_forward_offset = target_forward_from_p - anchor_from_p
            wanted_lateral_projection = anchor_lateral_projection + lateral_offset
            target_lateral_projection = max(
                lateral_lower,
                min(lateral_upper, wanted_lateral_projection),
            )
            actual_lateral_offset = (
                target_lateral_projection - anchor_lateral_projection
            )

            target_x = (
                anchor["x_m"]
                + actual_forward_offset * direction[0]
                + actual_lateral_offset * tangent_x
            )
            target_y = (
                anchor["y_m"]
                + actual_forward_offset * direction[1]
                + actual_lateral_offset * tangent_y
            )
            current = self._visual_current_map_pose()
            world_dx = target_x - current["x_m"]
            world_dy = target_y - current["y_m"]
            move_distance = math.hypot(world_dx, world_dy)
            if move_distance >= config.minimum_move_m:
                body_direction = math.atan2(world_dy, world_dx) - current["yaw_rad"]
                body_x = move_distance * math.cos(body_direction)
                body_y = move_distance * math.sin(body_direction)
                previous_speed = graph.linear_speed
                try:
                    graph.linear_speed = (
                        config.linear_speed_mps
                        if abs(world_dx * direction[0] + world_dy * direction[1])
                        >= abs(world_dx * tangent_x + world_dy * tangent_y)
                        else config.lateral_speed_mps
                    )
                    print(
                        f"局部候选{attempt}/{len(candidate_offsets)}移动："
                        f"前向={actual_forward_offset:+.3f}m, "
                        f"横向={actual_lateral_offset:+.3f}m, "
                        f"body_x={body_x:+.3f}m, body_y={body_y:+.3f}m",
                        flush=True,
                    )
                    graph.moveBy(body_x, body_y, 0.0)
                    self._visual_approach_recovery_pending = True
                    if config.settle_seconds:
                        time.sleep(config.settle_seconds)
                finally:
                    graph.linear_speed = previous_speed
            else:
                print(
                    f"局部候选{attempt}/{len(candidate_offsets)}：当前位置，"
                    f"前向={actual_forward_offset:+.3f}m, "
                    f"横向={actual_lateral_offset:+.3f}m",
                    flush=True,
                )

            try:
                self.grasp(
                    product_id,
                    hand=hand,
                    gripper_close_value=gripper_close_value,
                    arguments=arguments,
                )
                print(
                    f"正式抓取成功：局部候选{attempt}/{len(candidate_offsets)}",
                    flush=True,
                )
                return True
            except BaseException as exc:
                not_detected = (
                    isinstance(exc, subprocess.CalledProcessError)
                    and exc.returncode == 2
                )
                retryable_unreachable = self._is_retryable_grasp_error(exc)
                if not not_detected and not retryable_unreachable:
                    raise
                reason = "本位置未识别到目标" if not_detected else "规划/执行不可达"
                print(
                    f"[WARN] 局部候选{attempt}失败（{reason}），继续矩形搜索：{exc}",
                    file=sys.stderr,
                    flush=True,
                )

        print(
            f"[WARN] V7局部矩形范围内{len(candidate_offsets)}个候选均未抓取成功，"
            "恢复p点并跳过商品。",
            file=sys.stderr,
            flush=True,
        )
        return False

    @staticmethod
    def _step_value(step: Step, context: Mapping[str, Any]) -> Any:
        if step.source:
            source_value = context.get(step.source)
            if source_value not in (None, ""):
                return source_value
        if step.value != "":
            return step.value
        raise KeyError(f"步骤{step.kind}缺少上下文字段：{step.source}")

    def run_steps(
        self,
        steps: Sequence[Step],
        context: MutableMapping[str, Any] | None = None,
    ) -> MutableMapping[str, Any]:
        """按顺序逐个执行基础动作；失败立即原样抛出并停止。"""

        values: MutableMapping[str, Any] = context if context is not None else {}
        scene_nodes = set(self._require_graph().nodes)
        validate_steps(steps, scene_nodes=scene_nodes)
        validate_product_branch_bindings(steps, values)
        validate_bound_navigation_steps(steps, values, scene_nodes)
        for step in steps:
            # 条件不满足就不执行这一行；它仍清楚地保留在 TASK 定义中。
            if step.when and not bool(values.get(step.when, False)):
                continue
            self._step_index += 1
            print(
                f"\n========== STEP {self._step_index}: {step.kind} ==========",
                flush=True,
            )
            if step.kind in {"sleep", "wait"}:
                # wait/sleep 都允许从运行上下文读取，例如 TASK 使用命令行的
                # --scan-wait；字段不存在时仍回退到元组里明写的 seconds。
                seconds = (
                    float(values[step.source])
                    if step.source and step.source in values
                    else step.seconds
                )
                self.sleep(seconds)
            elif step.kind == "ocr":
                defaults = values.get("default_test_product_ids", ())
                if isinstance(defaults, (str, bytes)):
                    raise ValueError("default_test_product_ids必须是两个商品ID")
                search_config = values.get("ocr_search_config", {})
                if search_config is not None and not isinstance(search_config, Mapping):
                    raise ValueError("ocr_search_config必须是参数映射")
                products = self.read_receipt(
                    tuple(str(value) for value in defaults),
                    search_config=search_config,
                )
                values[step.value or "products"] = products
                bind_product_slots(values, products)
                # OCR 绑定商品后、执行任何货架动作前，先检查 f/p/g 动态点。
                validate_product_branch_bindings(steps, values)
                validate_bound_navigation_steps(steps, values, scene_nodes)
            elif step.kind == "navigate":
                self.navigate(str(self._step_value(step, values)))
            elif step.kind == "pose":
                self.pose(str(self._step_value(step, values)))
            elif step.kind == "json_pose":
                self.json_pose(str(self._step_value(step, values)))
            elif step.kind == "height":
                if step.number is None:
                    raise ValueError("height步骤缺少number")
                self.body_height(float(step.number))
            elif step.kind == "gripper":
                gripper_value = (
                    float(values[step.number_source])
                    if step.number_source
                    else step.number
                )
                self.gripper(step.value, step.hand, gripper_value)
            elif step.kind == "visual_approach":
                grasp_arguments = (
                    tuple(str(value) for value in values[step.arguments_source])
                    if step.arguments_source
                    else step.arguments
                )
                config_values = values.get(step.config_source, {})
                if config_values is not None and not isinstance(config_values, Mapping):
                    raise ValueError(f"{step.config_source}必须是视觉接近参数映射")
                boundary_value = values.get(step.target_source)
                if boundary_value in (None, ""):
                    raise KeyError(f"视觉接近缺少边界字段：{step.target_source}")
                values[step.result_source] = self.visual_approach(
                    str(self._step_value(step, values)),
                    boundary_node=str(boundary_value),
                    hand=step.hand,
                    config_values=config_values,
                    grasp_arguments=grasp_arguments,
                )
            elif step.kind == "recover_approach":
                config_key = step.config_source or "visual_approach_config"
                config_values = values.get(config_key, {})
                if config_values is not None and not isinstance(config_values, Mapping):
                    raise ValueError(f"{config_key}必须是参数映射")
                self.recover_visual_approach(config_values)
            elif step.kind == "grasp":
                close_value = (
                    float(values[step.number_source])
                    if step.number_source
                    else (
                        step.number
                        if step.number is not None
                        else float(values.get("gripper_close_value", 0.7))
                    )
                )
                grasp_arguments = (
                    tuple(str(value) for value in values[step.arguments_source])
                    if step.arguments_source
                    else step.arguments
                )
                grasp_succeeded = self.grasp_with_forward_retry(
                    str(self._step_value(step, values)),
                    hand=step.hand,
                    gripper_close_value=close_value,
                    arguments=grasp_arguments,
                )
                if step.result_source:
                    values[step.result_source] = grasp_succeeded
            elif step.kind == "ee_pose":
                values[step.value or "ee_pose"] = self.end_effector_pose()
            else:  # validate_steps 已拦截；保留未来修改时的防御性错误。
                raise RuntimeError(f"步骤尚未实现：{step.kind}")
        return values


def run_cli(
    task: Callable[[ShopRuntime], None],
    configured_tasks: Sequence[Sequence[Step]] = (),
    *,
    require_ocr: bool = True,
    default_scene: Path | None = None,
) -> int:
    """统一处理参数、检查、一个 Station 生命周期和原始异常输出。"""

    args = parse_args(DEFAULT_SCENE if default_scene is None else default_scene)
    # 打印用户最终选中的源场景，而不是convert_scene生成的临时运行文件。
    # Task15不再维护地图别名；默认地图和--scene显式路径都会在此完整显示。
    print(f"使用场景地图：{args.scene.expanduser().resolve()}", flush=True)
    if args.product_ids or args.skip_ocr:
        require_ocr = False
    try:
        errors, warnings = static_preflight(args.scan_node, args.scene)
        nodes: set[str] = set()
        if args.scene.expanduser().resolve().is_file():
            nodes = _scene_nodes(args.scene.expanduser().resolve())
        if args.product_ids:
            try:
                manual_products = tuple(
                    resolve_product(product_id, layer=args.layer)
                    for product_id in args.product_ids
                )
                for product in manual_products:
                    for node in (
                        product.level_prepare_node,
                        product.prepare_node,
                        product.node,
                    ):
                        if node not in nodes:
                            raise ValueError(
                                f"商品{product.product_id}第{product.level}层"
                                f"导航点不存在：{node}"
                            )
            except (KeyError, TypeError, ValueError) as exc:
                errors.append(f"手动商品位置无效：{exc}")
        for task_index, steps in enumerate(configured_tasks, 1):
            if any(step.kind == "height" for step in steps):
                if not TIENYI2_PRO_STATION_PATH.is_file():
                    errors.append(
                        f"TASK {task_index}身体高度接口不存在："
                        f"{TIENYI2_PRO_STATION_PATH}"
                    )
            try:
                validate_steps(steps, scene_nodes=nodes)
            except (OSError, KeyError, ValueError) as exc:
                errors.append(f"TASK {task_index}配置无效：{exc}")

        if args.check:
            for warning in warnings:
                print(f"[WARN] {warning}")
        if errors:
            raise RuntimeError("静态检查失败：\n- " + "\n- ".join(errors))

        if args.check:
            sample_ids = two_product_ids(read_json(DEFAULT_SAMPLE_RESPONSE))
            for product_id in sample_ids:
                resolve_product(product_id)
            print(
                f"[OK] 商品层级/货架、f/p/g默认点规则、OCR双结果、导航和"
                f"{len(configured_tasks)}组基础Step配置正常"
            )
            return 0

        with ShopRuntime(args, require_ocr=require_ocr) as robot:
            task(robot)
        print("\n顺序任务执行完成。")
        return 0
    except KeyboardInterrupt:
        print("\n任务被操作员中断。", file=sys.stderr)
        return 130
    except (
        OcrApiError,
        ReceiptOcrError,
        NavigationGraphError,
        OSError,
        KeyError,
        ValueError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"\n任务失败，已停止后续动作：{exc}", file=sys.stderr)
        return 1



