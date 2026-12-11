#!/usr/bin/env python3
"""商超流程 V18：货架平行五点OCR搜寻，并按官方商品名校正Qwen ID。

阅读顺序：
1. ``现场调参区``：所有常改参数集中在一起；
2. ``各层位姿表``：只描述进入货架后的机械臂动作；
3. ``单件商品流程``：进入、搜索抓取、退出、放货四段；
4. ``总流程``：启动、OCR、商品1、商品2、回起点。

底层导航、OCR、视觉检测和抓取算法都在 :mod:`shop_runtime_18`，本文件不
重复实现这些原子动作。调整流程时优先修改下方的 Step 组合，避免去 Runtime
中寻找业务顺序。
"""

from __future__ import annotations

import os
from typing import MutableMapping, Sequence

from shop_runtime_18 import (
    Product,
    SHOP_SCENE_DIR,
    ShopRuntime,
    Step,
    bind_product_slots,
    configured_right_hand_product_ids,
    product_grasp_profile,
    product_level_index,
    resolve_product,
    run_cli,
    validate_right_grasp_strategies,
)


# ============================================================================
# 现场调参区
# ============================================================================

# 默认不指定商品，由OCR读取；如需把某个商品固化为调试默认值，可填入1～2个ID。
# 正常现场测试建议保持空元组，并使用命令行 --product-id。
MANUAL_PRODUCT_IDS: tuple[str, ...] = ()

# dry-run OCR无有效返回时使用的两个测试ID；实机OCR失败不会使用它们。
DEFAULT_TEST_PRODUCT_IDS: tuple[str, str] = ("75", "76")

# Task18默认地图。临时测试其他地图请使用 --scene /完整路径/地图.json。
TASK7_SCENE = SHOP_SCENE_DIR / "scene_shop_game_815_centerline_12.json"

# OCR与放置可以位于同一物理坐标，但使用不同节点名和不同朝向，避免流程混用。
OCR_PREPARE_NODE = "prepare_ocr"
OCR_POINT_NODE = "ocr"
PUT_PREPARE_NODE = "prepare_put"
PUT_POINT_NODE = "put"

# 商品左右手、右手横竖、夹爪闭合值和TCP偏移全部在同目录
# shop_grasp_config.json由Task13/14/15共同维护；Task15不再复制版本化配置。
RIGHT_HAND_PRODUCT_IDS: frozenset[str] = configured_right_hand_product_ids()

# 第一、二层进入抓取位姿前的下蹲高度，单位m；退出时会恢复到STAND_HEIGHT。
CROUCH_HEIGHT = 0.52

# 第三层进入/退出抓取位姿时使用的过渡高度，单位m。
THIRD_LEVEL_TRANSITION_HEIGHT = 0.60

# 第一、二层抓取结束后的站立高度，单位m。
STAND_HEIGHT = 0.88

# OCR五点搜寻：先在ocr中心拍照，再走正方形四角。
# 正方形边平行于场景中多货架p点平均连线，底盘朝向保持ocr节点yaw不变。
# 不再读取或依赖地图中的ocr1～ocr4及其连边。
# 边长单位m，中心到每条边的距离为边长的一半。
OCR_SEARCH_SQUARE_SIDE_M = 0.10

# 每个点到达后先稳定0.5秒，再固定采集3张静止图片。
OCR_SEARCH_SPEED_MPS = 0.04
OCR_SEARCH_SETTLE_SECONDS = 0.50
OCR_FRAMES_PER_POINT = 3

# 相邻五点移动过程中每隔0.5秒另外保存一张，并一并送入PP-OCR候选处理。
OCR_MOVE_CAPTURE_INTERVAL_SECONDS = 0.50

# Task18路径复检：某一段累计至少这么多帧出现商品相关文字（不含谢谢惠顾等噪声）
# 时，退回上一点并沿相同路径再走一次。
OCR_PATH_RECHECK_ENABLED = True
OCR_PATH_RECHECK_MIN_TEXT_FRAMES = 3

# 重走到当前点后，除沿途每0.5秒采图外，再稳定并采集这些静止图片。
# 两次Qwen返回的两个商品ID一致（忽略顺序）时，提前结束五点搜索。
OCR_PATH_RECHECK_FRAMES_AT_POINT = 3

# 只有商品名完整度达到该分数才把代表图交给Qwen；票头/谢谢惠顾等噪声不提交。
# PP-OCR每帧仍会识别并落盘，只是不再“有字就上传”。
OCR_QWEN_MIN_PRODUCT_SCORE = 1.0

# 最终聚合时，未经OCR文字落地的Qwen猜测至少要这么多位置同意才采纳。
# 已被PP-OCR近义词直接命中的ID不受此限制，一票即可。
# 两个商品都已被小票文字落地时跳过路径复检，避免宽行把REC Engine拉崩。
OCR_MIN_FAMILY_VOTES = 2

# 到点静止采集帧率；3张约在0.3秒内完成。
OCR_CAPTURE_FPS = 10.0

# 左手腕D405画面相对小票文字逆时针约90°。采图时默认顺时针转90°再落盘识别。
OCR_IMAGE_ROTATE_CW_DEG = 90

# 跨帧商品候选门槛：至少命中2帧，且最佳白名单匹配置信度不低于0.60。
OCR_MIN_FRAME_HITS = 2
OCR_MIN_MATCH_CONFIDENCE = 0.60

# 唯一候选可在略低于固定阈值时被接受，但必须明显领先第二候选。
# 例如“冰淇淋/冰激凌、万便面/方便面”可依靠字符容错成为唯一强候选；
# 多个脉动口味分数接近时仍会被拒绝。
OCR_UNIQUE_MATCH_MIN_CONFIDENCE = 0.52
OCR_UNIQUE_MATCH_MIN_MARGIN = 0.06

# 小票只识别到品牌、没有口味时，也必须选择该品牌中最高置信度的稳定代表。
# 只有原始OCR置信度达到此值才启用；同分时按商品ID从小到大选择。
OCR_AMBIGUOUS_FALLBACK_MIN_OCR_CONFIDENCE = 0.85

# 同一系列的不同口味不会同时出现在一张小票中。OCR九点投票时先按系列合并，
# 最终只允许每个系列占一个结果槽位，再在系列内选择票数最高的具体口味。
# 新增商品口味时只需在这里维护ID，不需要修改Runtime或Qwen代码。
OCR_MUTUALLY_EXCLUSIVE_PRODUCT_GROUPS: tuple[tuple[str, ...], ...] = (
    ("8", "9", "10"),             # 妙芙
    ("11", "12", "13"),           # 薯愿
    ("14", "15", "16"),           # 品客
    ("17", "18", "19", "20"),     # 奥利奥
    ("21", "22", "23", "24", "25"),  # 乐事薯片
    ("27", "35"),                  # 好友趣
    ("29", "30"),                  # 百醇
    ("39", "40"),                  # 草原红太阳烧烤料
    ("41", "42"),                  # 草原红太阳烧烤酱
    ("46", "47"),                  # 合味道
    ("51", "52", "53"),           # 康师傅方便面
    ("78", "79", "80", "81", "88"),  # 外星人电解质水
    ("84", "85", "86", "87"),     # 脉动
    ("90", "91", "92"),           # 舒肤佳香皂
    ("95", "96", "97"),           # 舒克牙膏
    ("99", "100", "101", "105"), # Dove沐浴泡泡
)

# 每次OCR任务的图片、模型原文、识别结果和错误均保存在此目录下的时间戳子目录。
OCR_RESULT_ROOT = "~/OCR_result"

# 继承现场Task12：小票OCR使用左手腕D405；图像topic与相机参数节点分开配置。
# 如现场topic变化，可直接修改这里，也可用--ocr-camera-topic临时覆盖。
OCR_CAMERA_TOPIC = "/realcam_left_hand/realcam_left_hand/color/image_rect_raw"

# False：完全不改相机曝光参数，保留D405当前自动曝光/现场状态。
# True：关闭自动曝光 -> 设置曝光/增益 -> 丢弃稳定帧 -> OCR -> 恢复自动曝光。
OCR_USE_MANUAL_EXPOSURE = True
OCR_CAMERA_PARAMETER_NODE = "/realcam_left_hand/realcam_left_hand"
OCR_CAMERA_AUTO_EXPOSURE_PARAMETER = "depth_module.enable_auto_exposure"
OCR_CAMERA_EXPOSURE_PARAMETER = "depth_module.exposure"
OCR_CAMERA_GAIN_PARAMETER = "depth_module.gain"
OCR_MANUAL_EXPOSURE = 100000
OCR_MANUAL_GAIN = 16

# 切换曝光后先采集并丢弃8帧，让传感器参数和画面亮度稳定；图片保留用于排查。
OCR_EXPOSURE_WARMUP_FRAMES = 4
OCR_EXPOSURE_WARMUP_FPS = 10.0

# ============================================================================
# 商品搜索策略集中调参区
# ============================================================================

# D：第一阶段寻找商品的单次前进步长，单位m。
# 错ID横移仍按两个商品g点差逐步移动；无ID时先前进D，再左右试探。
VISUAL_APPROACH_STEP_M = 0.17

# 从p点朝g点执行视觉前向搜索时的底盘线速度，单位m/s。
VISUAL_APPROACH_SPEED_MPS = 0.04

# 识别到错误商品ID后，沿货架平行方向横移搜索时的底盘线速度，单位m/s。
VISUAL_LATERAL_SPEED_MPS = 0.04

# 搜索结束、失败或抓取完成后，底盘恢复到最初p点实测位置的速度，单位m/s。
VISUAL_RECOVERY_SPEED_MPS = 0.05

# 底盘视觉搜索阶段的YOLO最低置信度；与正式抓取阶段的阈值相互独立。
# 0.025表示置信度达到2.5%即可作为搜索阶段的有效识别结果。
VISUAL_APPROACH_YOLO_CONFIDENCE = 0.020

# 每次前向或横向移动后连续采集多少帧做识别。
# 数值越大通常越稳定，但每个检查点等待时间也越长。
VISUAL_APPROACH_FRAMES_PER_CHECK = 10

# 第一阶段商品搜索可调轮数。次数耗尽仍未找到就恢复p点并跳过该商品。
VISUAL_SEARCH_ROUNDS = 3

# 每轮内部搜索仍未找到商品时，整轮沿p→g方向继续前进的距离，单位m。
# 该值独立于上面的D；默认每轮整体前进10cm，并受g点边界保护。
VISUAL_SEARCH_ROUND_FORWARD_M = 0.11

# 第一阶段无ID/错ID后的横向试探距离。
VISUAL_LATERAL_PROBE_M = 0.10

# 第二阶段：已识别目标但抓取不可达时，以第一次识别位置为矩形搜索锚点。
# 前向层基础值依次为0.5D、1.0D、1.5D；每层横向尝试中心、±5cm、±10cm。
# 如果1.5D仍到不了下方配置的g后边界，最后一层会自动扩展到该边界。
LOCAL_FORWARD_STEP_MULTIPLIERS: tuple[float, ...] = (0.5, 1.0, 1.5)
LOCAL_LATERAL_OFFSETS_M: tuple[float, ...] = (0.0, 0.05, -0.05, 0.10, -0.10)

# 第二阶段最多调用正式抓取的次数，包含锚点的首次抓取。
# 默认16 = 锚点1次 + 3个前向层×5个横向位置。
LOCAL_GRASP_MAX_ATTEMPTS = 16

# 横向硬边界：每个货架最外侧prepare2再向外10cm。
# 仍会与同层商品g点范围共同计算，不允许越过地图边缘侧硬边界。
SHELF_OUTER_PREPARE2_MARGIN_M = 0.15

# 第一、第二阶段统一使用的“越过g点”距离，单位m。
# 默认10cm；现场需要更深时可调大，例如0.15表示最多越过g点15cm。
# 为保证所有商品至少有10cm越界搜索空间，静态检查不允许小于0.10。
LOCAL_FORWARD_BEYOND_G_M = 0.35

# 每次底盘微步完成后，开始拍照识别前的稳定等待时间，单位秒。
VISUAL_APPROACH_SETTLE_SECONDS = 0.08

# Task15允许发送的最小底盘微步，单位m。
# 该值不能小于导航底层接口本身允许的最小平移距离。
CHASSIS_MINIMUM_MOVE_M = 0.04

# 正式grasp_pipeline允许机械臂沿TCP物理正前方接近的硬上限，单位m。
# Task15会通过--max-forward-distance-m显式传入；修改pipeline里的parser默认值
# 不会覆盖这里。当前1.0表示最多允许1m，但仍受机械臂规划和碰撞检查约束。
GRASP_MAX_FORWARD_DISTANCE_M = 1.0

# 视觉阶段相对机械臂硬上限预留的停车余量，单位m。
# 视觉停车阈值=GRASP_MAX_FORWARD_DISTANCE_M-VISUAL_APPROACH_STOP_MARGIN_M。
VISUAL_APPROACH_STOP_MARGIN_M = 0.02

# 自动计算的视觉停车前向阈值，单位m；通常不要直接修改此表达式。
VISUAL_APPROACH_STOP_FORWARD_M = (
    GRASP_MAX_FORWARD_DISTANCE_M - VISUAL_APPROACH_STOP_MARGIN_M
)

# 正式抓取期望TCP相对物体保留的前向距离，单位m。
# 此值通过--forward-offset-m传入；右手还可在Runtime7中按横/竖或商品ID覆盖。
GRASP_FORWARD_OFFSET_M = 0.175

# 正式grasp_pipeline重新识别目标时使用的YOLO最低置信度。
# 它与上面的VISUAL_APPROACH_YOLO_CONFIDENCE不是同一个阶段。
GRASP_YOLO_CONFIDENCE = 0.01

# 正式MoveIt Cartesian Path允许的单段最大长度，单位m。
# 通过--max-cartesian-segment-m传给grasp_pipeline；不是底盘移动步长。
GRASP_MAX_CARTESIAN_SEGMENT_M = 0.08

# Runtime7读取的视觉搜索配置。上面是现场调参入口，这里只负责字段映射，
# 一般不要在字典中直接写第二套数字，避免参数来源不一致。
VISUAL_APPROACH_CONFIG: dict[str, object] = {
    "step_m": VISUAL_APPROACH_STEP_M,
    "linear_speed_mps": VISUAL_APPROACH_SPEED_MPS,
    "lateral_speed_mps": VISUAL_LATERAL_SPEED_MPS,
    "lateral_settle_seconds": VISUAL_APPROACH_SETTLE_SECONDS,
    "recovery_speed_mps": VISUAL_RECOVERY_SPEED_MPS,
    "yolo_confidence": VISUAL_APPROACH_YOLO_CONFIDENCE,
    "frames_per_check": VISUAL_APPROACH_FRAMES_PER_CHECK,
    "search_rounds": VISUAL_SEARCH_ROUNDS,
    "search_round_forward_m": VISUAL_SEARCH_ROUND_FORWARD_M,
    "lateral_probe_m": VISUAL_LATERAL_PROBE_M,
    "settle_seconds": VISUAL_APPROACH_SETTLE_SECONDS,
    "stop_forward_distance_m": VISUAL_APPROACH_STOP_FORWARD_M,
    "minimum_move_m": CHASSIS_MINIMUM_MOVE_M,
    "local_forward_multipliers": LOCAL_FORWARD_STEP_MULTIPLIERS,
    "local_lateral_offsets_m": LOCAL_LATERAL_OFFSETS_M,
    "local_grasp_max_attempts": LOCAL_GRASP_MAX_ATTEMPTS,
    "outer_prepare2_margin_m": SHELF_OUTER_PREPARE2_MARGIN_M,
    "forward_beyond_g_m": LOCAL_FORWARD_BEYOND_G_M,
}

# 预留的按货架独立覆盖接口。目前四个货架都复制同一套配置。
# 如以后某个货架需要不同D或速度，只修改对应项，例如：
# VISUAL_APPROACH_CONFIG_BY_SHELF[4]["step_m"] = 0.08
VISUAL_APPROACH_CONFIG_BY_SHELF: dict[int, dict[str, object]] = {
    1: dict(VISUAL_APPROACH_CONFIG),
    2: dict(VISUAL_APPROACH_CONFIG),
    3: dict(VISUAL_APPROACH_CONFIG),
    4: dict(VISUAL_APPROACH_CONFIG),
}

# 正式抓取命令参数。Runtime7会合并同名选项，保证每个--flag只出现一次。
# 参数含义依次为：正式识别阈值、Cartesian单段上限、TCP前向硬上限、TCP保留距离。
YOLO_OUTPUT_ROOT = "/home/robot/yolo_out"
DEFAULT_GRASP_ARGUMENTS: tuple[str, ...] = (
    "--yolo-confidence",
    str(GRASP_YOLO_CONFIDENCE),
    "--max-cartesian-segment-m",
    str(GRASP_MAX_CARTESIAN_SEGMENT_M),
    "--max-forward-distance-m",
    str(GRASP_MAX_FORWARD_DISTANCE_M),
    "--forward-offset-m",
    str(GRASP_FORWARD_OFFSET_M),
    "--output-dir",
    YOLO_OUTPUT_ROOT,
)


# ============================================================================
# 各层位姿表
# ============================================================================

POSE_ROOT = "grasp/rule_based/poses/shop"
READY_POSE = f"{POSE_ROOT}/商超_预备位姿13.json"
OCR_POSE = f"{POSE_ROOT}/商超_OCR18NEW.json"
PUT_POSE = f"{POSE_ROOT}/put_new.json"
PUT_DOWN_POSE = f"{POSE_ROOT}/put_pose.json"
LOW_LEVEL_READY_POSE = f"{POSE_ROOT}/商超_一二层预备_收手直腿.json"
THIRD_LEVEL_TRANSITION_POSE = f"{POSE_ROOT}/商超_第三层_左手正身1.json"

# 每个元组按“进入抓取状态”的先后顺序排列；退出时由代码自动倒序执行。
# 第三层“左手正身1”已由显式height=0.60替换。
# 第三层左手正身2和第四层左手正身2目前各执行两次，这是旧流程原有行为，
# 此次只整理结构，不删除重复动作。
LEVEL_POSE_OPTIONS: dict[int, dict[str, tuple[str, ...]]] = {
    1: {
        "left": (
            f"{POSE_ROOT}/商超一层最后准备位姿.json",
            f"{POSE_ROOT}/商超_第一层_左手正身new.json",
        ),
        "right": (
            f"{POSE_ROOT}/商超一层最后准备位姿.json",
            f"{POSE_ROOT}/商超_第一层_右手横new13.json",
        ),
    },
    2: {
        "left": (
            f"{POSE_ROOT}/商超_第二层_左手正身1.json",
            f"{POSE_ROOT}/商超_第二层_左手正身2new14.json",
        ),
        "right_vertical": (
            f"{POSE_ROOT}/商超_第二层_左手正身1.json",
            f"{POSE_ROOT}/商超_第二层_右手竖.json",
        ),
        "right_horizontal": (
            f"{POSE_ROOT}/商超_第二层_左手正身1.json",
            f"{POSE_ROOT}/商超_第二层_右手横new.json",
        ),
    },
    3: {
        "left": (
            # f"{POSE_ROOT}/商超_第三层_左手正身1.json",  # 已由height=0.60替代
            f"{POSE_ROOT}/商超_第三层_左手正身2new14.json",
        ),
        "right_vertical": (f"{POSE_ROOT}/商超_第三层_右手竖.json",),
        "right_horizontal": (f"{POSE_ROOT}/商超_第三层_右手横_new14.json",),
    },
    4: {
        "left": (
            f"{POSE_ROOT}/商超_第四五层_左手正身1.json",
            f"{POSE_ROOT}/商超_第四层_左手正身new.json",
        ),
        "right": (
            f"{POSE_ROOT}/商超_第四五层_左手正身1.json",
            f"{POSE_ROOT}/商超_第四层_右手正身new14.json",
        ),
    },
    5: {
        "left": (
            f"{POSE_ROOT}/商超_第四五层_左手正身1.json",
            f"{POSE_ROOT}/商超_第五层_左手正身new.json",
        ),
        "right": (
            f"{POSE_ROOT}/商超_第四五层_左手正身1.json",
            f"{POSE_ROOT}/商超_第五层_右手new.json",
        ),
    },
}


def validate_configuration() -> None:
    # D、最小步长和补偿倍率是现场调参项，这里不把它们锁死为某个实验值。
    if not 0.0 < VISUAL_APPROACH_SPEED_MPS <= 1.0:
        raise RuntimeError("VISUAL_APPROACH_SPEED_MPS必须在(0,1]范围内")
    if not 0.0 < VISUAL_RECOVERY_SPEED_MPS <= 1.0:
        raise RuntimeError("VISUAL_RECOVERY_SPEED_MPS必须在(0,1]范围内")
    if not 0.0 <= VISUAL_APPROACH_YOLO_CONFIDENCE <= 1.0:
        raise RuntimeError("VISUAL_APPROACH_YOLO_CONFIDENCE必须在[0,1]范围内")
    if not LOCAL_FORWARD_STEP_MULTIPLIERS or any(
        value <= 0.0 for value in LOCAL_FORWARD_STEP_MULTIPLIERS
    ):
        raise RuntimeError("LOCAL_FORWARD_STEP_MULTIPLIERS必须全部大于0")
    if not LOCAL_LATERAL_OFFSETS_M or LOCAL_LATERAL_OFFSETS_M[0] != 0.0:
        raise RuntimeError("LOCAL_LATERAL_OFFSETS_M必须从0开始")
    if LOCAL_GRASP_MAX_ATTEMPTS < 1:
        raise RuntimeError("LOCAL_GRASP_MAX_ATTEMPTS必须至少为1")
    if SHELF_OUTER_PREPARE2_MARGIN_M < 0.0:
        raise RuntimeError("SHELF_OUTER_PREPARE2_MARGIN_M不能为负数")
    if LOCAL_FORWARD_BEYOND_G_M < 0.10:
        raise RuntimeError("LOCAL_FORWARD_BEYOND_G_M不能小于0.10m")
    if VISUAL_APPROACH_FRAMES_PER_CHECK < 1:
        raise RuntimeError("VISUAL_APPROACH_FRAMES_PER_CHECK必须至少为1")
    if VISUAL_APPROACH_SETTLE_SECONDS < 0.0:
        raise RuntimeError("VISUAL_APPROACH_SETTLE_SECONDS不能为负数")
    if OCR_FRAMES_PER_POINT < 1:
        raise RuntimeError("OCR_FRAMES_PER_POINT必须至少为1")
    if OCR_MOVE_CAPTURE_INTERVAL_SECONDS <= 0.0:
        raise RuntimeError("OCR_MOVE_CAPTURE_INTERVAL_SECONDS必须大于0秒")
    if OCR_IMAGE_ROTATE_CW_DEG % 90 != 0:
        raise RuntimeError("OCR_IMAGE_ROTATE_CW_DEG必须是90的倍数")
    if GRASP_MAX_FORWARD_DISTANCE_M <= 0.0:
        raise RuntimeError("GRASP_MAX_FORWARD_DISTANCE_M必须大于0")
    if not 0.0 <= VISUAL_APPROACH_STOP_MARGIN_M < GRASP_MAX_FORWARD_DISTANCE_M:
        raise RuntimeError("视觉停车余量必须小于抓取前向硬上限")
    for product_id in sorted(RIGHT_HAND_PRODUCT_IDS):
        try:
            resolve_product(product_id)
        except KeyError as exc:
            raise RuntimeError(f"右手商品ID不存在：{product_id}") from exc
    validate_right_grasp_strategies(RIGHT_HAND_PRODUCT_IDS)
    if THIRD_LEVEL_TRANSITION_POSE in {
        pose
        for options in LEVEL_POSE_OPTIONS.values()
        for poses in options.values()
        for pose in poses
    }:
        raise RuntimeError("第三层左手正身1仍被Task15位姿分支引用")


validate_configuration()


def _append_skip_lift(arguments: Sequence[object]) -> tuple[str, ...]:
    values = tuple(str(value) for value in arguments)
    return values if "--skip-lift" in values else (*values, "--skip-lift")


def build_product_overrides() -> dict[str, dict[str, object]]:
    overrides: dict[str, dict[str, object]] = {}
    for product_id in product_level_index():
        profile = product_grasp_profile(product_id)
        overrides[product_id] = {
            "gripper_close_value": float(profile["gripper_close_value"]),
            "grasp_arguments": (
                "--forward-offset-m",
                str(profile["forward_offset_m"]),
            ),
        }
    for product_id, level in product_level_index().items():
        if level != 1:
            continue
        config = overrides.setdefault(product_id, {})
        config["grasp_arguments"] = _append_skip_lift(
            config.get("grasp_arguments", ())
        )
    return overrides


PRODUCT_OVERRIDES = build_product_overrides()


def apply_selected_layer_grasp_options(
    context: MutableMapping[str, object],
    products: Sequence[Product],
) -> None:
    for slot, product in enumerate(products, 1):
        if product.level != 1:
            continue
        key = f"product_{slot}_grasp_arguments"
        context[key] = _append_skip_lift(context.get(key, ()))


# ============================================================================
# 单件商品流程构建
# ============================================================================

def _level_pose_steps(
    level: int,
    poses: tuple[str, ...],
    condition: str,
) -> tuple[tuple[Step, ...], tuple[Step, ...]]:
    """生成进入/退出该层位姿的步骤，返回顺序就是实际执行顺序。"""

    if level in {1, 2}:
        enter_steps = (
            Step("json_pose", LOW_LEVEL_READY_POSE, when=condition),
            Step("height", number=CROUCH_HEIGHT, when=condition),
            *(Step("json_pose", pose, when=condition) for pose in poses),
        )
        leave_steps = (
            *(Step("json_pose", pose, when=condition) for pose in reversed(poses)),
            Step("height", number=STAND_HEIGHT, when=condition),
            Step("json_pose", LOW_LEVEL_READY_POSE, when=condition),
        )
    elif level == 3:
        enter_steps = (
            Step("height", number=THIRD_LEVEL_TRANSITION_HEIGHT, when=condition),
            *(Step("json_pose", pose, when=condition) for pose in poses),
        )
        leave_steps = (
            *(Step("json_pose", pose, when=condition) for pose in reversed(poses)),
            Step("height", number=THIRD_LEVEL_TRANSITION_HEIGHT, when=condition),
        )
    else:
        enter_steps = tuple(
            Step("json_pose", pose, when=condition) for pose in poses
        )
        leave_steps = tuple(
            Step("json_pose", pose, when=condition) for pose in reversed(poses)
        )
    return enter_steps, leave_steps


def _product_branch_steps(
    slot: int,
    level: int,
    variant: str,
    poses: tuple[str, ...],
    *,
    release_in_place: bool = False,
) -> tuple[Step, ...]:
    """生成一个商品槽位在某层/某手型下的完整线性流程。

    运行时只有与商品实际层级、左右手策略匹配的 ``condition`` 为真；其他
    分支不会执行。这里仍生成全部分支，以保持原有校验和执行机制不变。
    """

    prefix = f"product_{slot}"
    condition = f"{prefix}_level_{level}_{variant}"
    detected_condition = f"{condition}_detected"
    hand = "right" if variant.startswith("right") else "left"
    enter_steps, leave_steps = _level_pose_steps(level, poses, condition)

    # A. 进入货架：先到货架入口，完成该层位姿，再到商品p点。
    enter_shelf = (
        Step("navigate", source=f"{prefix}_level_prepare_node", when=condition),
        *enter_steps,
        Step("navigate", source=f"{prefix}_prepare_node", when=condition),
    )

    # B. 视觉与抓取：visual_approach写入detected_condition；正式抓取失败也会
    # 把它改回False，因此只有最终抓取成功才会执行等待和后面的放货步骤。
    search_and_grasp = (
        Step(
            "visual_approach",
            source=f"{prefix}_id",
            target_source=f"{prefix}_node",
            hand=hand,
            when=condition,
            arguments_source=f"{prefix}_grasp_arguments",
            config_source=f"{prefix}_visual_approach_config",
            result_source=detected_condition,
        ),
        Step(
            "grasp",
            source=f"{prefix}_id",
            hand=hand,
            when=detected_condition,
            number_source=f"{prefix}_gripper_close_value",
            arguments_source=f"{prefix}_grasp_arguments",
            result_source=detected_condition,
        ),
        Step("wait", seconds=3.0, when=detected_condition),
    )

    # 顺序抓取测试专用：抓取成功后就在货架前当前位置松爪。
    release_at_grasp_position = (
        (Step("gripper", "open", hand=hand, when=detected_condition),)
        if release_in_place
        else ()
    )

    # C. 退出货架：无论成功失败，都先恢复p点，再到fN_prepare收回手臂。
    exit_shelf = (
        Step(
            "recover_approach",
            when=condition,
            config_source=f"{prefix}_visual_approach_config",
        ),
        Step("navigate", source=f"{prefix}_level_prepare_node", when=condition),
        *leave_steps,
        Step("json_pose", READY_POSE, when=condition),
    )

    # D. 成功放货：只有最终抓取成功才进入独立PUT支路。
    # 先用put_new走到放置点put，到位后再切到put_pose，然后松开本次夹爪。
    place_if_successful = (
        ()
        if release_in_place
        else (
            Step("navigate", PUT_PREPARE_NODE, when=detected_condition),
            Step("json_pose", PUT_POSE, when=detected_condition),
            Step("navigate", PUT_POINT_NODE, when=detected_condition),
            Step("json_pose", PUT_DOWN_POSE, when=detected_condition),
            Step("gripper", "open", hand=hand, when=detected_condition),
        )
    )

    return (
        *enter_shelf,
        *search_and_grasp,
        *release_at_grasp_position,
        *exit_shelf,
        *place_if_successful,
    )


def _product_steps(
    slot: int,
    *,
    release_in_place: bool = False,
) -> tuple[Step, ...]:
    """按层级和手型生成一个商品槽位的全部条件分支。"""

    return tuple(
        step
        for level, options in LEVEL_POSE_OPTIONS.items()
        for variant, poses in options.items()
        for step in _product_branch_steps(
            slot,
            level,
            variant,
            poses,
            release_in_place=release_in_place,
        )
    )


# 兼容已有测试或现场辅助脚本使用的旧私有函数名；实现只保留一份。
_branch_steps = _product_branch_steps


# ============================================================================
# 总流程：按实际运行顺序从上到下阅读
# ============================================================================

STARTUP_FLOW: tuple[Step, ...] = (
    Step("json_pose", READY_POSE),
    Step("gripper", "open", hand="both"),
    Step("wait", seconds=1.0),
)

OCR_FLOW: tuple[Step, ...] = (
    Step("navigate", OCR_PREPARE_NODE, when="use_ocr"),
    Step("json_pose", OCR_POSE, when="use_ocr"),
    Step("navigate", OCR_POINT_NODE, when="use_ocr"),
    Step("ocr", "products", when="use_ocr"),
    # 巡视完成后必须明确回到prepare_ocr，随后才允许切回起始预备位姿。
    Step("navigate", OCR_PREPARE_NODE, when="use_ocr"),
    Step("json_pose", READY_POSE, when="use_ocr"),
)

PRODUCT_1_FLOW = _product_steps(1)
PRODUCT_2_FLOW = _product_steps(2)
PRODUCT_1_RELEASE_IN_PLACE_FLOW = _product_steps(1, release_in_place=True)

FINISH_FLOW: tuple[Step, ...] = (
    Step("navigate", "start_point"),
)

# 实际顺序：启动 → 可选OCR → 商品1完整流程 → 商品2完整流程 → 回起点。
TASK: tuple[Step, ...] = (
    *STARTUP_FLOW,
    *OCR_FLOW,
    *PRODUCT_1_FLOW,
    *PRODUCT_2_FLOW,
    *FINISH_FLOW,
)

# 只供shop_sequence_grasp_test.py启用：单商品导航、抓取、原地松爪，随后退回
# p点并在fN_prepare收回手臂；不进入放货区，也不导航回start_point。
SEQUENCE_GRASP_TEST_TASK: tuple[Step, ...] = (
    *STARTUP_FLOW,
    *PRODUCT_1_RELEASE_IN_PLACE_FLOW,
)


def task(robot: ShopRuntime) -> None:
    manual_product_ids = tuple(robot.args.product_ids) or MANUAL_PRODUCT_IDS
    sequence_test_mode = os.getenv("SHOP_SEQUENCE_GRASP_RELEASE_IN_PLACE") == "1"
    if sequence_test_mode and len(manual_product_ids) != 1:
        raise ValueError("顺序原地松爪测试每个子进程必须且只能指定1个商品ID")
    if not manual_product_ids and not robot.args.skip_ocr:
        print(f"OCR相机topic：{robot.args.ocr_camera_topic}", flush=True)
    context: dict[str, object] = {
        "use_ocr": not bool(manual_product_ids) and not robot.args.skip_ocr,
        "scan_node": robot.args.scan_node,
        "ocr_search_config": {
            "square_side_m": OCR_SEARCH_SQUARE_SIDE_M,
            "speed_mps": OCR_SEARCH_SPEED_MPS,
            "settle_seconds": OCR_SEARCH_SETTLE_SECONDS,
            "result_root": OCR_RESULT_ROOT,
            "capture_fps": OCR_CAPTURE_FPS,
            "image_rotate_cw_deg": OCR_IMAGE_ROTATE_CW_DEG,
            "frames_per_point": OCR_FRAMES_PER_POINT,
            "move_capture_interval_seconds": OCR_MOVE_CAPTURE_INTERVAL_SECONDS,
            "path_recheck_enabled": OCR_PATH_RECHECK_ENABLED,
            "path_recheck_min_text_frames": OCR_PATH_RECHECK_MIN_TEXT_FRAMES,
            "path_recheck_frames_at_point": OCR_PATH_RECHECK_FRAMES_AT_POINT,
            "qwen_min_product_score": OCR_QWEN_MIN_PRODUCT_SCORE,
            "min_family_votes": OCR_MIN_FAMILY_VOTES,
            "use_manual_exposure": OCR_USE_MANUAL_EXPOSURE,
            "camera_parameter_node": OCR_CAMERA_PARAMETER_NODE,
            "auto_exposure_parameter": OCR_CAMERA_AUTO_EXPOSURE_PARAMETER,
            "exposure_parameter": OCR_CAMERA_EXPOSURE_PARAMETER,
            "gain_parameter": OCR_CAMERA_GAIN_PARAMETER,
            "manual_exposure": OCR_MANUAL_EXPOSURE,
            "manual_gain": OCR_MANUAL_GAIN,
            "exposure_warmup_frames": OCR_EXPOSURE_WARMUP_FRAMES,
            "exposure_warmup_fps": OCR_EXPOSURE_WARMUP_FPS,
            "minimum_frame_hits": OCR_MIN_FRAME_HITS,
            "minimum_match_confidence": OCR_MIN_MATCH_CONFIDENCE,
            "unique_match_min_confidence": OCR_UNIQUE_MATCH_MIN_CONFIDENCE,
            "unique_match_min_margin": OCR_UNIQUE_MATCH_MIN_MARGIN,
            "ambiguous_fallback_min_ocr_confidence": (
                OCR_AMBIGUOUS_FALLBACK_MIN_OCR_CONFIDENCE
            ),
            "mutually_exclusive_product_groups": (
                OCR_MUTUALLY_EXCLUSIVE_PRODUCT_GROUPS
            ),
        },
        "product_overrides": PRODUCT_OVERRIDES,
        "default_grasp_arguments": DEFAULT_GRASP_ARGUMENTS,
        "visual_approach_config": VISUAL_APPROACH_CONFIG,
        "visual_approach_config_by_shelf": VISUAL_APPROACH_CONFIG_BY_SHELF,
        "right_hand_product_ids": RIGHT_HAND_PRODUCT_IDS,
        "default_test_product_ids": DEFAULT_TEST_PRODUCT_IDS,
    }
    if manual_product_ids:
        products: tuple[Product, ...] = tuple(
            resolve_product(product_id, layer=robot.args.layer)
            for product_id in manual_product_ids
        )
        bind_product_slots(context, products)
        apply_selected_layer_grasp_options(context, products)
    robot.run_steps(SEQUENCE_GRASP_TEST_TASK if sequence_test_mode else TASK, context)


if __name__ == "__main__":
    # Task18继承现场默认值：命令行没有显式传--ocr-camera-topic时使用左手相机。
    # parse_args仍保留同名参数，因此现场可以随时覆盖此默认topic。
    os.environ.setdefault("SHOP_OCR_CAMERA_TOPIC", OCR_CAMERA_TOPIC)
    raise SystemExit(
        run_cli(
            task,
            (TASK, SEQUENCE_GRASP_TEST_TASK),
            require_ocr=not bool(MANUAL_PRODUCT_IDS),
            default_scene=TASK7_SCENE,
        )
    )
