"""商品识别模块：处理同分辨率、已对齐的 RGB 图和米制深度图。"""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["detect_products", "model_path_for_product", "resolve_product_id"]

INFERENCE_IMAGE_SIZE = 640
PRODUCT_TABLE_PATH = Path(__file__).with_name("商品ID名称表.json")
MODEL_LABEL_MAP_PATH = Path(__file__).with_name("模型类别商品ID映射.json")
MODEL_PATHS = {
    1: Path(__file__).parent / "models" / "shelf1_yolo26l_best.pt",
    2: Path(__file__).parent / "models" / "shelf2_yolo26l_best.pt",
    3: Path(__file__).parent / "models" / "shelf3_yolo26l_best.pt",
    4: Path(__file__).parent / "models" / "shelf4_yolo26l_best.pt",
}
CONFIDENCE_THRESHOLD = 0.25
DEPTH_RADIUS_RATIO = 0.30
CENTER_SELECTED_PRODUCT_IDS = {"82"}
_MODEL_CACHE: dict[int, Any] = {}


def resolve_product_id(value: str | int) -> str:
    """把商品 ID 或商品表中的中文名称规范化为字符串 ID。"""
    id_to_name, name_to_id = _load_product_table()
    text = str(value).strip()
    product_id = str(int(text)) if text.isdigit() else name_to_id.get(text)
    if product_id is None or product_id not in id_to_name:
        raise ValueError(f"未知的商品 ID 或名称：{value}")
    return product_id


def model_path_for_product(value: str | int) -> Path:
    """返回目标商品所属货架的约定权重路径。"""
    return MODEL_PATHS[_get_shelf_number(resolve_product_id(value))]


def detect_products(
    rgb_image: Any,
    depth_image: Any,
    product_names: Sequence[str | int],
    nearest_only: bool = True,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> dict[str, list[dict[str, object]]]:
    """
    识别指定商品，输入支持商品 ID 或名称，内部统一按字符串 ID 处理。

    返回格式：
        {
            "商品ID": [
                {
                    "center": (x, y),
                    "average_depth": 平均深度或 None,
                    "bbox": (x1, y1, x2, y2),
                    "confidence": YOLO 置信度,
                    "name": 商品名称,
                }
            ]
        }

    nearest_only=True 时，尖叫（ID 82）返回框中心最接近图像中心的实例；
    其他商品仍返回平均深度最小的最近实例。
    False 时返回所有实例，适合可视化测试。
    请求的商品未被识别到时，对应结果为空列表。
    对应货架模型尚未训练或权重文件不存在时，也返回空列表。
    """
    _validate_inputs(rgb_image, depth_image, product_names)
    confidence_threshold = float(confidence_threshold)
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold 必须在 [0, 1] 范围内")
    image_height, image_width = rgb_image.shape[:2]

    id_to_name, _ = _load_product_table()
    product_ids = []

    # 将 ID 和名称统一转换为字符串 ID，并保持调用方传入的商品顺序。
    for value in product_names:
        product_id = resolve_product_id(value)
        product_ids.append(product_id)

    product_ids = list(dict.fromkeys(product_ids))
    results: dict[str, list[dict[str, object]]] = {
        product_id: [] for product_id in product_ids
    }
    requested_ids = set(product_ids)

    for detection in _run_yolo(
        rgb_image,
        requested_ids,
        confidence_threshold,
    ):
        product_id = str(detection["id"])
        if product_id not in requested_ids:
            continue

        x1, y1, x2, y2 = detection["bbox"]
        x1 = max(0.0, min(float(x1), image_width - 1))
        x2 = max(0.0, min(float(x2), image_width - 1))
        y1 = max(0.0, min(float(y1), image_height - 1))
        y2 = max(0.0, min(float(y2), image_height - 1))

        center_x = round((x1 + x2) / 2)
        center_y = round((y1 + y2) / 2)
        average_depth = _calculate_average_depth(
            depth_image,
            (x1, y1, x2, y2),
        )
        if average_depth is None:
            continue

        candidate = {
            "center": (center_x, center_y),
            "average_depth": average_depth,
            "bbox": tuple(round(value) for value in (x1, y1, x2, y2)),
            "confidence": float(detection["confidence"]),
            "name": id_to_name[product_id],
        }
        current = results[product_id]
        if not nearest_only:
            current.append(candidate)
            current.sort(key=lambda item: item["average_depth"])
        elif not current:
            results[product_id] = [candidate]
        elif product_id in CENTER_SELECTED_PRODUCT_IDS:
            image_center = (image_width / 2.0, image_height / 2.0)

            def center_key(item: dict[str, object]) -> tuple[float, float, float]:
                x, y = item["center"]
                center_distance_sq = (
                    (float(x) - image_center[0]) ** 2
                    + (float(y) - image_center[1]) ** 2
                )
                return (
                    center_distance_sq,
                    -float(item["confidence"]),
                    float(item["average_depth"]),
                )

            if center_key(candidate) < center_key(current[0]):
                results[product_id] = [candidate]
        elif average_depth < current[0]["average_depth"]:
            results[product_id] = [candidate]

    return results


def _run_yolo(
    rgb_image: Any,
    requested_ids: set[str],
    confidence_threshold: float,
) -> list[dict[str, object]]:
    """
    调用 YOLO，并将检测结果统一转换为以下格式。

    每个检测结果的格式：
        {
            "id": "商品ID",
            "bbox": (x1, y1, x2, y2),
            "confidence": YOLO 置信度,
        }
    """
    # Ultralytics 接收 NumPy 图像时使用 BGR 通道顺序。
    bgr_image = np.ascontiguousarray(np.asarray(rgb_image)[..., ::-1])
    detections = []

    # 一次请求可能跨多个货架，每个相关模型只运行一次。
    shelf_numbers = {_get_shelf_number(product_id) for product_id in requested_ids}
    for shelf_number in sorted(shelf_numbers):
        model = _load_yolo_model(shelf_number)
        if model is None:
            # 对应货架权重缺失时保持空结果；放入约定文件后会自动启用。
            continue

        result = model.predict(
            bgr_image,
            imgsz=INFERENCE_IMAGE_SIZE,
            conf=confidence_threshold,
            verbose=False,
        )[0]
        if result.boxes is None:
            continue

        boxes = result.boxes.xyxy.cpu().tolist()
        class_ids = result.boxes.cls.cpu().tolist()
        confidences = result.boxes.conf.cpu().tolist()
        for bbox, class_id, confidence in zip(boxes, class_ids, confidences):
            # 只保留置信度严格大于本次调用阈值的检测框。
            if float(confidence) <= confidence_threshold:
                continue

            model_label = str(result.names[int(class_id)])
            product_id = _product_id_from_model_label(model_label)
            if product_id in requested_ids:
                detections.append(
                    {
                        # 模型类别名称已经保存为商品 ID，例如 "36"。
                        "id": product_id,
                        "bbox": tuple(bbox),
                        "confidence": float(confidence),
                    }
                )
    return detections


@lru_cache(maxsize=1)
def _load_model_label_map() -> dict[str, str]:
    """读取非数字 YOLO 类别名到商品 ID 的显式映射。"""
    if not MODEL_LABEL_MAP_PATH.is_file():
        return {}
    with MODEL_LABEL_MAP_PATH.open(encoding="utf-8") as file:
        mapping = json.load(file)
    if not isinstance(mapping, dict):
        raise ValueError("模型类别商品ID映射.json 必须是 JSON 对象")
    return {str(label): str(product_id) for label, product_id in mapping.items()}


def _product_id_from_model_label(label: str) -> str:
    """数字类别名直接使用；英文类别名必须通过显式映射，避免猜错 SKU。"""
    text = str(label).strip()
    if text.isdigit():
        return str(int(text))
    return _load_model_label_map().get(text, "")


def _get_shelf_number(product_id: str) -> int:
    """根据商品 ID 返回对应的货架编号。"""
    value = int(product_id)
    if value <= 35:
        return 1
    if value <= 66:
        return 2
    if value <= 89:
        return 3
    return 4


def _load_yolo_model(shelf_number: int) -> Any | None:
    """按需加载指定货架模型，已加载的模型会被复用。"""
    if shelf_number in _MODEL_CACHE:
        return _MODEL_CACHE[shelf_number]

    model_path = MODEL_PATHS[shelf_number]
    if not model_path.is_file():
        return None

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "缺少 ultralytics，请在包含 YOLO26 的 Python 环境中运行"
        ) from exc

    model = YOLO(str(model_path))
    _MODEL_CACHE[shelf_number] = model
    return model


def _calculate_average_depth(
    depth_image: Any,
    bbox: tuple[float, float, float, float],
) -> float | None:
    """计算检测框中心圆形区域内有效像素的平均深度。"""
    x1, y1, x2, y2 = bbox
    left = max(0, int(x1))
    top = max(0, int(y1))
    right = min(depth_image.shape[1], int(np.ceil(x2)))
    bottom = min(depth_image.shape[0], int(np.ceil(y2)))
    if left >= right or top >= bottom:
        return None

    center_x = (float(x1) + float(x2)) / 2
    center_y = (float(y1) + float(y2)) / 2
    radius = (float(x2) - float(x1)) * DEPTH_RADIUS_RATIO
    if radius <= 0:
        return None

    depths = np.asarray(depth_image[top:bottom, left:right])
    y_coordinates, x_coordinates = np.ogrid[top:bottom, left:right]
    circle_mask = (
        (x_coordinates - center_x) ** 2
        + (y_coordinates - center_y) ** 2
        <= radius**2
    )
    valid_mask = circle_mask & np.isfinite(depths) & (depths > 0)
    valid_depths = depths[valid_mask]
    return float(valid_depths.mean()) if valid_depths.size else None


def _validate_inputs(
    rgb_image: Any,
    depth_image: Any,
    product_names: Sequence[str | int],
) -> None:
    if not hasattr(rgb_image, "shape") or len(rgb_image.shape) != 3:
        raise ValueError("rgb_image 必须是 HxWx3 NumPy 图像")

    if len(rgb_image.shape) != 3 or rgb_image.shape[2] != 3:
        raise ValueError("rgb_image 必须是包含 3 个颜色通道的 RGB 图像")

    if not hasattr(depth_image, "shape") or len(depth_image.shape) != 2:
        raise ValueError("depth_image 必须是 HxW 深度图")
    if tuple(depth_image.shape) != tuple(rgb_image.shape[:2]):
        raise ValueError("depth_image 必须与 rgb_image 像素对齐且分辨率相同")

    if isinstance(product_names, (str, bytes)) or not isinstance(
        product_names,
        Sequence,
    ):
        raise TypeError("product_names 必须是商品 ID 或名称序列")

    if any(
        isinstance(value, bool)
        or not isinstance(value, (str, int))
        or not str(value).strip()
        for value in product_names
    ):
        raise ValueError("每个商品参数都必须是非空名称或整数 ID")


@lru_cache(maxsize=1)
def _load_product_table() -> tuple[dict[str, str], dict[str, str]]:
    """读取模块同级的 JSON 名称表，返回 ID 与名称的双向映射。"""
    if not PRODUCT_TABLE_PATH.is_file():
        raise FileNotFoundError(f"找不到商品名称表：{PRODUCT_TABLE_PATH}")

    with PRODUCT_TABLE_PATH.open(encoding="utf-8") as file:
        id_to_name = json.load(file)

    if not isinstance(id_to_name, dict) or not id_to_name:
        raise ValueError("商品名称表必须是非空的 JSON 对象")

    if any(
        not isinstance(product_id, str)
        or not product_id.strip()
        or not isinstance(name, str)
        or not name.strip()
        for product_id, name in id_to_name.items()
    ):
        raise ValueError("商品名称表中的 ID 和名称必须是非空字符串")

    name_to_id = {name: product_id for product_id, name in id_to_name.items()}
    if len(name_to_id) != len(id_to_name):
        raise ValueError("商品名称表中存在重复名称")

    return id_to_name, name_to_id
