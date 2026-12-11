"""商超商品 YOLO 识别、腕部 RGB-D 三维定位和抓取适配公共接口。"""

from .config import aliases_from_mapping, camera_config_from_mapping, load_vision_config
from .exceptions import (
    CameraFrameError,
    ProductModelUnavailableError,
    ProductNotDetectedError,
    VisionConfigurationError,
    VisionError,
)
from .models import CameraIntrinsics, ProductObservation, WristCameraConfig
from .product_yolo import detect_products, model_path_for_product, resolve_product_id
from .ros_camera import RosWristCamera
from .shop_vision import ShopVision

__all__ = [
    "CameraFrameError",
    "CameraIntrinsics",
    "ProductModelUnavailableError",
    "ProductNotDetectedError",
    "ProductObservation",
    "RosWristCamera",
    "ShopVision",
    "VisionConfigurationError",
    "VisionError",
    "WristCameraConfig",
    "aliases_from_mapping",
    "camera_config_from_mapping",
    "detect_products",
    "load_vision_config",
    "model_path_for_product",
    "resolve_product_id",
]
