"""Shop product detection using wrist RGB-D cameras and YOLO models."""

from grasp.vision.common import (
    CameraFrameError,
    CameraIntrinsics,
    ProductModelUnavailableError,
    ProductNotDetectedError,
    ProductObservation,
    RosWristCamera,
    VisionConfigurationError,
    VisionError,
    WristCameraConfig,
    aliases_from_mapping,
    camera_config_from_mapping,
    load_vision_config,
)
from .detector import ShopVision, detect_products, model_path_for_product, resolve_product_id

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
