"""Vision primitives shared by shop, hotel, and future scenes."""

from .config import aliases_from_mapping, camera_config_from_mapping, load_vision_config
from .exceptions import (
    CameraFrameError,
    ProductModelUnavailableError,
    ProductNotDetectedError,
    VisionConfigurationError,
    VisionError,
)
from .models import CameraIntrinsics, HeadCameraConfig, ProductObservation, WristCameraConfig
from .ros_camera import CalibrationCheckedCamera, RosRgbdCamera, RosWristCamera

__all__ = [
    "CameraFrameError",
    "CameraIntrinsics",
    "CalibrationCheckedCamera",
    "HeadCameraConfig",
    "ProductModelUnavailableError",
    "ProductNotDetectedError",
    "ProductObservation",
    "RosRgbdCamera",
    "RosWristCamera",
    "VisionConfigurationError",
    "VisionError",
    "WristCameraConfig",
    "aliases_from_mapping",
    "camera_config_from_mapping",
    "load_vision_config",
]
