"""Hotel bottle localization using the head RGB-D camera."""

from .camera import HeadCameraConfig, RosHeadCamera
from .detector import HotelVision, detect_bottle_caps, save_annotated
from .models import BottleObservation
from .luggage import (
    LuggageHandleObservation,
    LuggageVision,
    detect_luggage_handle,
    save_luggage_annotated,
)
from .yolo_detector import (
    CLASS_NAMES as HOTEL_YOLO_CLASS_NAMES,
    detect_hotel_objects,
    model_path as hotel_yolo_model_path,
)

__all__ = [
    "BottleObservation",
    "HeadCameraConfig",
    "HotelVision",
    "LuggageHandleObservation",
    "LuggageVision",
    "HOTEL_YOLO_CLASS_NAMES",
    "RosHeadCamera",
    "detect_bottle_caps",
    "detect_luggage_handle",
    "detect_hotel_objects",
    "hotel_yolo_model_path",
    "save_annotated",
    "save_luggage_annotated",
]
