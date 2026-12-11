"""视觉识别、反投影和抓取适配使用的数据类型。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from .exceptions import VisionConfigurationError


@dataclass(frozen=True)
class CameraIntrinsics:
    """针孔相机内参；尺寸必须对应被反投影的彩色/对齐深度图。"""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    frame_id: str = ""

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise VisionConfigurationError("camera width and height must be positive")
        values = (self.fx, self.fy, self.cx, self.cy)
        if not all(math.isfinite(float(value)) for value in values):
            raise VisionConfigurationError("camera intrinsics must be finite")
        if self.fx <= 0 or self.fy <= 0:
            raise VisionConfigurationError("camera fx and fy must be positive")

    def deproject(self, u_px: float, v_px: float, depth_m: float) -> tuple[float, float, float]:
        """把像素与相机 Z 深度转换到 optical frame，单位米。"""
        u, v, z = float(u_px), float(v_px), float(depth_m)
        if not all(math.isfinite(value) for value in (u, v, z)) or z <= 0:
            raise VisionConfigurationError("pixel and depth must be finite; depth must be positive")
        if not 0 <= u < self.width or not 0 <= v < self.height:
            raise VisionConfigurationError(
                f"pixel ({u}, {v}) is outside {self.width}x{self.height}"
            )
        return ((u - self.cx) * z / self.fx, (v - self.cy) * z / self.fy, z)


@dataclass(frozen=True)
class ProductObservation:
    """一件已识别商品及其相机光学坐标系三维点。"""

    product_id: str
    name: str
    center_px: tuple[int, int]
    average_depth_m: float
    camera_point_m: tuple[float, float, float]
    bbox_xyxy: tuple[int, int, int, int]
    confidence: float
    camera_frame: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "product_id": self.product_id,
            "name": self.name,
            "center_px": list(self.center_px),
            "average_depth_m": self.average_depth_m,
            "camera_point_m": list(self.camera_point_m),
            "bbox_xyxy": list(self.bbox_xyxy),
            "confidence": self.confidence,
            "camera_frame": self.camera_frame,
        }


@dataclass(frozen=True)
class WristCameraConfig:
    arm: str
    color_topic: str
    depth_topic: str
    camera_info_topic: str
    depth_scale_16u: float = 0.001
    timeout_sec: float = 5.0

    def __post_init__(self) -> None:
        if self.arm not in {"left", "right"}:
            raise VisionConfigurationError("arm must be left or right")
        if not self.color_topic or not self.depth_topic or not self.camera_info_topic:
            raise VisionConfigurationError("wrist camera topics cannot be empty")
        if self.depth_scale_16u <= 0 or self.timeout_sec <= 0:
            raise VisionConfigurationError("depth scale and timeout must be positive")


@dataclass(frozen=True)
class HeadCameraConfig:
    """Hotel head-camera topics; kept separate from left/right wrist settings."""

    color_topic: str = "/ob_camera_head/color/image_raw"
    depth_topic: str = "/ob_camera_head/depth/image_raw"
    camera_info_topic: str = "/ob_camera_head/color/camera_info"
    depth_scale_16u: float = 0.001
    timeout_sec: float = 10.0
    name: str = "head"

    def __post_init__(self) -> None:
        if not self.color_topic or not self.depth_topic or not self.camera_info_topic:
            raise VisionConfigurationError("head camera topics cannot be empty")
        if self.depth_scale_16u <= 0 or self.timeout_sec <= 0:
            raise VisionConfigurationError("depth scale and timeout must be positive")
