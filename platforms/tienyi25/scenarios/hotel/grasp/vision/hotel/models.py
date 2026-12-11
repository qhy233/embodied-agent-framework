"""Hotel-scene bottle observations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class BottleObservation:
    """One bottle cap and its 3-D point in the head camera optical frame."""

    center_px: tuple[int, int]
    depth_m: float
    camera_point_m: tuple[float, float, float]
    radius_px: float
    circularity: float
    bbox_xyxy: tuple[int, int, int, int]
    score: float
    camera_frame: str

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        for key in ("center_px", "camera_point_m", "bbox_xyxy"):
            value[key] = list(value[key])
        return value
