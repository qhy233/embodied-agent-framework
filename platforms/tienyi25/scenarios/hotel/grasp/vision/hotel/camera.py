"""Hotel head-camera preset built on the shared RGB-D reader."""

from __future__ import annotations

from grasp.vision.common import HeadCameraConfig, RosRgbdCamera


class RosHeadCamera(RosRgbdCamera):
    """Shared reader with the hotel head-camera topic preset."""

    def __init__(self, config: HeadCameraConfig | None = None) -> None:
        super().__init__(config or HeadCameraConfig())
