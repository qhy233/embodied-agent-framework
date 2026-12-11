"""OCR 相机采集与 HTTP 识别。"""

from .ocr_runtime import (
    DEFAULT_API_URL,
    DEFAULT_CAMERA_TOPIC,
    DEFAULT_TIMEOUT_SECONDS,
    OcrApiError,
    OcrClient,
    capture_and_infer,
    capture_jpeg,
)

__all__ = [
    "DEFAULT_API_URL",
    "DEFAULT_CAMERA_TOPIC",
    "DEFAULT_TIMEOUT_SECONDS",
    "OcrApiError",
    "OcrClient",
    "capture_and_infer",
    "capture_jpeg",
]
