"""Long-lived PP-OCRv6 TensorRT recognizer, derived from the verified robot test."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from polygraphy.backend.trt import EngineFromPath, TrtRunner
from paddlex.inference.models.text_detection.processors import (
    DBPostProcess,
    DetResizeForTest,
    NormalizeImage,
)
from paddlex.inference.models.text_recognition.processors import CTCLabelDecode
from paddlex.inference.pipelines.components import CropByPolys, SortQuadBoxes


class PPOCRv6TensorRT:
    REC_MIN_WIDTH = 64
    REC_MAX_WIDTH = 960

    def __init__(
        self,
        det_engine: str | Path = "/home/robot/ppocr_trt/det_fp16.engine",
        rec_engine: str | Path = "/home/robot/ppocr_trt/rec_fp16_dynamic_w.engine",
        det_yml: str | Path = "/home/robot/ppocr_onnx/det/inference.yml",
        rec_yml: str | Path = "/home/robot/ppocr_onnx/rec/inference.yml",
    ) -> None:
        with Path(det_yml).open("r", encoding="utf-8") as stream:
            det_cfg = yaml.safe_load(stream)
        with Path(rec_yml).open("r", encoding="utf-8") as stream:
            rec_cfg = yaml.safe_load(stream)
        norm_cfg: dict[str, Any] = {}
        for operation in det_cfg["PreProcess"]["transform_ops"]:
            if "NormalizeImage" in operation:
                norm_cfg = operation["NormalizeImage"]
                break
        self.det_resize = DetResizeForTest(input_shape=[3, 736, 1280])
        self.det_normalize = NormalizeImage(**norm_cfg)
        self.det_post = DBPostProcess(
            thresh=0.3,
            box_thresh=0.6,
            unclip_ratio=1.5,
            max_candidates=1000,
            use_dilation=False,
            score_mode="fast",
            box_type="quad",
        )
        self.sort_boxes = SortQuadBoxes()
        self.cropper = CropByPolys(det_box_type="quad")
        self.rec_decoder = CTCLabelDecode(
            character_list=rec_cfg["PostProcess"]["character_dict"]
        )
        self.det_runner = TrtRunner(EngineFromPath(str(det_engine)))
        self.rec_runner = TrtRunner(EngineFromPath(str(rec_engine)))
        self.det_runner.activate()
        self.rec_runner.activate()
        self.det_runner.infer({"x": np.zeros((1, 3, 736, 1280), np.float32)})
        self.rec_runner.infer({"x": np.zeros((1, 3, 48, 320), np.float32)})

    @staticmethod
    def _resize_rec_keep_ratio(image_rgb: np.ndarray) -> np.ndarray:
        height, width = image_rgb.shape[:2]
        resized_width = max(1, int(round(48.0 * width / float(height))))
        resized_width = min(resized_width, PPOCRv6TensorRT.REC_MAX_WIDTH)
        resized = cv2.resize(image_rgb, (resized_width, 48)).astype(np.float32)
        resized = resized.transpose((2, 0, 1)) / 255.0
        resized = (resized - 0.5) / 0.5
        return resized

    @classmethod
    def _rec_batch_keep_ratio(
        cls, images_rgb: list[np.ndarray]
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        resized_images = [cls._resize_rec_keep_ratio(image) for image in images_rgb]
        required_widths = [image.shape[2] for image in resized_images]
        # Engine profile width is [64, 960]. Wider crops are already clamped.
        batch_width = max(
            PPOCRv6TensorRT.REC_MIN_WIDTH,
            min(PPOCRv6TensorRT.REC_MAX_WIDTH, max(required_widths)),
        )
        batch = np.zeros((len(resized_images), 3, 48, batch_width), dtype=np.float32)
        debug: list[dict[str, Any]] = []
        for index, (source, resized, required_width) in enumerate(
            zip(images_rgb, resized_images, required_widths)
        ):
            copy_width = min(required_width, batch_width)
            batch[index, :, :, :copy_width] = resized[:, :, :copy_width]
            source_height, source_width = source.shape[:2]
            debug.append(
                {
                    "source_shape": [source_height, source_width],
                    "resized_shape": [48, required_width],
                    "batch_shape": [48, batch_width],
                    "padding_right": batch_width - required_width,
                    "aspect_ratio_error": abs(
                        required_width / 48.0 - source_width / float(source_height)
                    )
                    / (source_width / float(source_height)),
                    "distortion": False,
                }
            )
        return np.ascontiguousarray(batch), debug

    @staticmethod
    def _prepare_receipt(image_bgr: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Crop the largest low-saturation receipt and enlarge it before DET.

        The wrist camera sees a 1280x720 scene while the receipt may occupy only about
        20 percent of its width. Feeding that full frame to the fixed DET engine makes
        otherwise sharp characters too small. Keep the full frame as a safe fallback.
        """

        height, width = image_bgr.shape[:2]
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1]
        value = hsv[:, :, 2]
        mask = np.where((saturation < 115) & (value > 70), 255, 0).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates: list[tuple[float, tuple[int, int, int, int]]] = []
        for contour in contours:
            x, y, crop_width, crop_height = cv2.boundingRect(contour)
            area_ratio = crop_width * crop_height / float(width * height)
            aspect = crop_height / float(max(crop_width, 1))
            center_x = x + crop_width / 2.0
            if (
                0.02 <= area_ratio <= 0.85
                and 1.05 <= aspect <= 2.8
                and 0.04 * width <= center_x <= 0.96 * width
            ):
                candidates.append((area_ratio, (x, y, crop_width, crop_height)))
        if candidates:
            _, (x, y, crop_width, crop_height) = max(candidates)
            margin_x = int(crop_width * 0.04)
            margin_y = int(crop_height * 0.03)
            x0, y0 = max(0, x - margin_x), max(0, y - margin_y)
            x1 = min(width, x + crop_width + margin_x)
            y1 = min(height, y + crop_height + margin_y)
            crop_mode = "automatic_receipt_contour"
        else:
            # The OCR pose keeps the receipt in the central field of view. Strong arm
            # shadows can merge the paper with the background in a color mask, so use
            # a deliberately generous configurable-style center ROI as a safe fallback.
            x0, x1 = int(width * 0.38), int(width * 0.62)
            y0, y1 = int(height * 0.27), int(height * 0.91)
            crop_mode = "fixed_center_fallback"
        receipt = image_bgr[y0:y1, x0:x1]
        # Keep DET preprocessing identical to the previous Task9 implementation so
        # this version changes only REC geometry and the chassis sampling strategy.
        receipt_height = receipt.shape[0]
        table_y0 = int(receipt_height * 0.24)
        table_y1 = int(receipt_height * 0.74)
        receipt = receipt[table_y0:table_y1, :]
        # Preserve aspect ratio. White padding resembles the receipt background and
        # avoids stretching Chinese glyphs before the fixed-shape DET preprocess.
        scale = min(1180.0 / receipt.shape[1], 680.0 / receipt.shape[0])
        resized = cv2.resize(
            receipt,
            (
                max(1, int(round(receipt.shape[1] * scale))),
                max(1, int(round(receipt.shape[0] * scale))),
            ),
            interpolation=cv2.INTER_CUBIC,
        )
        canvas = np.full((720, 1280, 3), 255, dtype=np.uint8)
        offset_x = (1280 - resized.shape[1]) // 2
        offset_y = (720 - resized.shape[0]) // 2
        canvas[
            offset_y : offset_y + resized.shape[0],
            offset_x : offset_x + resized.shape[1],
        ] = resized
        return canvas, {
            "cropped": True,
            "mode": crop_mode,
            "box": [x0, y0 + table_y0, x1, y0 + table_y1],
            "scale": scale,
        }

    @staticmethod
    def _count_chinese(results: list[dict[str, Any]]) -> int:
        return sum(
            1
            for item in results
            for char in str(item.get("text", ""))
            if "\u4e00" <= char <= "\u9fff"
        )

    def _orientation_score(self, image_bgr: np.ndarray) -> float:
        _, meta = self._prepare_receipt(image_bgr)
        if meta.get("mode") != "automatic_receipt_contour":
            return 0.0
        x0, y0, x1, y1 = meta["box"]
        width = max(1, x1 - x0)
        height = max(1, y1 - y0)
        return 1000.0 + height / float(width)

    def recognize(self, image: str | Path | np.ndarray) -> list[dict[str, Any]]:
        if isinstance(image, (str, Path)):
            image_bgr = cv2.imread(str(image))
            if image_bgr is None:
                raise RuntimeError(f"读取OCR图片失败：{image}")
        else:
            image_bgr = image
        # 采图阶段已按默认顺时针90°落盘，这里不再自动猜朝向，避免转反。
        return self._recognize_bgr(image_bgr, rotation_k=0)

    def _recognize_bgr(
        self, image_bgr: np.ndarray, *, rotation_k: int = 0
    ) -> list[dict[str, Any]]:
        image_bgr, preprocess = self._prepare_receipt(image_bgr)
        preprocess["rotation_k"] = int(rotation_k)
        preprocess["rotation_deg"] = int(rotation_k) * 90
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        resized, shapes = self.det_resize([image_rgb])
        normalized = self.det_normalize(resized)
        det_input = np.ascontiguousarray(
            normalized[0].transpose((2, 0, 1))[None, ...], dtype=np.float32
        )
        det_prediction = next(iter(self.det_runner.infer({"x": det_input}).values()))
        boxes_batch, _ = self.det_post([det_prediction], shapes)
        boxes = self.sort_boxes(boxes_batch[0])
        crops = [
            crop
            for crop in self.cropper(image_bgr, boxes)
            if crop is not None and crop.size and crop.shape[0] and crop.shape[1]
        ]
        order = sorted(
            range(len(crops)), key=lambda index: crops[index].shape[1] / crops[index].shape[0]
        )
        texts = [""] * len(crops)
        scores = [0.0] * len(crops)
        rec_preprocess_debug: list[dict[str, Any] | None] = [None] * len(crops)
        for start in range(0, len(order), 8):
            indexes = order[start : start + 8]
            batch, batch_debug = self._rec_batch_keep_ratio(
                [cv2.cvtColor(crops[index], cv2.COLOR_BGR2RGB) for index in indexes]
            )
            prediction = next(iter(self.rec_runner.infer({"x": batch}).values()))
            decoded_texts, decoded_scores = self.rec_decoder([prediction])
            for index, text, score in zip(indexes, decoded_texts, decoded_scores):
                texts[index] = str(text)
                scores[index] = float(score)
            for index, debug in zip(indexes, batch_debug):
                rec_preprocess_debug[index] = debug
        results = [
            {"text": text, "score": score, "rec_preprocess": debug}
            for text, score, debug in zip(texts, scores, rec_preprocess_debug)
            if text.strip()
        ]
        for result in results:
            result["preprocess"] = preprocess
        return results

    def close(self) -> None:
        self.rec_runner.deactivate()
        self.det_runner.deactivate()

    def __enter__(self) -> "PPOCRv6TensorRT":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
