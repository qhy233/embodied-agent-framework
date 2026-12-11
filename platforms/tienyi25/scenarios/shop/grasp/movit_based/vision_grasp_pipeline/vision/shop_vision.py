"""商超商品识别、三维定位与 ``agent.grasp`` 的最小适配层。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping

from .exceptions import ProductModelUnavailableError, ProductNotDetectedError
from .models import CameraIntrinsics, ProductObservation
from .product_yolo import detect_products, model_path_for_product, resolve_product_id


Detector = Callable[[Any, Any, list[str | int]], dict[str, list[dict[str, object]]]]


class ShopVision:
    """绑定一侧腕部相机，把 YOLO 结果转换为同侧 optical-frame 三维点。"""

    def __init__(
        self,
        camera: Any,
        *,
        arm: str,
        aliases: Mapping[str, str] | None = None,
        detector: Detector = detect_products,
        require_model: bool = True,
        detection_frame_count: int = 20,
    ) -> None:
        if arm not in {"left", "right"}:
            raise ValueError("arm must be left or right")
        self.camera = camera
        self.arm = arm
        self.aliases = {str(key): str(value) for key, value in (aliases or {}).items()}
        self.detector = detector
        self.require_model = bool(require_model)
        self.detection_frame_count = int(detection_frame_count)
        if self.detection_frame_count <= 0:
            raise ValueError("detection_frame_count must be positive")

    def resolve_target(self, target: str | int) -> str:
        return resolve_product_id(self.aliases.get(str(target), target))

    def detect_from_frames(
        self,
        rgb_image: Any,
        depth_image_m: Any,
        intrinsics: CameraIntrinsics,
        target: str | int,
    ) -> ProductObservation:
        product_id = self.resolve_target(target)
        model_path = model_path_for_product(product_id)
        if self.require_model and not Path(model_path).is_file():
            raise ProductModelUnavailableError(
                f"product {target!r} resolves to ID {product_id}, but model is missing: {model_path}"
            )
        results = self.detector(rgb_image, depth_image_m, [product_id])
        items = results.get(product_id, [])
        if not items:
            raise ProductNotDetectedError(
                f"model ran but product {target!r} (ID {product_id}) was not detected"
            )
        item = items[0]
        center = tuple(int(value) for value in item["center"])
        depth_m = float(item["average_depth"])
        point_m = intrinsics.deproject(center[0], center[1], depth_m)
        return ProductObservation(
            product_id=product_id,
            name=str(item["name"]),
            center_px=center,
            average_depth_m=depth_m,
            camera_point_m=point_m,
            bbox_xyxy=tuple(int(value) for value in item["bbox"]),
            confidence=float(item["confidence"]),
            camera_frame=intrinsics.frame_id,
        )

    def detect(
        self,
        target: str | int,
        *,
        annotated_output: Path | str | None = None,
    ) -> ProductObservation:
        """连续识别多帧，返回最高置信度观测，并可保存其画框图。"""
        snapshots = getattr(self.camera, "snapshots", None)
        if callable(snapshots):
            frames = snapshots(self.detection_frame_count)
        else:
            # 保持对旧相机适配器和测试替身的兼容。
            frames = (self.camera.snapshot() for _ in range(self.detection_frame_count))

        best: ProductObservation | None = None
        best_rgb: Any | None = None
        last_rgb: Any | None = None
        for rgb_image, depth_image_m, intrinsics in frames:
            if annotated_output is not None:
                last_rgb = rgb_image.copy()
            try:
                observation = self.detect_from_frames(
                    rgb_image,
                    depth_image_m,
                    intrinsics,
                    target,
                )
            except ProductNotDetectedError:
                continue
            if best is None or observation.confidence > best.confidence:
                best = observation
                if annotated_output is not None:
                    best_rgb = rgb_image.copy()

        if best is None:
            product_id = self.resolve_target(target)
            if annotated_output is not None and last_rgb is not None:
                _save_not_detected_frame(
                    last_rgb,
                    product_id,
                    annotated_output,
                )
            raise ProductNotDetectedError(
                f"model ran on {self.detection_frame_count} frames but product "
                f"{target!r} (ID {product_id}) was not detected"
            )
        if annotated_output is not None:
            _save_annotated_observation(best_rgb, best, annotated_output)
        return best

    def horizontal_grasp(
        self,
        grasp: Any,
        target: str | int,
        *,
        execute: bool = False,
        output_dir: Path | str | None = None,
    ) -> tuple[ProductObservation, Any]:
        """识别一次，再把同侧相机点交给 ``ShopGrasp``；默认只规划。"""
        if getattr(getattr(grasp, "arm", None), "arm", None) != self.arm:
            raise ValueError("vision arm and ShopGrasp arm must use the same side")
        observation = self.detect(target)
        result = grasp.grasp_from_camera_point(
            observation.camera_point_m,
            grasp_mode="horizontal",
            execute=execute,
            output_dir=output_dir,
        )
        return observation, result


def _save_annotated_observation(
    rgb_image: Any,
    observation: ProductObservation,
    output_path: Path | str,
) -> Path:
    """把最终入选帧画框并保存；仅用于人工核验，不影响识别结果。"""
    import cv2

    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    x1, y1, x2, y2 = observation.bbox_xyxy
    cx, cy = observation.center_px
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
    cv2.drawMarker(frame, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 22, 2)
    label = (
        f"ID {observation.product_id}  conf {observation.confidence:.3f}  "
        f"depth {observation.average_depth_m:.3f} m"
    )
    cv2.putText(
        frame,
        label,
        (x1, max(28, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    if not cv2.imwrite(str(destination), frame):
        raise RuntimeError(f"failed to save annotated detection image: {destination}")
    return destination


def _save_not_detected_frame(
    rgb_image: Any,
    product_id: str,
    output_path: Path | str,
) -> Path:
    """识别失败时保存最后一帧，供检查相机视野、光照和目标位置。"""
    import cv2

    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    label = f"Product ID {product_id}: NOT DETECTED"
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 54), (0, 0, 0), -1)
    cv2.putText(
        frame,
        label,
        (16, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
    if not cv2.imwrite(str(destination), frame):
        raise RuntimeError(f"failed to save failed-detection image: {destination}")
    return destination
