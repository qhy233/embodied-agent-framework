"""Generic YOLO detector with robust aligned-depth sampling."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
import numpy as np
from grasp.vision.common import CameraIntrinsics

@dataclass(frozen=True)
class Detection:
    class_id: int; name: str; confidence: float
    bbox_xyxy: tuple[int, int, int, int]
    center_px: tuple[int, int]; depth_m: float
    camera_point_m: tuple[float, float, float]

class YoloRgbdDetector:
    def __init__(self, model_path: Path | str, class_names: Mapping[int, str], *, image_size: int = 640) -> None:
        self.model_path = Path(model_path).expanduser().resolve()
        self.class_names = {int(k): str(v) for k, v in class_names.items()}
        self.image_size, self._model = int(image_size), None

    def _load_model(self) -> Any:
        if self._model is not None: return self._model
        if not self.model_path.is_file(): raise FileNotFoundError(f"YOLO权重不存在：{self.model_path}")
        try: from ultralytics import YOLO
        except ImportError as exc: raise RuntimeError("缺少ultralytics，无法运行YOLO") from exc
        self._model = YOLO(str(self.model_path)); return self._model

    @staticmethod
    def _depth_at(depth: Any, bbox: tuple[int, int, int, int]) -> float | None:
        x1, y1, x2, y2 = bbox; u, v = (x1+x2)//2, (y1+y2)//2
        radius = max(3, int(round(min(x2-x1, y2-y1)*.12)))
        patch = np.asarray(depth[max(0,v-radius):v+radius+1, max(0,u-radius):u+radius+1], dtype=np.float32)
        values = patch[np.isfinite(patch) & (patch > .05) & (patch < 2.5)]
        return float(np.median(values)) if values.size >= 5 else None

    def detect(self, rgb: Any, depth: Any, intrinsics: CameraIntrinsics, *, confidence: float = .15, target_name: str | None = None) -> list[Detection]:
        rgb, depth = np.asarray(rgb), np.asarray(depth)
        if rgb.ndim != 3 or rgb.shape[2] != 3: raise ValueError("rgb必须是HxWx3 RGB图像")
        if depth.shape != rgb.shape[:2]: raise ValueError("depth必须与rgb对齐")
        if not 0 <= confidence <= 1: raise ValueError("confidence必须在[0,1]范围内")
        result = self._load_model().predict(np.ascontiguousarray(rgb[..., ::-1]), imgsz=self.image_size, conf=confidence, verbose=False)[0]
        found: list[Detection] = []
        if result.boxes is None: return found
        h, w = depth.shape
        for box, cls, conf in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist()):
            class_id = int(cls); name = self.class_names.get(class_id)
            if name is None or (target_name is not None and name != target_name): continue
            x1,y1,x2,y2 = tuple(max(0,min(limit,int(round(value)))) for value,limit in zip(box,(w-1,h-1,w-1,h-1)))
            bbox=(x1,y1,x2,y2)
            if x2<=x1 or y2<=y1: continue
            depth_m=self._depth_at(depth,bbox)
            if depth_m is None: continue
            center=((x1+x2)//2,(y1+y2)//2)
            found.append(Detection(class_id,name,float(conf),bbox,center,depth_m,intrinsics.deproject(*center,depth_m)))
        return sorted(found,key=lambda item:(item.depth_m,-item.confidence))
