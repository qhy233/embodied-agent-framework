"""Wrist-camera water localization; never moves the robot."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from grasp.vision.common import RosWristCamera, WristCameraConfig
from .detector import Detection, YoloRgbdDetector

AGENT_ROOT=Path(__file__).resolve().parents[3]
DEFAULT_MODEL=AGENT_ROOT/"grasp/vision/hotel/models/hotel_items_yolo_best.pt"
CLASS_NAMES={0:"拖鞋",1:"毛巾",2:"水瓶"}

@dataclass(frozen=True)
class WaterBottleAlignment:
    hand:str; detection:Detection; move_x_m:float; move_y_m:float; desired_depth_m:float

def wrist_config(hand:str)->WristCameraConfig:
    if hand not in {"left","right"}: raise ValueError("hand必须是left或right")
    p=f"/realcam_{hand}_hand/realcam_{hand}_hand"
    return WristCameraConfig(arm=hand,color_topic=f"{p}/color/image_rect_raw",depth_topic=f"{p}/aligned_depth_to_color/image_raw",camera_info_topic=f"{p}/color/camera_info",timeout_sec=10.)

def detect_water_bottle_alignment(hand:str,*,model_path:Path|str=DEFAULT_MODEL,confidence:float=.15,desired_depth_m:float=.142)->WaterBottleAlignment:
    if desired_depth_m<=0: raise ValueError("desired_depth_m必须大于0")
    rgb,depth,intrinsics=RosWristCamera(wrist_config(hand)).snapshot()
    detections=YoloRgbdDetector(model_path,CLASS_NAMES).detect(rgb,depth,intrinsics,confidence=confidence,target_name="水瓶")
    if not detections: raise RuntimeError(f"{hand}腕部相机未识别到有效深度的水瓶")
    selected=detections[0]; camera_x,_,camera_z=selected.camera_point_m
    return WaterBottleAlignment(hand,selected,camera_z-desired_depth_m,-camera_x,desired_depth_m)
