"""No.24-compatible Task 2 runtime delta recording and application."""
from __future__ import annotations
from datetime import datetime, timezone
import json, math, time
from pathlib import Path
from .common import move_relative

AGENT_ROOT=Path(__file__).resolve().parents[4]
POSE_DIR=AGENT_ROOT/"grasp/controllers/rule_based/poses/task2"
STANDARD_PATH=POSE_DIR/"standard.json"
RUNTIME_PATH=POSE_DIR/"runtime_delta.json"

def invalidate(reason:str)->None:
    RUNTIME_PATH.write_text(json.dumps({"schema":"task2_runtime_navigation_delta_v1","valid":False,"reason":reason,"created_at":datetime.now(timezone.utc).isoformat()},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def record_from_first_water(station)->dict:
    standard=json.loads(STANDARD_PATH.read_text(encoding="utf-8"))
    standard_xyz=[float(v) for v in standard["standard_first_water"]["tcp_xyz_m"]]
    runtime_pose=[float(v) for v in station.get_end_effector_poses()["left"]]
    runtime_xyz=runtime_pose[:3]; delta=[runtime_xyz[i]-standard_xyz[i] for i in range(3)]
    data={"schema":"task2_runtime_navigation_delta_v1","valid":True,"created_at":datetime.now(timezone.utc).isoformat(),"frame":standard.get("frame","WAIST_YAW_LINK"),"source":"first_water_left_yolo_alignment","standard_file":str(STANDARD_PATH),"standard_first_water_tcp_xyz_m":standard_xyz,"runtime_first_water_tcp_xyz_m":runtime_xyz,"runtime_first_water_tcp_xyzw_m_quat":runtime_pose,"delta_from_standard_m":delta}
    RUNTIME_PATH.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    standard["runtime_first_water"]={"hand":"left","tcp_xyz_m":runtime_xyz,"delta_from_standard_m":delta}
    STANDARD_PATH.write_text(json.dumps(standard,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(f"runtime delta: {[round(v,6) for v in delta]} -> {RUNTIME_PATH}",flush=True)
    return data

def load()->list[float]:
    data=json.loads(RUNTIME_PATH.read_text(encoding="utf-8"))
    if not data.get("valid",True): raise RuntimeError(f"runtime delta无效：{data.get('reason','unknown')}")
    delta=[float(v) for v in data["delta_from_standard_m"]]
    if len(delta)!=3 or not all(math.isfinite(v) for v in delta): raise ValueError("runtime delta必须包含3个有限数值")
    return delta

def mapped_xy(mode:str)->tuple[float,float]:
    dx,dy,_=load()
    if mode=="front": return dx,dy
    if mode=="left_slipper": return -dy,dx
    if mode=="right_slipper": return dy,-dx
    raise ValueError(f"未知delta换算模式：{mode}")

def apply(station,hand:str,mode:str,*,min_move_m:float=.001,max_move_m:float=.15,settle_seconds:float=1.)->None:
    if settle_seconds<0: raise ValueError("settle_seconds不能为负数")
    for axis,value in zip(("x","y"),mapped_xy(mode)):
        if abs(value)>max_move_m: raise RuntimeError(f"delta {hand}/{axis} {value:+.3f}m超过{max_move_m:.3f}m限制")
        if abs(value)>=min_move_m:
            print(f"delta align {hand} TCP {axis.upper()} {value:+.3f}m ({mode})",flush=True)
            move_relative(station,hand,axis,value)
            if settle_seconds: time.sleep(settle_seconds)
