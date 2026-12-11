"""Shared actions for Direct Task 2 pipelines."""
from __future__ import annotations
from dataclasses import dataclass
import time
from typing import Optional, Sequence
from grasp.controllers.direct_based.direct_station import DirectStation, json_pose_action, load_json_pose, print_action, resolve_json_pose_path
from state_machine.direct.tcp_utils import wait_for_target

@dataclass(frozen=True)
class Action:
    kind:str; name:str=""; hand:str=""; axis:str=""; meters:float=0.; ratio:Optional[float]=None

def validate(actions:Sequence[Action])->None:
    for action in actions:
        if action.kind=="pose":
            path=resolve_json_pose_path(("task2",action.name))
            if not path.is_file(): raise RuntimeError(f"JSON位姿不存在：{path}")
            json_pose_action(load_json_pose(path))
        elif action.kind=="tcp":
            if action.hand not in {"left","right"} or action.axis not in "xyz": raise ValueError("TCP action无效")
            if abs(action.meters)>.60: raise ValueError("TCP单步位移超过0.60m")
        elif action.kind=="gripper":
            if action.hand not in {"left","right","both"}: raise ValueError("gripper hand无效")
            if action.name not in {"open","close","set"}: raise ValueError("gripper action无效")
            if action.name=="set" and action.ratio is None: raise ValueError("set需要ratio")

def move_relative(station:DirectStation,hand:str,axis:str,meters:float,tolerance_m:float=.01)->None:
    target=[float(v) for v in station.get_end_effector_poses()[hand]]; target["xyz".index(axis)]+=meters
    if not station.move_tcp(hand,target): raise RuntimeError(f"Direct TCP {hand}/{axis} {meters:+.3f}m失败")
    wait_for_target(station,hand,target,axes="xyz",tolerance_m=tolerance_m,timeout_s=station.timeout)

def run_actions(actions:Sequence[Action],*,station:DirectStation|None,execute:bool,settle_seconds:float=0.)->None:
    if settle_seconds<0: raise ValueError("settle_seconds不能为负数")
    validate(actions)
    for index,action in enumerate(actions,1):
        print(f"[{index}/{len(actions)}] {action}",flush=True)
        if action.kind=="pose":
            path=resolve_json_pose_path(("task2",action.name)); pose=load_json_pose(path)
            direct,arms,speed=json_pose_action(pose); display=dict(direct)
            if arms: display["arm"]={"position":arms,"configured_speed":speed}
            print_action(display)
            if execute: station.move_to_json_pose(pose)
        elif action.kind=="tcp":
            print_action({"tcp_relative":{"hand":action.hand,"axis":action.axis,"meters":action.meters}})
            if execute: move_relative(station,action.hand,action.axis,action.meters)
        else:
            target=action.ratio if action.ratio is not None else (0. if action.name=="open" else 1.)
            print_action({"hand":{"position":{action.hand:[target]}}})
            if execute:
                if action.ratio is not None: station.control_gripper("set",action.hand,value=action.ratio)
                else: station.control_gripper(action.name,action.hand)
        if execute and settle_seconds: time.sleep(settle_seconds)
