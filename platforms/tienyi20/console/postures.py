"""Saved posture stages: explicit waypoints, MoveIt arms and quintic body stages.

Angles are radians. Saved legs are motor [51,52]; model angles are [52,51-52].
URDF supplies timing reference velocities only, not collision or IK decisions.
"""
import copy
import json
import math
from pathlib import Path

import pinocchio as pin

from core import GROUPS, pose_path
from leg_coordinates import motors_to_model


JOINT_NAMES = {
    "head": ["head_roll_joint", "head_pitch_joint", "head_yaw_joint"],
    "waist": ["body_yaw_joint", "waist_pitch_joint"],
    "leg": ["first_leg_pitch_joint", "second_leg_pitch_joint"],
    "left_arm": [part+"_l_joint" for part in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch", "elbow_yaw", "wrist_pitch", "wrist_roll")],
    "right_arm": [part+"_r_joint" for part in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch", "elbow_yaw", "wrist_pitch", "wrist_roll")],
}
ARMS = ("left_arm", "right_arm")
BODY = ("head", "waist", "leg")


def quintic(u):
    """Normalized position/velocity/acceleration; zero endpoint derivatives."""
    return u**3*(10-15*u+6*u*u), 30*u*u*(1-u)**2, 60*u*(1-u)*(1-2*u)


class PosturePlanner:
    def __init__(self, settings, pose_dir):
        self.settings = settings
        self.pose_dir = Path(pose_dir)
        self.model = pin.buildModelFromUrdf(str(Path(__file__).with_name("tianyi2.0_urdf_with_hands.urdf")))
        self.references = {}
        for group, names in JOINT_NAMES.items():
            joints = [self.model.joints[self.model.getJointId(n)] for n in names]
            self.references[group] = [float(self.model.velocityLimit[j.idx_v]) for j in joints]

    def duration(self, start, target, scale):
        travel = [abs(b-a)/v for g in target
                  for a,b,v in zip(start[g],target[g],self.references[g])]
        travel.extend(abs(b-a)/v for a,b,v in zip(
            motors_to_model(start["leg"]),motors_to_model(target["leg"]),self.references["leg"]))
        return 1.875*max(travel,default=0.)/scale

    def plan(self, current, *, alias=None, file=None):
        file = self.settings["aliases"][alias]["file"] if alias is not None else file
        pose = json.loads(pose_path(self.pose_dir,file).read_text())
        scale = float(self.settings["speed_scale"])
        if not math.isfinite(scale) or not 0 < scale <= 1:
            raise ValueError("MoveIt速度比例须在 (0,1] 内")
        target = {g:list(pose[g]) if g in pose else list(current[g]) for g in GROUPS}
        entry = self.settings["aliases"][alias] if alias is not None else {}
        # via is a required sequence when configured, never an optional shortcut.
        previous, waypoints = copy.deepcopy(current), []
        for name in entry.get("via", []):
            p = json.loads(pose_path(self.pose_dir, self.settings["aliases"][name]["file"]).read_text())
            previous = {g:list(p[g]) if g in p else previous[g] for g in GROUPS}
            waypoints.append(previous)
        waypoints.append(target)
        order = entry.get("stage_order", self.settings["stage_order"])
        if list(order) not in (["arms", "body"], ["body", "arms"]):
            raise ValueError("stage_order须明确指定arms/body顺序")
        previous, stages = current, []
        for waypoint in waypoints:
            for kind in order:
                groups = ARMS if kind == "arms" else BODY
                stage_target = {g:waypoint[g] if g in groups else previous[g] for g in GROUPS}
                changed = [g for g in groups if any(abs(b-a)>1e-12 for a,b in zip(previous[g],stage_target[g]))]
                if not changed:
                    continue
                stages.append({"kind":kind,"groups":changed,"start":previous,"target":stage_target,
                               "estimated_duration_s":self.duration(previous,stage_target,scale)})
                previous = stage_target
        selected = {"name":("via" if entry.get("via") else "direct")+"_"+order[0]+"_first",
                    "stages":stages,"estimated_duration_s":sum(s["estimated_duration_s"] for s in stages)}
        for stage in selected["stages"]:
            if stage["kind"] == "arms":
                # Submit the semantic endpoint; do not constrain MoveIt with interpolated joints.
                stage["moveit"] = {"motion_mode":"dual_arm",
                                  "left_target_joints":stage["target"]["left_arm"],
                                  "right_target_joints":stage["target"]["right_arm"],
                                  "vel_scale":scale,"acc_scale":scale*scale,
                                  "timeout":self.settings["moveit_timeout_s"]}
                continue
            duration = stage["estimated_duration_s"]
            count = max(1,math.ceil(duration*self.settings["control_hz"]))
            dt = duration/count
            stage["frames"] = []
            previous = stage["start"]
            for i in range(1,count+1):
                s,_,_ = quintic(i/count)
                values = {g:[a+(b-a)*s for a,b in zip(stage["start"][g],stage["target"][g])] for g in stage["groups"]}
                action = {g:{"position":q} for g,q in values.items()}
                # Installed station accepts waist velocity arrays. Head and leg actions
                # accept positions; their interpolation is paced by this shared clock.
                if "waist" in values:
                    action["waist"]["velocity"] = [abs(b-a)/dt for a,b in zip(previous["waist"],values["waist"])]
                stage["frames"].append({"dt_s":dt,"action":action})
                previous = values
        return {"alias":alias,"file":file,"speed_scale":scale,"path":selected["name"],
                "estimated_duration_s":sum(s['estimated_duration_s'] for s in selected['stages']),
                "stages":selected["stages"],"target":target,
                "hands":{side:pose[side+"_hand"] for side in ("left","right") if side+"_hand" in pose},
                "backend":"xrocs_moveit", "planning_checked":False}

    @staticmethod
    def preview(plan):
        result = {k:v for k,v in plan.items() if k!="stages"}
        result["stages"] = [{k:v for k,v in s.items() if k!="frames"} for s in plan["stages"]]
        for public,stage in zip(result["stages"],plan["stages"]):
            if "frames" in stage:
                public["samples"] = len(stage["frames"])
        result["preview_basis"] = "Requested endpoints and body interpolation; not a MoveIt trajectory or collision verdict"
        result["arm_timing"] = "MoveIt"
        return result
