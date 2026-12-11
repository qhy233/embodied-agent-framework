#!/usr/bin/env python3
"""VLM RGB-D blue-bag-handle grasp using a selectable camera and Direct hand."""
from __future__ import annotations
import argparse, json, math, sys, time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
import cv2, numpy as np

HERE=Path(__file__).resolve(); PIPELINE_ROOT=HERE.parents[1]; GRASP_ROOT=PIPELINE_ROOT.parent; AGENT_ROOT=GRASP_ROOT.parent
ROS_PYTHON=Path("/opt/ros/jazzy/lib/python3.12/site-packages")
if ROS_PYTHON.is_dir() and str(ROS_PYTHON) not in sys.path: sys.path.append(str(ROS_PYTHON))
DIRECT_ROOT=GRASP_ROOT/"controllers"/"direct_based"
for p in (AGENT_ROOT,DIRECT_ROOT):
    if str(p) not in sys.path: sys.path.insert(0,str(p))
from direct_station import DirectStation
from grasp.perception import Deprojector
from grasp.vision.common import CalibrationCheckedCamera, HeadCameraConfig, RosRgbdCamera, RosWristCamera, WristCameraConfig
from grasp.vision.vlm_based_object import BlueBagHandleDetector

CALIBRATION_DIR=GRASP_ROOT/"perception"/"config"; DEFAULT_CONFIG=DIRECT_ROOT/"configuration.toml"
DEFAULT_OUTPUT=PIPELINE_ROOT/"runs"/"vlm_direct_blue_bag_handle"
CAMERAS={
 "left":WristCameraConfig("left","/realcam_left_hand/realcam_left_hand/color/image_rect_raw","/realcam_left_hand/realcam_left_hand/aligned_depth_to_color/image_raw","/realcam_left_hand/realcam_left_hand/color/camera_info",0.001,10.0),
 "right":WristCameraConfig("right","/realcam_right_hand/realcam_right_hand/color/image_rect_raw","/realcam_right_hand/realcam_right_hand/aligned_depth_to_color/image_raw","/realcam_right_hand/realcam_right_hand/color/camera_info",0.001,10.0),
 "head":HeadCameraConfig(),
}

def args(argv=None):
 p=argparse.ArgumentParser(description=__doc__); p.add_argument("--camera",choices=CAMERAS,default="left"); p.add_argument("--hand",choices=("left","right","auto"),default="auto")
 p.add_argument("--machine-id",type=int,default=24); p.add_argument("--calibration",type=Path); p.add_argument("--config",type=Path,default=DEFAULT_CONFIG)
 p.add_argument("--min-points",type=int,default=5); p.add_argument("--max-points",type=int,default=10); p.add_argument("--gripper-length-m",type=float,default=.175)
 p.add_argument("--timeout",type=float,default=60); p.add_argument("--settle-seconds",type=float,default=1); p.add_argument("--gripper-close-value",type=float,default=1)
 p.add_argument("--motion-order",choices=("yz-x","xy-z"),default="yz-x",help="TCP motion order: Y/Z then X (default), or X/Y then Z")
 p.add_argument("--output-dir",type=Path,default=DEFAULT_OUTPUT); p.add_argument("--execute",action="store_true"); a=p.parse_args(argv)
 if not 1<=a.min_points<=a.max_points<=10: p.error("require 1 <= min-points <= max-points <= 10")
 return a

def compensate(point,q,length):
 x,y,z,w=map(float,q); n=math.sqrt(x*x+y*y+z*z+w*w); x,y,z,w=(v/n for v in (x,y,z,w))
 axis=[2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)]
 return [float(v)+length*d for v,d in zip(point,axis)],axis

def targets(current,xyz,motion_order):
 final=[xyz[0],xyz[1],xyz[2],*current[3:]]
 if motion_order=="yz-x": return [current[0],xyz[1],xyz[2],*current[3:]],final,"Y/Z","X"
 if motion_order=="xy-z": return [xyz[0],xyz[1],current[2],*current[3:]],final,"X/Y","Z"
 raise ValueError(f"unsupported motion order: {motion_order}")

def center_out_candidates(points):
 """Prefer accessible lower-middle vertical strap locations."""
 depths=[float(point["depth_m"]) for point in points]
 edges=[float(point.get("blue_edge_distance_px",0)) for point in points]
 min_depth,max_depth=(min(depths),max(depths)) if depths else (0.0,0.0)
 max_edge=max(edges,default=1.0) or 1.0
 ys=[float(point["center_px"][1]) for point in points]
 min_y,max_y=(min(ys),max(ys)) if ys else (0.0,0.0)
 def quality(point):
  depth_score=1.0-(float(point["depth_m"])-min_depth)/max(1e-6,max_depth-min_depth)
  fullness=min(1.0,float(point.get("blue_edge_distance_px",0))/max_edge)
  relative_y=(float(point["center_px"][1])-min_y)/max(1e-6,max_y-min_y)
  # Peak at 70% down the candidate span; decrease smoothly toward either end.
  lower_mid_score=max(0.0,1.0-abs(relative_y-.70)/.45)
  score=.40*float(point.get("vertical_score",0))+.25*lower_mid_score+.10*float(point.get("endpoint_score",0))+.15*fullness+.10*depth_score
  point["relative_vertical_position"]=float(relative_y)
  point["lower_mid_score"]=float(lower_mid_score)
  point["grasp_quality_score"]=float(score)
  return score
 ordered=sorted(points,key=lambda point:(-quality(point),int(point["rank"])))
 return [{**point,"attempt_priority":priority}
         for priority,point in enumerate(ordered,1)]

def draw(rgb,detections,out):
 bgr=cv2.cvtColor(np.asarray(rgb),cv2.COLOR_RGB2BGR)
 for detection in detections:
  handle_rank=detection.get("handle_rank",1); x1,y1,x2,y2=detection["bbox_xyxy"]; cv2.rectangle(bgr,(x1,y1),(x2,y2),(0,200,255),3)
  cv2.putText(bgr,"H"+str(handle_rank),(x1,max(24,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,200,255),2)
  for p in detection["grasp_candidates"]:
   u,v=p["center_px"]; cv2.circle(bgr,(u,v),7,(0,220,0),-1); cv2.putText(bgr,f"H{handle_rank}P{p['rank']}",(u+8,v+5),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,220,0),2)
 cv2.imwrite(str(out),bgr)

def main(argv=None, *, station=None):
 a=args(argv); run=a.output_dir.resolve()/datetime.now().strftime("%Y%m%d_%H%M%S_%f"); run.mkdir(parents=True); result_path=run/"result.json"
 calibration=(a.calibration or CALIBRATION_DIR/f"camera_calibration_{a.machine_id}.json").resolve()
 controller_mode="all" if a.execute else "pose"; hands=("left","right") if a.hand=="auto" else (a.hand,)
 station_context=nullcontext(station) if station is not None else DirectStation(controller_mode,timeout=a.timeout,config_path=a.config.resolve())
 with station_context as station:
  deprojector=Deprojector(station.station,calibration,a.camera); config=CAMERAS[a.camera]
  camera=CalibrationCheckedCamera(RosWristCamera(config) if a.camera in ("left","right") else RosRgbdCamera(config),deprojector.image_size)
  rgb,depth,_=camera.snapshot(); visual=BlueBagHandleDetector().detect(rgb,depth,min_points=a.min_points,max_points=a.max_points)
  if not visual["detections"]: summary={"status":"not_detected","camera":a.camera,"hand":a.hand,"vision":visual,"robot_motion_sent":False}; result_path.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n"); print(json.dumps(summary,ensure_ascii=False,indent=2)); return 2
  draw(rgb,visual["detections"],run/"detection.jpg")
  usable_detections=[d for d in visual["detections"] if d["has_minimum_candidates"]]
  if not usable_detections:
   summary={"status":"insufficient_candidates","camera":a.camera,"requested_hand":a.hand,"vision":visual,"required_min_points":a.min_points,"robot_motion_sent":False}; result_path.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n"); print(json.dumps(summary,ensure_ascii=False,indent=2)); return 4
  poses=station.get_end_effector_poses(); options=[]; rejected=[]
  attempt_order=[]
  for detection in usable_detections:
   handle_rank=detection.get("handle_rank",1)
   handle_points=[{**point,"handle_rank":handle_rank} for point in center_out_candidates(detection["grasp_candidates"])]
   attempt_order.extend(handle_points)
  for point in attempt_order:
   point_options=[]
   u,v=point["center_px"]; raw=deprojector.deproject([u,v,point["depth_m"]],face_target=False); raw_xyz=list(map(float,raw[:3]))
   for hand in hands:
    current=list(map(float,poses[hand])); xyz,axis=compensate(raw_xyz,current[3:],a.gripper_length_m); first,final,first_axes,final_axis=targets(current,xyz,a.motion_order)
    ok=station.check_tcp_reachability(hand,first) and station.check_tcp_reachability(hand,final)
    item={"hand":hand,"point":point,"raw_target_xyz":raw_xyz,"target_xyz":xyz,"hand_z_axis":axis,"motion_order":a.motion_order,"first_motion_axes":first_axes,"final_motion_axis":final_axis,"first_target":first,"final_target":final,"current_pose":current,"motion_distance":math.dist(current[:3],xyz)}
    (point_options if ok else rejected).append(item)
   if point_options:
    # The current middle-out point is usable. For --hand auto, choose the
    # shorter motion between hands; do not fall through to lower-priority points.
    options.extend(point_options)
    break
  if not options: summary={"status":"unreachable","camera":a.camera,"requested_hand":a.hand,"vision":visual,"rejected":rejected,"robot_motion_sent":False}; result_path.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n"); print(json.dumps(summary,ensure_ascii=False,indent=2)); return 3
  selected=min(options,key=lambda x:x["motion_distance"]); summary={"status":"detected","camera":a.camera,"requested_hand":a.hand,"selected_hand":selected["hand"],"vision":visual,"attempt_order":[{"handle_rank":p["handle_rank"],"vision_rank":p["rank"],"attempt_priority":p["attempt_priority"],"center_px":p["center_px"]} for p in attempt_order],"selected":selected,"annotated_image":str(run/"detection.jpg"),"robot_motion_sent":False}; result_path.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n"); print(json.dumps(summary,ensure_ascii=False,indent=2))
  if not a.execute: return 0
  hand=selected["hand"]; station.control_gripper("open",hand); time.sleep(a.settle_seconds)
  if not station.move_tcp(hand,selected["first_target"],check_reachability=False): raise RuntimeError(f"{selected['first_motion_axes']} motion failed")
  time.sleep(a.settle_seconds)
  if not station.move_tcp(hand,selected["final_target"],check_reachability=False): raise RuntimeError(f"{selected['final_motion_axis']} motion failed")
  time.sleep(a.settle_seconds); station.control_gripper("set",hand,a.gripper_close_value); summary["status"]="grasped"; summary["robot_motion_sent"]=True; result_path.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
 return 0
if __name__=="__main__": raise SystemExit(main())
