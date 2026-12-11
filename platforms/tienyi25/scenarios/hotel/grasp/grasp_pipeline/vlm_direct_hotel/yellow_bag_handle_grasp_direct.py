#!/usr/bin/env python3
"""Detect a yellow bag and grasp the geometric center of its VLM box."""
from __future__ import annotations
import argparse,json,math,sys,time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
import cv2,numpy as np

HERE=Path(__file__).resolve();PIPELINE_ROOT=HERE.parents[1];GRASP_ROOT=PIPELINE_ROOT.parent;AGENT_ROOT=GRASP_ROOT.parent;DIRECT_ROOT=GRASP_ROOT/"controllers"/"direct_based";ROS_PYTHON=Path("/opt/ros/jazzy/lib/python3.12/site-packages")
if ROS_PYTHON.is_dir() and str(ROS_PYTHON) not in sys.path:sys.path.append(str(ROS_PYTHON))
for root in (AGENT_ROOT,DIRECT_ROOT):
 if str(root) not in sys.path:sys.path.insert(0,str(root))
from direct_station import DirectStation
from grasp.perception import Deprojector
from grasp.vision.common import CalibrationCheckedCamera,RosRgbdCamera,RosWristCamera
from grasp.vision.vlm_based_object.yellow_bag_handle import YellowBagCenterDetector
from grasp.grasp_pipeline.vlm_direct_hotel.blue_bag_handle_grasp_direct import CAMERAS,compensate,targets

CALIBRATION_DIR=GRASP_ROOT/"perception"/"config";DEFAULT_CONFIG=DIRECT_ROOT/"configuration.toml";DEFAULT_OUTPUT=PIPELINE_ROOT/"runs"/"vlm_direct_yellow_bag_center"

def args(argv=None):
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--camera",choices=CAMERAS,default="right");p.add_argument("--hand",choices=("left","right","auto"),default="right");p.add_argument("--machine-id",type=int,default=36);p.add_argument("--calibration",type=Path);p.add_argument("--config",type=Path,default=DEFAULT_CONFIG);p.add_argument("--gripper-length-m",type=float,default=.175);p.add_argument("--timeout",type=float,default=60);p.add_argument("--settle-seconds",type=float,default=1);p.add_argument("--gripper-close-value",type=float,default=1);p.add_argument("--motion-order",choices=("yz-x","xy-z"),default="yz-x");p.add_argument("--output-dir",type=Path,default=DEFAULT_OUTPUT);p.add_argument("--min-points",type=int,default=1);p.add_argument("--max-points",type=int,default=1);p.add_argument("--plan-only",action="store_true");p.add_argument("--execute",action="store_true");a=p.parse_args(argv)
 if not 1<=a.min_points<=10 or not 1<=a.max_points<=10:p.error("min-points and max-points must be in [1,10]")
 return a

def write(path,data):path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n");print(json.dumps(data,ensure_ascii=False,indent=2),flush=True)
def draw(rgb,vision,path):
 bgr=cv2.cvtColor(np.asarray(rgb),cv2.COLOR_RGB2BGR)
 for d in vision["detections"]:
  x1,y1,x2,y2=d["bbox_xyxy"];u,v=d["center_px"];cv2.rectangle(bgr,(x1,y1),(x2,y2),(0,220,255),3);cv2.drawMarker(bgr,(u,v),(0,255,0),cv2.MARKER_CROSS,24,3);cv2.circle(bgr,(u,v),12,(0,255,0),2);cv2.putText(bgr,f"BAG CENTER {d['bag_rank']}",(u+15,v-10),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,0),2)
 cv2.imwrite(str(path),bgr)

def main(argv=None,*,station=None):
 a=args(argv);run=a.output_dir.resolve()/datetime.now().strftime("%Y%m%d_%H%M%S_%f");run.mkdir(parents=True);result=run/"result.json";cal=(a.calibration or CALIBRATION_DIR/f"camera_calibration_{a.machine_id}.json").resolve();context=nullcontext(station) if station is not None else DirectStation("all" if a.execute else "pose",timeout=a.timeout,config_path=a.config.resolve())
 with context as active:
  dep=Deprojector(active.station,cal,a.camera);cfg=CAMERAS[a.camera];camera=CalibrationCheckedCamera(RosWristCamera(cfg) if a.camera in ("left","right") else RosRgbdCamera(cfg),dep.image_size);rgb,depth,_=camera.snapshot();vision=YellowBagCenterDetector().detect(rgb,depth);cv2.imwrite(str(run/"camera.jpg"),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR));draw(rgb,vision,run/"detection.jpg")
  if not vision["detections"]:write(result,{"status":"not_detected","camera":a.camera,"requested_hand":a.hand,"vision":vision,"robot_motion_sent":False});return 2
  poses=active.get_end_effector_poses();hands=("left","right") if a.hand=="auto" else (a.hand,);attempts=[];selected=None
  for detection in vision["detections"]:
   u,v=detection["center_px"];raw=list(map(float,dep.deproject([u,v,detection["depth_m"]],face_target=False)[:3]))
   for hand in hands:
    current=list(map(float,poses[hand]));xyz,axis=compensate(raw,current[3:],a.gripper_length_m);first,final,first_axes,final_axis=targets(current,xyz,a.motion_order);first_ok=bool(active.check_tcp_reachability(hand,first));final_ok=bool(active.check_tcp_reachability(hand,final));item={"bag_rank":detection["bag_rank"],"hand":hand,"point_source":"vlm_bbox_geometric_center","point_px":detection["center_px"],"depth_m":detection["depth_m"],"raw_target_xyz":raw,"target_xyz":xyz,"hand_z_axis":axis,"motion_order":a.motion_order,"first_motion_axes":first_axes,"final_motion_axis":final_axis,"first_target":first,"final_target":final,"first_reachable":first_ok,"final_reachable":final_ok,"motion_distance":math.dist(current[:3],xyz)};attempts.append(item)
    if first_ok and final_ok and selected is None:selected=item
   if selected is not None:break
  summary={"status":"plan_only" if selected and a.plan_only else "grasp_ready" if selected else "unreachable","camera":a.camera,"requested_hand":a.hand,"vision":vision,"attempts":attempts,"selected":selected,"annotated_image":str(run/"detection.jpg"),"robot_motion_sent":False};write(result,summary)
  if selected is None:return 3
  if a.plan_only or not a.execute:return 0
  hand=selected["hand"];active.control_gripper("open",hand);time.sleep(a.settle_seconds)
  if not active.move_tcp(hand,selected["first_target"],check_reachability=False):raise RuntimeError(f"{selected['first_motion_axes']} motion failed")
  time.sleep(a.settle_seconds)
  if not active.move_tcp(hand,selected["final_target"],check_reachability=False):raise RuntimeError(f"{selected['final_motion_axis']} motion failed")
  time.sleep(a.settle_seconds);active.control_gripper("set",hand,a.gripper_close_value);summary["status"]="grasped";summary["robot_motion_sent"]=True;write(result,summary)
 return 0
if __name__=="__main__":raise SystemExit(main())
