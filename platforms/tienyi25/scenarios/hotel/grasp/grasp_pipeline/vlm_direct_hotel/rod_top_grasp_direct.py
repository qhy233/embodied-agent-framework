#!/usr/bin/env python3
"""Selectable-camera/hand grasp of a suitcase telescopic-rod top grip."""
from __future__ import annotations
import argparse,json,math,sys,time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
import cv2,numpy as np
HERE=Path(__file__).resolve(); PIPELINE_ROOT=HERE.parents[1]; GRASP_ROOT=PIPELINE_ROOT.parent; AGENT_ROOT=GRASP_ROOT.parent; DIRECT_ROOT=GRASP_ROOT/"controllers"/"direct_based"; ROS_PYTHON=Path("/opt/ros/jazzy/lib/python3.12/site-packages")
if ROS_PYTHON.is_dir() and str(ROS_PYTHON) not in sys.path:sys.path.append(str(ROS_PYTHON))
for p in (AGENT_ROOT,DIRECT_ROOT):
 if str(p) not in sys.path:sys.path.insert(0,str(p))
from direct_station import DirectStation
from grasp.perception import Deprojector
from grasp.vision.common import CalibrationCheckedCamera,HeadCameraConfig,RosRgbdCamera,RosWristCamera,WristCameraConfig
from grasp.vision.vlm_based_object.rod_top import RodTopDetector
CAMERAS={"head":HeadCameraConfig(),"left":WristCameraConfig("left","/realcam_left_hand/realcam_left_hand/color/image_rect_raw","/realcam_left_hand/realcam_left_hand/aligned_depth_to_color/image_raw","/realcam_left_hand/realcam_left_hand/color/camera_info",.001,10.),"right":WristCameraConfig("right","/realcam_right_hand/realcam_right_hand/color/image_rect_raw","/realcam_right_hand/realcam_right_hand/aligned_depth_to_color/image_raw","/realcam_right_hand/realcam_right_hand/color/camera_info",.001,10.)}
CALIBRATION_DIR=GRASP_ROOT/"perception"/"config"; DEFAULT_CONFIG=DIRECT_ROOT/"configuration.toml"; DEFAULT_OUTPUT=PIPELINE_ROOT/"runs"/"vlm_direct_rod_top"
def args(argv=None):
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--camera",choices=CAMERAS,default="head");p.add_argument("--hand",choices=("left","right"),required=True);p.add_argument("--machine-id",type=int,default=36);p.add_argument("--calibration",type=Path);p.add_argument("--config",type=Path,default=DEFAULT_CONFIG);p.add_argument("--gripper-length-m",type=float,default=.175);p.add_argument("--timeout",type=float,default=60);p.add_argument("--settle-seconds",type=float,default=1);p.add_argument("--gripper-close-value",type=float,default=1);p.add_argument("--output-dir",type=Path,default=DEFAULT_OUTPUT);p.add_argument("--execute",action="store_true");p.add_argument("--plan-only",action="store_true");return p.parse_args(argv)
def compensate(point,q,length):
 x,y,z,w=map(float,q);n=math.sqrt(x*x+y*y+z*z+w*w);x,y,z,w=(v/n for v in (x,y,z,w));axis=[2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)];return [float(v)+length*d for v,d in zip(point,axis)],axis
def rotate(q):x,y,z,w=map(float,q);return [y,-x,w,-z]
def write(path,data):path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n");print(json.dumps(data,ensure_ascii=False,indent=2))
def draw(rgb,vision,path):
 bgr=cv2.cvtColor(np.asarray(rgb),cv2.COLOR_RGB2BGR)
 for d in vision["detections"]:
  x1,y1,x2,y2=d["bbox_xyxy"];cv2.rectangle(bgr,(x1,y1),(x2,y2),(0,220,255),3)
  for p in d["grasp_candidates"]:u,v=p["point_px"];cv2.circle(bgr,(u,v),7,(0,220,0),-1);cv2.putText(bgr,str(p["point_rank"]),(u+8,v+5),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,220,0),2)
 cv2.imwrite(str(path),bgr)
def main(argv=None,*,station=None):
 a=args(argv);run=a.output_dir.resolve()/datetime.now().strftime("%Y%m%d_%H%M%S_%f");run.mkdir(parents=True);result=run/"result.json";cal=(a.calibration or CALIBRATION_DIR/f"camera_calibration_{a.machine_id}.json").resolve()
 station_context=nullcontext(station) if station is not None else DirectStation("all" if a.execute else "pose",timeout=a.timeout,config_path=a.config.resolve())
 with station_context as station:
  dep=Deprojector(station.station,cal,a.camera);cfg=CAMERAS[a.camera];cam=CalibrationCheckedCamera(RosRgbdCamera(cfg) if a.camera=="head" else RosWristCamera(cfg),dep.image_size);rgb,depth,_=cam.snapshot();vision=RodTopDetector().detect(rgb,depth);cv2.imwrite(str(run/"camera.jpg"),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR));draw(rgb,vision,run/"detection.jpg")
  if not vision["detections"]:write(result,{"status":"not_detected","camera":a.camera,"hand":a.hand,"vision":vision,"robot_motion_sent":False});return 2
  current=list(map(float,station.get_end_effector_poses()[a.hand]));attempts=[];plan=None
  for d in vision["detections"]:
   for p in d["grasp_candidates"]:
    u,v=p["point_px"];raw=list(map(float,dep.deproject([u,v,p["depth_m"]],face_target=False)[:3]))
    for roll,q in ((0,current[3:]),(180,rotate(current[3:]))):
     xyz,axis=compensate(raw,q,a.gripper_length_m);y=[current[0],xyz[1],current[2],*q];xz=[xyz[0],xyz[1],xyz[2],*q];yok=bool(station.check_tcp_reachability(a.hand,y));xzok=bool(station.check_tcp_reachability(a.hand,xz));item={"side_priority_rank":d["side_priority_rank"],"point_rank":p["point_rank"],"point_px":p["point_px"],"orientation_roll_deg":roll,"raw_target_xyz":raw,"target_xyz":xyz,"hand_z_axis":axis,"y_target":y,"xz_target":xz,"y_reachable":yok,"xz_reachable":xzok};attempts.append(item)
     if yok and xzok:plan=item;break
    if plan:break
   if plan:break
  summary={"status":"plan_only" if plan and a.plan_only else "grasp_ready" if plan else "unreachable","camera":a.camera,"hand":a.hand,"vision":vision,"plan":plan,"candidate_attempts":attempts,"annotated_image":str(run/"detection.jpg"),"robot_motion_sent":False};write(result,summary)
  if not plan:return 3
  if a.plan_only or not a.execute:return 0
  station.control_gripper("open",a.hand);time.sleep(a.settle_seconds);station.move_tcp(a.hand,plan["y_target"],check_reachability=False);time.sleep(a.settle_seconds);station.move_tcp(a.hand,plan["xz_target"],check_reachability=False);time.sleep(a.settle_seconds);station.control_gripper("set",a.hand,a.gripper_close_value);summary["status"]="grasped";summary["robot_motion_sent"]=True;write(result,summary)
 return 0
if __name__=="__main__":raise SystemExit(main())
