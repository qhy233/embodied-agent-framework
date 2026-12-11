"""Detect a yellow bag and return its bounding-box geometric center."""
from __future__ import annotations
from typing import Any
import numpy as np
from .detector import VlmObjectDetector

DEFAULT_TARGET="完整的黄色或橙黄色软包包体"

def _center_depth(depth,u,v,radius):
 h,w=depth.shape;y0,y1=max(0,v-radius),min(h,v+radius+1);x0,x1=max(0,u-radius),min(w,u+radius+1)
 patch=depth[y0:y1,x0:x1];yy,xx=np.ogrid[y0:y1,x0:x1];disk=(xx-u)**2+(yy-v)**2<=radius**2;values=patch[disk&np.isfinite(patch)&(patch>=.20)];support=float(values.size/max(1,np.count_nonzero(disk)))
 if values.size<12:return None,support,None
 median=float(np.median(values));return median,support,float(np.median(np.abs(values-median)))

class YellowBagCenterDetector:
 def __init__(self,*,vlm:VlmObjectDetector|None=None,**kwargs:Any):self.vlm=vlm or VlmObjectDetector(**kwargs)
 def detect(self,rgb_image:Any,depth_image_m:Any,*,target=DEFAULT_TARGET):
  rgb=np.asarray(rgb_image);depth=np.asarray(depth_image_m,dtype=np.float32)
  if rgb.ndim!=3 or rgb.shape[2]!=3 or depth.shape!=rgb.shape[:2]:raise ValueError("RGB and aligned depth shapes do not match")
  raw=self.vlm.detect(rgb,depth,targets=[target],nearest_only=False,max_boxes_per_target=4,extra_instructions=("只框完整的黄色或橙黄色软包包体，每个包分别输出一个紧框。框应覆盖包的主体外轮廓，不要只框弹力绳、织带、提手、包边、标签或局部折痕。不要框黄色衣物、地毯、灯光反射、行李箱、机器人、人物或背景。"))
  detections=[];rejected=[]
  for item in raw.get(target,[]):
   x1,y1,x2,y2=map(int,item["bbox"]);u=int(round((x1+x2)/2));v=int(round((y1+y2)/2));radius=max(6,min(20,int(round(.06*min(x2-x1,y2-y1)))));depth_m,support,spread=_center_depth(depth,u,v,radius)
   base={"label":"黄色包包体","bbox_xyxy":[x1,y1,x2,y2],"center_px":[u,v],"confidence":float(item["confidence"]),"point_source":"vlm_bbox_geometric_center","depth_radius_px":radius,"depth_support_ratio":support,"depth_spread_m":spread}
   if depth_m is None:rejected.append({**base,"reason":"center_depth_missing"});continue
   if support<.55:rejected.append({**base,"depth_m":depth_m,"reason":"center_depth_support_low"});continue
   if spread is None or spread>.035:rejected.append({**base,"depth_m":depth_m,"reason":"center_depth_unstable"});continue
   detections.append({**base,"depth_m":depth_m,"geometric_center":True,"bbox_area_px":int(max(0,x2-x1)*max(0,y2-y1))})
  detections.sort(key=lambda item:(float(item["depth_m"]),-int(item["bbox_area_px"]),-float(item["confidence"])))
  for rank,item in enumerate(detections,1):item["bag_rank"]=rank
  return {"image_size":{"width":int(rgb.shape[1]),"height":int(rgb.shape[0])},"target":target,"selection_status":"nearest_valid_bag_center" if detections else "not_detected","vlm_boxes":[list(item["bbox"]) for item in raw.get(target,[])],"detections":detections,"rejected":rejected}

# Preserve existing imports and StateMachine registration.
YellowBagDarkStrapDetector=YellowBagCenterDetector
YellowBagHandleDetector=YellowBagCenterDetector
