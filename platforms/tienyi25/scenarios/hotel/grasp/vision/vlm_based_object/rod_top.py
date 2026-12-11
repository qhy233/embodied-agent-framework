"""Detect suitcase telescopic-rod top grips and interior grasp points."""
from __future__ import annotations
from typing import Any
import cv2
import numpy as np
from .detector import VlmObjectDetector

DEFAULT_TARGET="从行李箱侧边或背侧向箱体外伸出的完整伸缩拉杆机构（单杆或双杆）"
POINT_FRACTIONS=(.50,.40,.60,.30,.70)

def _brown_mask(rgb):
 hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
 mask=((hsv[...,0]>=3)&(hsv[...,0]<=32)&(hsv[...,1]>=35)&(hsv[...,2]>=30)).astype(np.uint8)*255
 return cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))

def _brown_axis_points(rgb,bbox):
 """Sample the actual brown component centerline, never the semantic box axis."""
 x1,y1,x2,y2=bbox; roi=_brown_mask(rgb[y1:y2,x1:x2]); count,labels,stats,_=cv2.connectedComponentsWithStats(roi,8)
 if count<=1:return []
 candidates=[]
 for label in range(1,count):
  area=int(stats[label,cv2.CC_STAT_AREA]); w=int(stats[label,cv2.CC_STAT_WIDTH]); h=int(stats[label,cv2.CC_STAT_HEIGHT])
  if area>=30 and max(w,h)>=.35*max(1,max(x2-x1,y2-y1)):candidates.append((area,label))
 if not candidates:return []
 label=max(candidates)[1]; yy,xx=np.nonzero(labels==label); pts=np.column_stack((xx,yy)).astype(np.float32)
 mean=pts.mean(axis=0); _,_,vh=np.linalg.svd(pts-mean,full_matrices=False); axis=vh[0]; projection=(pts-mean)@axis; lo,hi=np.quantile(projection,[.20,.80]); output=[]
 for rank,f in enumerate(POINT_FRACTIONS,1):
  target=lo+(hi-lo)*((f-.20)/.60); band=np.abs(projection-target)<=max(2.,.018*(hi-lo)); selected=pts[band]
  if not len(selected):continue
  u,v=np.median(selected,axis=0); output.append((rank,f,int(round(x1+u)),int(round(y1+v))))
 return output

def _depth(depth,u,v,r=6):
 h,w=depth.shape; y0,y1=max(0,v-r),min(h,v+r+1); x0,x1=max(0,u-r),min(w,u+r+1); patch=depth[y0:y1,x0:x1]; yy,xx=np.ogrid[y0:y1,x0:x1]; disk=(xx-u)**2+(yy-v)**2<=r*r; values=patch[disk&np.isfinite(patch)&(patch>=.20)]; support=float(values.size/max(1,np.count_nonzero(disk)))
 if values.size<8:return None,support,None
 median=float(np.median(values)); return median,support,float(np.median(np.abs(values-median)))

class RodTopDetector:
 def __init__(self,*,vlm:VlmObjectDetector|None=None,**kwargs:Any):self.vlm=vlm or VlmObjectDetector(**kwargs)
 def detect(self,rgb_image:Any,depth_image_m:Any,*,target:str=DEFAULT_TARGET):
  rgb=np.asarray(rgb_image); depth=np.asarray(depth_image_m,dtype=np.float32)
  if rgb.ndim!=3 or depth.shape!=rgb.shape[:2]:raise ValueError("RGB and aligned depth shapes do not match")
  raw=self.vlm.detect(rgb,depth,targets=[target],nearest_only=False,max_boxes_per_target=4,extra_instructions=("检测每个行李箱的完整伸缩拉杆机构，而不是箱体上的固定提手。拉杆可以是单杆或双杆，画面中可以只有一个或多个行李箱。目标必须从行李箱侧边或背侧的轮廓边缘向箱体外部伸出，紧框伸出的长条拉杆以及其远离箱体一端的握持部分。不要框完全位于箱体轮廓内部、箱体表面中间区域或箱体厚度范围内的内嵌提手、侧提手，不要框箱体、机器人、机械臂、人物或背景。每套拉杆分别输出一个紧框。"))
  detections=[]; rejected=[]
  for item in raw.get(target,[]):
   x1,y1,x2,y2=map(int,item["bbox"]); points=[]; brown_points=_brown_axis_points(rgb,(x1,y1,x2,y2))
   for rank,f,u,v in brown_points:
    d,s,spread=_depth(depth,u,v)
    if d is None or s<.5 or spread is None or spread>.025:continue
    points.append({"point_rank":rank,"fraction":f,"point_px":[u,v],"depth_m":d,"depth_support_ratio":s,"depth_spread_m":spread})
   base={"label":"伸出箱体侧边的伸缩拉杆机构","bbox_xyxy":[x1,y1,x2,y2],"bbox_center_x":float((x1+x2)/2),"confidence":float(item["confidence"]),"point_source":"brown_component_pca_centerline"}
   if not points:rejected.append({**base,"reason":"no_stable_interior_point"});continue
   detections.append({**base,"grasp_candidates":points,"representative_depth_m":float(np.median([p["depth_m"] for p in points]))})
  detections.sort(key=lambda d:(-d["bbox_center_x"],d["representative_depth_m"],-d["confidence"]))
  for rank,d in enumerate(detections,1):d["side_priority_rank"]=rank;d["selection"]="rightmost_first_then_reachability"
  return {"image_size":{"width":int(rgb.shape[1]),"height":int(rgb.shape[0])},"target":target,"selection_status":"rightmost_first_candidates" if detections else "not_detected","vlm_boxes":[i["bbox"] for i in raw.get(target,[])],"detections":detections,"rejected":rejected}
