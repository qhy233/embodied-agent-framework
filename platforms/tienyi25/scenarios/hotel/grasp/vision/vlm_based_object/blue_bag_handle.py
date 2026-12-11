"""Recognize the blue handle on an orange bag and return RGB-D grasp points."""
from __future__ import annotations
from typing import Any
import cv2
import numpy as np
from .detector import VlmObjectDetector

DEFAULT_TARGET="橙色包上面的蓝色把手，只框蓝色把手本体"

def _blue_mask(rgb:np.ndarray)->np.ndarray:
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    # Broad blue/cyan range; saturation rejects gray/black background.
    return ((hsv[...,0]>=85)&(hsv[...,0]<=135)&(hsv[...,1]>=70)&(hsv[...,2]>=45))

def _sample(depth,u,v,radius=5):
    h,w=depth.shape; y0,y1=max(0,v-radius),min(h,v+radius+1); x0,x1=max(0,u-radius),min(w,u+radius+1)
    patch=depth[y0:y1,x0:x1]; yy,xx=np.ogrid[y0:y1,x0:x1]; disk=(xx-u)**2+(yy-v)**2<=radius**2
    vals=patch[disk&np.isfinite(patch)&(patch>=.20)]; support=float(vals.size/max(1,np.count_nonzero(disk)))
    if vals.size<5:return None,support,None
    med=float(np.median(vals)); return med,support,float(np.median(np.abs(vals-med)))

def _vertical_segment_mask(mask:np.ndarray)->np.ndarray:
    """Keep blue pixels whose local strap direction is predominantly vertical."""
    source=mask.astype(np.uint8)
    # A vertical strap keeps occupancy above/below a center pixel, whereas a
    # horizontal arc keeps occupancy to its left/right. Compare directional
    # box responses over a neighborhood wider than the strap thickness.
    vertical=cv2.boxFilter(source,cv2.CV_32F,(7,35),normalize=False)
    horizontal=cv2.boxFilter(source,cv2.CV_32F,(35,7),normalize=False)
    return mask&(vertical>=1.18*horizontal)&(vertical>=18)

def _local_orientation(mask:np.ndarray,x:int,y:int,radius:int=14)->tuple[float,float]:
    """Return angle from image X axis and a 0..1 verticality score."""
    y0,y1=max(0,y-radius),min(mask.shape[0],y+radius+1)
    x0,x1=max(0,x-radius),min(mask.shape[1],x+radius+1)
    yy,xx=np.nonzero(mask[y0:y1,x0:x1])
    if xx.size<20:return 0.0,0.0
    coords=np.column_stack((xx.astype(float),yy.astype(float)))
    coords-=coords.mean(axis=0); values,vectors=np.linalg.eigh(coords.T@coords)
    tangent=vectors[:,int(np.argmax(values))]
    dx,dy=abs(float(tangent[0])),abs(float(tangent[1]))
    angle=float(np.degrees(np.arctan2(dy,dx)))
    return angle,float(dy/max(1e-9,np.hypot(dx,dy)))

def _ridge_orientation(ridge:np.ndarray,x:int,y:int,radius:int=34)->tuple[float,float,float]:
    """Estimate tangent from centerline points and report its reliability."""
    yy,xx=np.nonzero(ridge)
    keep=(xx-x)**2+(yy-y)**2<=radius**2
    xx=xx[keep].astype(float); yy=yy[keep].astype(float)
    if xx.size<6:return 0.0,0.0,0.0
    coords=np.column_stack((xx,yy)); coords-=coords.mean(axis=0)
    values,vectors=np.linalg.eigh(coords.T@coords)
    major=float(values[-1]); minor=float(values[0]); tangent=vectors[:,-1]
    dx,dy=abs(float(tangent[0])),abs(float(tangent[1]))
    angle=float(np.degrees(np.arctan2(dy,dx)))
    reliability=float(max(0.0,min(1.0,(major-minor)/max(major,1e-9))))
    return angle,float(dy/max(1e-9,np.hypot(dx,dy))),reliability

def blue_handle_candidates(rgb_image:Any,depth_image_m:Any,bbox_xyxy:tuple[int,int,int,int],*,min_points=5,max_points=10):
    rgb=np.asarray(rgb_image); depth=np.asarray(depth_image_m,dtype=np.float32); blue=_blue_mask(rgb)
    x1,y1,x2,y2=bbox_xyxy
    x1,x2=sorted((int(x1),int(x2))); y1,y2=sorted((int(y1),int(y2)))
    x1,y1,x2,y2=max(0,x1),max(0,y1),min(rgb.shape[1],x2),min(rgb.shape[0],y2)
    if x2<=x1 or y2<=y1:return []
    roi=blue[y1:y2,x1:x2]; candidates=[]
    # U-shaped handles can be slightly taller than wide while their graspable
    # arc still spans the horizontal direction. Treat a substantial horizontal
    # span as horizontal so points cover both sides and the upper arc instead
    # of collapsing onto one vertical leg.
    blue_y,blue_x=np.nonzero(roi)
    if blue_x.size:
        blue_width=int(blue_x.max()-blue_x.min()+1); blue_height=int(blue_y.max()-blue_y.min()+1)
    else:
        blue_width=blue_height=0
    horizontal=blue_width>=0.60*max(1,blue_height)
    # Restrict to the largest blue connected component inside the VLM box so
    # seams and unrelated blue speckles cannot contribute points.
    # A dark/reflective handle is often split into several color fragments.
    # Close only small gaps for component membership, then sample actual blue
    # pixels from the grouped component.
    grouped=cv2.morphologyEx(roi.astype(np.uint8),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17)))
    count,labels,stats,_=cv2.connectedComponentsWithStats(grouped,8)
    if count<=1:return []
    component_id=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA])); roi=roi&(labels==component_id)
    # Distance to the nearest non-blue pixel measures how deeply a pixel lies
    # inside the strap. Candidate points should sit on this medial ridge, not
    # on a color boundary where depth and grasp placement are less reliable.
    center_distance=cv2.distanceTransform(roi.astype(np.uint8),cv2.DIST_L2,5)
    vertical_roi=_vertical_segment_mask(roi)
    # Extract the medial ridge of the complete U-shaped mask. Local maxima of
    # the distance transform lie halfway between the two strap boundaries.
    ridge=(center_distance>=cv2.dilate(center_distance,np.ones((7,7),np.uint8))-.25)&roi&(center_distance>=5.0)
    ridge_y,ridge_x=np.nonzero(ridge)
    if ridge_x.size<min_points:return []
    # Farthest-point sampling spreads points over both legs and the bottom arc,
    # rather than letting one thicker region consume every candidate slot.
    orientations=[_ridge_orientation(ridge,int(x),int(y)) for y,x in zip(ridge_y,ridge_x)]
    local_angles=np.asarray([item[0] for item in orientations]); vertical_scores=np.asarray([item[1]*item[2] for item in orientations]); orientation_reliability=np.asarray([item[2] for item in orientations])
    # Approximate attachment/termination regions by centerline extremities.
    # Clearance is normalized per handle so middle strap locations score high.
    if ridge_x.size:
        extrema=np.asarray([
            [ridge_x[np.argmin(ridge_x)],ridge_y[np.argmin(ridge_x)]],
            [ridge_x[np.argmax(ridge_x)],ridge_y[np.argmax(ridge_x)]],
            [ridge_x[np.argmin(ridge_y)],ridge_y[np.argmin(ridge_y)]],
            [ridge_x[np.argmax(ridge_y)],ridge_y[np.argmax(ridge_y)]],
        ],dtype=float)
        endpoint_clearance=np.min(np.sqrt((ridge_x[:,None]-extrema[None,:,0])**2+(ridge_y[:,None]-extrema[None,:,1])**2),axis=1)
        clearance_scale=max(1.0,float(np.percentile(endpoint_clearance,90)))
        endpoint_scores=np.clip(endpoint_clearance/clearance_scale,0.0,1.0)
    else:
        endpoint_clearance=np.zeros_like(ridge_x,dtype=float); endpoint_scores=np.zeros_like(ridge_x,dtype=float)
    selected=[]
    def add_spread(pool,limit):
        pool=np.asarray(pool,dtype=int)
        while pool.size and len(selected)<limit:
            if not selected:
                nxt=int(pool[np.argmax(center_distance[ridge_y[pool],ridge_x[pool]])])
            else:
                d2=np.min(np.stack([(ridge_x[pool]-ridge_x[i])**2+(ridge_y[pool]-ridge_y[i])**2 for i in selected]),axis=0)
                valid=d2>=18**2
                if not np.any(valid):break
                candidates_pool=pool[valid]; candidate_d2=d2[valid]
                nxt=int(candidates_pool[np.argmax(candidate_d2)])
            selected.append(nxt); pool=pool[pool!=nxt]
    # Reserve most slots for the P2--P3-like near-vertical centerline segments,
    # then use remaining slots to represent the rest of the U shape.
    # Keep extra spatial proposals before depth filtering so a failed sample
    # does not leave a large gap on an otherwise continuous strap segment.
    proposal_limit=max_points*3
    vertical_limit=max(1,int(round(proposal_limit*.7)))
    # Seed the distribution from the most vertical half of the ridge. This is
    # a sampling preference, not a binary rejection threshold.
    threshold=float(np.quantile(vertical_scores,.5)) if vertical_scores.size else 0.0
    add_spread(np.flatnonzero(vertical_scores>=threshold),vertical_limit)
    add_spread(np.arange(len(ridge_x)),proposal_limit)
    for idx in selected:
        local_x=int(ridge_x[idx]); local_y=int(ridge_y[idx]); distance=float(center_distance[local_y,local_x])
        u=x1+local_x; v=y1+local_y
        depth_m,support,spread=_sample(depth,u,v)
        if depth_m is None or support<.45 or spread is None or spread>.025:continue
        if not blue[v,u]:continue
        candidates.append({"rank":len(candidates)+1,"center_px":[int(u),int(v)],"depth_m":depth_m,
            "depth_support_ratio":support,"depth_spread_m":spread,"depth_valid":True,
            "color_valid":bool(blue[v,u]),"blue_edge_distance_px":distance,"local_angle_deg":float(local_angles[idx]),"orientation_reliability":float(orientation_reliability[idx]),"vertical_score":float(vertical_scores[idx]),"endpoint_clearance_px":float(endpoint_clearance[idx]),"endpoint_score":float(endpoint_scores[idx]),"vertical_segment":bool(vertical_scores[idx]>=.75),"selection":"blue_handle_u_centerline"})
        if len(candidates)>=max_points:break
    # A color component can cross an occlusion boundary: in that case valid
    # depth samples form two clearly separated surfaces. Keep the dominant
    # depth surface so a foreground robot part is never mixed into a handle.
    if len(candidates)>=3:
        depths=np.asarray([p["depth_m"] for p in candidates],dtype=np.float32)
        consensus=float(np.median(depths))
        coherent=[p for p in candidates if abs(float(p["depth_m"])-consensus)<=.04]
        if len(coherent)>=min_points:
            candidates=coherent
    for rank,point in enumerate(candidates,1):point["rank"]=rank
    return candidates

def _blue_component_boxes(rgb_image:Any)->list[tuple[int,int,int,int,int]]:
    """Return sizeable blue objects, largest first, as handle fallbacks."""
    mask=_blue_mask(np.asarray(rgb_image)).astype(np.uint8)
    count,_,stats,_=cv2.connectedComponentsWithStats(mask,8)
    h,w=mask.shape; boxes=[]
    for x,y,bw,bh,area in stats[1:]:
        if int(area)<250 or int(bw)<12 or int(bh)<20:continue
        pad=8
        boxes.append((max(0,int(x)-pad),max(0,int(y)-pad),min(w,int(x+bw)+pad),min(h,int(y+bh)+pad),int(area)))
    return sorted(boxes,key=lambda box:box[4],reverse=True)

class BlueBagHandleDetector:
    def __init__(self,*,vlm:VlmObjectDetector|None=None,**kwargs:Any):self.vlm=vlm or VlmObjectDetector(**kwargs)
    def detect(self,rgb_image:Any,depth_image_m:Any,*,target=DEFAULT_TARGET,min_points=5,max_points=10):
        if not 1<=min_points<=max_points<=10:raise ValueError("require 1 <= min_points <= max_points <= 10")
        raw=self.vlm.detect(rgb_image,depth_image_m,targets=[target],nearest_only=False,max_boxes_per_target=3,
            extra_instructions="图中可能有两个蓝色提手。必须把每一个完整的U形或弧形蓝色提手分别输出为一个框；同一把手即使有阴影、反光或局部遮挡也只能输出一个完整框，绝对不要把同一把手拆成多个局部框。只框橙色包上的蓝色提手，不框机械臂、夹爪或其他蓝色碎片。")
        detections=[]
        for item in raw[target]:
            bbox=tuple(int(v) for v in item["bbox"]); points=blue_handle_candidates(rgb_image,depth_image_m,bbox,min_points=min_points,max_points=max_points)
            x1,y1,x2,y2=bbox; blue_area=int(np.count_nonzero(_blue_mask(np.asarray(rgb_image))[y1:y2,x1:x2]))
            detections.append({"label":"蓝色把手","parent_object":"橙色包","bbox_xyxy":list(bbox),"confidence":float(item["confidence"]),
                "source":"vlm+blue_pixels+depth","blue_area":blue_area,"grasp_candidates":points,"candidate_count":len(points),"has_minimum_candidates":len(points)>=min_points})
        detections.sort(key=lambda d:(not d["has_minimum_candidates"],-d.get("blue_area",0),-len(d["grasp_candidates"]),-d["confidence"]))
        rgb=np.asarray(rgb_image)
        for index,detection in enumerate(detections,1):detection["handle_rank"]=index
        return {"image_size":{"width":int(rgb.shape[1]),"height":int(rgb.shape[0])},"target":target,"detections":detections}
