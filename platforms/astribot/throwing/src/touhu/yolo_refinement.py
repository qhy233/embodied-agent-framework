"""Bounded RGB-D shaft refinement, only after original YOLO tail/axis detection.

No scene poses, fixed target, SDK, or detector fallback. The feather-root's
longitudinal position remains YOLO's; only small lateral corrections are fitted.
"""
import cv2
import numpy as np
from .perception import shaft_depth, vector, YOLO_ROOT_BOX_MARGIN_PX


def refine_yolo_axis(frame, candidate, config):
    if frame.bgr.shape[:2]!=(360,640):raise ValueError('局部校正只验证了640×360图像')
    if not np.isfinite(candidate.get('confidence',0)) or candidate.get('confidence',0)<.25:
        raise ValueError('YOLO候选置信度不足，禁止校正')
    root=vector(candidate['root'],2,'YOLO箭羽根部')
    mid=vector(candidate['mid'],2,'YOLO箭轴点')
    box=vector(candidate['bbox'],4,'YOLO箭羽框')
    margin=YOLO_ROOT_BOX_MARGIN_PX
    if not (box[0]-margin<=root[0]<=box[2]+margin and box[1]-margin<=root[1]<=box[3]+margin):
        raise ValueError('YOLO根部不在箭羽框附近')
    if frame.depth is None or frame.depth.shape!=frame.bgr.shape[:2]:
        raise ValueError('校正需要已对齐的RGB-D')
    delta=mid-root;length=float(np.linalg.norm(delta))
    if not 20<=length<=200:raise ValueError('YOLO箭轴长度不支持局部校正')
    axis=delta/length;perp=np.array([-axis[1],axis[0]])
    z0=shaft_depth(frame,root,config)
    gray=cv2.cvtColor(frame.bgr,cv2.COLOR_BGR2GRAY)
    depth=frame.depth*config['depth_scale_m']
    radius=20  # Fixed input raster 640x360; never search the entire image.
    expected_width=float(config['K'][0][0])*config.get('shaft_diameter_m',.0065)/z0
    max_width=max(4,expected_width*1.6)
    samples=[];offsets=np.arange(-radius,radius+1)
    for t in np.linspace(6,length,25):
        pixels=np.rint(root+t*axis+offsets[:,None]*perp).astype(int)
        if np.any(pixels<0) or np.any(pixels>=np.array(gray.shape[::-1])):
            raise ValueError('校正区域超出图像')
        x,y=pixels.T;z=depth[y,x]
        mask=(gray[y,x]<config['shaft_dark_threshold']) & np.isfinite(z) & (z>.08) & (z<2.) & (abs(z-z0)<.04)
        hits=np.flatnonzero(mask)
        runs=np.split(hits,np.where(np.diff(hits)>1)[0]+1) if hits.size else []
        # Broad surfaces and boundary-clipped segments are not arrow evidence.
        runs=[r for r in runs if 2<=len(r)<=max_width and r[0]>0 and r[-1]<len(offsets)-1
              and np.quantile(abs(z[r]-np.median(z[r])),.8)<.008]
        if len(runs)>1:raise ValueError('YOLO附近有多条细杆，拒绝选择抓点')
        if len(runs)==1:samples.append((t,float(np.mean(offsets[runs[0]]))))
    if len(samples)<21:raise ValueError('YOLO附近没有足够连续的可信箭身')
    points=np.array(samples);slope,intercept=np.polyfit(points[:,0],points[:,1],1)
    residual=points[:,1]-(slope*points[:,0]+intercept)
    if np.max(abs(residual))>1.5:raise ValueError('局部箭身不直或被遮挡')
    shifts=np.array([intercept,slope*length+intercept])
    # A fresh official reset measured 25.4 degrees of YOLO axis error while
    # both lateral corrections remained inside the same 6/20px corridor.
    # Retain that pixel corridor and all depth/uniqueness checks.
    if abs(shifts[0])>6 or abs(shifts[1])>radius or abs(np.arctan(slope))>np.deg2rad(30):
        raise ValueError(f'YOLO关键点误差超过局部校正范围：根部{abs(shifts[0]):.1f}px、轴点{abs(shifts[1]):.1f}px、角度{abs(np.rad2deg(np.arctan(slope))):.1f}°')
    corrected_root=root+shifts[0]*perp;corrected_mid=mid+shifts[1]*perp
    shaft_depth(frame,corrected_root,config);shaft_depth(frame,corrected_mid,config)
    return corrected_root,corrected_mid,{
        'method':'yolo_local_rgbd_shaft_fit','raw_root':root.tolist(),'raw_mid':mid.tolist(),
        'root':corrected_root.tolist(),'mid':corrected_mid.tolist(),
        'root_shift_px':float(abs(shifts[0])),'mid_shift_px':float(abs(shifts[1])),
        'support_rows':len(samples),'fit_max_error_px':float(np.max(abs(residual))),
        'search_radius_px':radius,
    }
