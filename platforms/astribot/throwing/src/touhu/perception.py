"""RGB-D geometry and two-stage arrow evidence. No robot or SDK imports."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import time
import cv2
import numpy as np

# Two independent YOLO models can disagree slightly on the feather boundary.
# Official 640x360 reset trial measured a 9.7px root-to-box gap. This only
# associates candidates; depth, thin-shaft and bounded refinement still apply.
YOLO_ROOT_BOX_MARGIN_PX = 12


@dataclass
class Frame:
    bgr: np.ndarray
    depth: np.ndarray | None
    stamp: float
    token: float


def vector(value, n, label):
    a = np.asarray(value, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f'{label} 需要 {n} 个有限数值')
    return a


def pose_matrix(pose):
    p = vector(pose, 7, '末端位姿')
    x, y, z, w = p[3:]
    if abs(np.linalg.norm(p[3:]) - 1) > .02:
        raise ValueError('四元数未归一化')
    t = np.eye(4)
    t[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                  [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                  [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    t[:3, 3] = p[:3]
    return t


def calibration_errors(c):
    errors = []
    try:
        k = np.asarray(c['K'], float)
        if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0,0], k[1,1]) <= 0:
            raise ValueError()
        if not np.allclose(k[2], [0, 0, 1]): raise ValueError()
    except (ValueError, TypeError, KeyError): errors.append('缺少有效相机内参 K')
    try:
        t = np.asarray(c['T_ee_camera'], float)
        if t.shape != (4,4) or not np.isfinite(t).all() or not np.allclose(t[3], [0,0,0,1]): raise ValueError()
        if not np.allclose(t[:3,:3].T @ t[:3,:3], np.eye(3), atol=.002) or abs(np.linalg.det(t[:3,:3])-1)>.002: raise ValueError()
    except (ValueError, TypeError, KeyError): errors.append('缺少有效右末端到相机手眼矩阵 T_ee_camera')
    if not c.get('calibration_id'): errors.append('未登记当前腕部相机标定版本')
    if not c.get('depth_aligned_to_color'): errors.append('尚未确认深度已对齐彩色图')
    if not c.get('image_size'): errors.append('尚未配置标定图像尺寸')
    return errors


def deproject(uv, depth, c):
    # Undistort the native color coordinates. Never map unaligned depth by scaling.
    ray = cv2.undistortPoints(np.asarray(uv, float).reshape(1,1,2),
                             np.asarray(c['K'], float), np.asarray(c['distortion'], float))[0,0]
    return np.array([ray[0]*depth, ray[1]*depth, depth])


def project(xyz, c):
    p, _ = cv2.projectPoints(np.asarray(xyz, float).reshape(1,1,3), np.zeros(3), np.zeros(3),
                            np.asarray(c['K'], float), np.asarray(c['distortion'], float))
    return p[0,0]


def shaft_depth(frame, uv, c, radius=4):
    x, y = np.rint(uv).astype(int); h, w = frame.bgr.shape[:2]
    if x-radius<0 or y-radius<0 or x+radius>=w or y+radius>=h: raise ValueError('箭身靠近图像边缘')
    gray=cv2.cvtColor(frame.bgr[y-radius:y+radius+1,x-radius:x+radius+1],cv2.COLOR_BGR2GRAY)
    patch=frame.depth[y-radius:y+radius+1,x-radius:x+radius+1].astype(float)*c['depth_scale_m']
    mask=(gray<c['shaft_dark_threshold']) & (patch>.08) & (patch<2.0) & np.isfinite(patch)
    if mask.sum()<5: raise ValueError('箭身没有足够的有效深度；拒绝用背景深度补齐')
    depths=patch[mask]; median=float(np.median(depths))
    if np.quantile(np.abs(depths-median), .8)>.008: raise ValueError('箭身深度分散，可能落在背景上')
    return median


def confirm_shaft(frame, root, mid, c):
    """Check shaft pixels at the configured metric offset along the detected arrow axis."""
    if frame.depth is None or frame.depth.shape != frame.bgr.shape[:2]:
        raise ValueError('需要与彩色图同尺寸、已对齐的深度图')
    if list(frame.bgr.shape[1::-1]) != list(c['image_size']): raise ValueError('图像尺寸与标定不一致')
    root3=deproject(root, shaft_depth(frame, root, c), c)
    mid3=deproject(mid, shaft_depth(frame, mid, c), c)
    delta=mid3-root3; length=np.linalg.norm(delta)
    if length<.02 or length>.5: raise ValueError('箭轴关键点长度不可信')
    axis=delta/length
    expected=root3+axis*c['grasp_offset_m']; uv=project(expected,c)
    # Require a continuous thin dark shaft around the metric target, not a dark patch.
    axis2=np.asarray(mid,float)-root; axis2/=np.linalg.norm(axis2)
    perp=np.array([-axis2[1],axis2[0]]); gray=cv2.cvtColor(frame.bgr,cv2.COLOR_BGR2GRAY)
    # Apparent shaft width changes strongly as the wrist camera approaches.
    expected_width=float(c['K'][0][0])*c.get('shaft_diameter_m',.0065)/float(expected[2])
    radius=max(6,min(40,int(np.ceil(expected_width*1.5))))
    points=[]; widths=[]
    for d in np.linspace(-12,12,13):
        center=uv+d*axis2; row=[]
        for off in range(-radius,radius+1):
            x,y=np.rint(center+off*perp).astype(int)
            if 0<=x<gray.shape[1] and 0<=y<gray.shape[0] and gray[y,x]<c['shaft_dark_threshold']:
                row.append(off)
        if row:
            widths.append(len(row)); points.append(center+np.mean(row)*perp)
    if len(points)<11 or np.median(widths)>max(9,expected_width*1.4): raise ValueError(f"{c['grasp_offset_m']*1000:g}mm处未见连续细箭身，禁止抓取")
    points=np.asarray(points)
    cross=(points-uv)@perp
    if np.std(cross)>1.8 or abs(np.mean(cross))>4: raise ValueError('箭身偏离箭轴或受遮挡')
    refined=uv+np.mean(cross)*perp
    z=shaft_depth(frame, refined,c)
    if abs(z-expected[2])>c['shaft_depth_tolerance_m']: raise ValueError('抓点深度与箭轴不一致')
    grasp=deproject(refined,z,c)
    if np.linalg.norm(grasp-expected)>.010: raise ValueError(f"抓点与{c['grasp_offset_m']*1000:g}mm目标偏差过大")
    return grasp, refined, {'offset_mm':round(float(np.linalg.norm(grasp-root3))*1000,1),
                           'shaft_rows':len(points), 'depth_m':round(z,4)}


class Detector:
    """YOLOv8 ONNX inference; runtime does not import Torch or Ultralytics.

    Exports have fixed 640x640 input, no objectness channel, raw xywh outputs.
    Tail classes: opening, arrow_box, arrow_tail, grasp_point. Pose: 2 x xy/conf.
    """
    def __init__(self, root: Path):
        if tuple(map(int,cv2.__version__.split('.')[:2])) < (4,8):
            raise RuntimeError('ONNX 推理需要 OpenCV >=4.8，推荐 requirements.txt 指定的4.11版本')
        self.tail=cv2.dnn.readNetFromONNX(str(root/'models/touhu_box_opening_best.onnx'))
        self.pose=cv2.dnn.readNetFromONNX(str(root/'models/touhu_pose_v2_axis_best.onnx'))
        for net in (self.tail,self.pose):
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    @staticmethod
    def preprocess(bgr):
        h,w=bgr.shape[:2];scale=min(640/w,640/h)
        nw,nh=round(w*scale),round(h*scale)
        left=(640-nw)//2;top=(640-nh)//2
        resized=cv2.resize(bgr,(nw,nh))
        padded=cv2.copyMakeBorder(resized,top,640-nh-top,left,640-nw-left,cv2.BORDER_CONSTANT,value=(114,114,114))
        blob=cv2.dnn.blobFromImage(padded,1/255.,(640,640),swapRB=True,crop=False)
        return blob,scale,np.array([left,top],float)

    @staticmethod
    def decode(output,classes,confidence):
        channels=8 if classes==4 else 11
        if output.shape!=(1,channels,8400):raise RuntimeError(f'不支持的模型输出形状 {output.shape}')
        rows=output[0].T
        ids=np.argmax(rows[:,4:4+classes],axis=1)
        scores=np.max(rows[:,4:4+classes],axis=1)
        mask=np.isfinite(rows).all(axis=1)&(scores>=confidence)
        rows=rows[mask];ids=ids[mask];scores=scores[mask]
        if not len(rows):return []
        boxes=np.c_[rows[:,:2]-rows[:,2:4]/2,rows[:,2:4]]
        selected=[]
        for cls in np.unique(ids):
            indices=np.flatnonzero(ids==cls)
            keep=cv2.dnn.NMSBoxes(boxes[indices].tolist(),scores[indices].tolist(),confidence,.7)
            for k in np.asarray(keep).reshape(-1):
                i=indices[k];box=boxes[i].copy();box[2:]+=box[:2]
                selected.append((int(cls),float(scores[i]),box,rows[i,4+classes:]))
        return sorted(selected,key=lambda r:-r[1])[:100]

    def infer(self, bgr, confidence, tail_confidence=None):
        blob,scale,pad=self.preprocess(bgr)
        self.tail.setInput(blob);tail_output=self.tail.forward()
        self.pose.setInput(blob);pose_output=self.pose.forward()
        tail_threshold=confidence if tail_confidence is None else tail_confidence
        tails=self.decode(tail_output,4,tail_threshold);poses=self.decode(pose_output,1,confidence)
        self.last_diagnostics={'tail_max_confidence':float(tail_output[0,6,:].max()),
            'axis_max_confidence':float(pose_output[0,4,:].max()),'tail_threshold':tail_threshold,'axis_threshold':confidence,
            'input_size':[640,640],'models':['touhu_box_opening_best.onnx','touhu_pose_v2_axis_best.onnx']}
        boxes=[]
        for cls,score,box,_ in tails:
            if cls==2:boxes.append([*((box-np.tile(pad,2))/scale).tolist(),score])
        candidates=[]
        for _,score,_,points in poses:
            k=points.reshape(2,3)
            if float(k[:,2].min())<confidence:continue
            uv=(k[:,:2]-pad)/scale
            if np.linalg.norm(uv[1]-uv[0])<20:continue
            if np.any(uv<0) or np.any(uv>=np.array(bgr.shape[1::-1])):continue
            margin=YOLO_ROOT_BOX_MARGIN_PX
            matches=[b for b in boxes if b[0]-margin<=uv[0,0]<=b[2]+margin and b[1]-margin<=uv[0,1]<=b[3]+margin]
            if len(matches)!=1:continue
            candidates.append({'root':uv[0].tolist(),'mid':uv[1].tolist(),'bbox':matches[0][:4],
                               'confidence':min(matches[0][4],score)})
        return boxes,candidates


class ImageArrowDetector:
    """Red feather + thin black shaft proposals from RGB pixels only.

    Intended for upright arrows in the local simulation. No simulator state,
    object coordinates, depth or reference sites enter this detector. Every
    proposal still needs confirm_shaft's metric RGB-D and stability checks.
    Scores express image support, not a YOLO probability.
    """
    def infer(self, bgr, confidence=.35):
        hsv=cv2.cvtColor(bgr,cv2.COLOR_BGR2HSV)
        red=(((hsv[:,:,0]<12)|(hsv[:,:,0]>168)) &
             (hsv[:,:,1]>190)&(hsv[:,:,2]>65)).astype(np.uint8)*255
        # Join the fins across the narrow black shaft, preserving their lower edge.
        joined=cv2.morphologyEx(red,cv2.MORPH_CLOSE,np.ones((3,21),np.uint8))
        n,labels,stats,_=cv2.connectedComponentsWithStats(joined)
        gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY);height,width=gray.shape
        boxes=[];candidates=[]
        for label in range(1,n):
            x,y,w,h,area=stats[label]
            # On approach the feather top can leave the image; its lower edge
            # and attached shaft remain observable. Do not infer a hidden root.
            min_aspect=.75 if y==0 else 1.8
            if area<80 or h<30 or w<5 or w>width*.3 or h<min_aspect*w:continue
            # Reject horizontal pads and broad red objects before shaft tracing.
            yy,xx=np.nonzero(labels==label)
            slope=np.polyfit(yy,xx,1)[0]
            if abs(slope)>.7:continue
            bottom=y+h-1
            bottom_x=xx[yy>=bottom-max(3,h//15)]
            center=float(np.median(bottom_x));span=max(35,min(130,round(max(h*.45,w*.9))))
            box=[int(x),int(y),int(x+w),int(y+h),.8];boxes.append(box)
            span=min(span,height-bottom-6)
            if span<30:continue
            samples=[];widths=[];last=center
            for row in np.linspace(bottom+4,bottom+span,25).astype(int):
                lo=max(0,int(last-w*.45-3));hi=min(width,int(last+w*.45+4))
                mask=(gray[row,lo:hi]<100)&(red[row,lo:hi]==0)
                groups=np.split(np.flatnonzero(mask),np.flatnonzero(np.diff(np.flatnonzero(mask))>1)+1)
                groups=[g for g in groups if 2<=len(g)<=max(4,w*.48) and g[0]>0 and g[-1]<hi-lo-1]
                if not groups:break
                g=min(groups,key=lambda g:abs(float(g.mean()+lo)-last))
                if len(widths)>=5 and not .6*np.median(widths)<=len(g)<=1.4*np.median(widths):break
                cx=float(g.mean()+lo)
                if abs(cx-last)>max(4,w*.15):continue
                samples.append([cx,float(row)]);widths.append(len(g));last=cx
            if len(samples)<8 or samples[-1][1]-samples[0][1]<max(25,w*.4):continue
            samples=np.asarray(samples);a,b=np.polyfit(samples[:,1],samples[:,0],1)
            residual=np.abs(samples[:,0]-(a*samples[:,1]+b))
            if abs(a)>.7 or np.max(residual)>2 or np.std(widths)>2:continue
            root=[float(a*bottom+b),float(bottom)]
            end=samples[-1][1]
            mid=[float(a*end+b),float(end)]
            if abs(root[0]-center)>max(5,w*.2):continue
            candidates.append({'root':root,'mid':mid,'bbox':box[:4],
                               'confidence':float(len(samples)/25), 'source':'image'})
        return boxes,candidates


class Stability:
    def __init__(self): self.reset()
    def reset(self): self.points=[]; self.token=None
    def push(self, point, token, count, tolerance):
        if token==self.token: return False
        self.token=token; p=np.asarray(point,float)
        if self.points and np.linalg.norm(p-self.points[-1])>tolerance: self.points=[]
        self.points.append(p); self.points=self.points[-count:]
        return bool(len(self.points)>=count and np.max(np.linalg.norm(np.asarray(self.points)-np.mean(self.points,axis=0),axis=1))<=tolerance)
