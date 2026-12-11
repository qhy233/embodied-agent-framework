"""Original user YOLO weights on official right-wrist RGB-D, without scene targets."""
import base64
import copy
import threading
import time
import cv2
import numpy as np
from .perception import Detector,Stability,confirm_shaft
from .yolo_refinement import refine_yolo_axis

class OfficialYoloVision:
    def __init__(self,scene,config,root):
        self.scene=scene;self.config=dict(config);self.root=root
        self.stop=threading.Event();self.lock=threading.Lock();self.target=None;self.preview=''
        self.latch_target=bool(config.get('latch_stationary_target',False));self.generation=0
        self.state={'source':'yolo_rgbd','ready':False,'message':'正在加载压缩包原YOLO模型'}
        self.thread=threading.Thread(target=self._loop,name='official-yolo-rgbd',daemon=True);self.thread.start()
    def _loop(self):
        stability=Stability();last=None
        try:
            cv2.setNumThreads(max(1,int(self.config.get('yolo_threads',1))));detector=Detector(self.root)
            while not self.stop.is_set():
                with self.lock:
                    generation=self.generation
                    locked=self.latch_target and self.target is not None
                if locked:
                    self.stop.wait(.1);continue
                started=time.monotonic()
                try:
                    frame,tool=self.scene.stationary_rgbd()
                    if frame.token==last:self.stop.wait(.05);continue
                    last=frame.token
                    boxes,candidates=detector.infer(frame.bgr,.30,tail_confidence=.25)
                    # Keep actual model output diagnostics even if subsequent
                    # depth/localization or freshness rejects the grasp point.
                    infer_ms=round((time.monotonic()-started)*1000,1)
                    with self.lock:
                        self.state.update(infer_ms=infer_ms,tail_count=len(boxes),axis_count=len(candidates),
                            last_inference_frame=frame.token,**detector.last_diagnostics)
                    image=frame.bgr.copy();valid=[];geometry_errors=[]
                    for box in boxes:
                        x1,y1,x2,y2=np.rint(box[:4]).astype(int)
                        cv2.rectangle(image,(x1,y1),(x2,y2),(0,215,255),2)
                        cv2.putText(image,f'YOLO arrow_tail {box[4]:.2f}',(x1,max(16,y1-6)),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,215,255),1)
                    for candidate in candidates:
                        try:
                            for name in ('root','mid'):
                                cv2.drawMarker(image,tuple(np.rint(candidate[name]).astype(int)),(40,40,240),cv2.MARKER_CROSS,10,1)
                            root,mid,refinement=refine_yolo_axis(frame,candidate,self.config)
                            cv2.line(image,tuple(np.rint(root).astype(int)),tuple(np.rint(mid).astype(int)),(255,220,20),2)
                            point,uv,evidence=confirm_shaft(frame,root,mid,self.config)
                            evidence['keypoint_refinement']=refinement
                            xyz=(tool@np.asarray(self.config['T_ee_camera'])@np.r_[point,1])[:3]
                            valid.append((xyz,uv,candidate,evidence))
                        except ValueError as exc:geometry_errors.append(str(exc))
                    target=None
                    if len(valid)==1:
                        xyz,uv,candidate,evidence=valid[0]
                        ready=self.latch_target or stability.push(xyz,frame.token,4,.008)
                        target={'xyz':xyz.tolist(),'stamp':frame.stamp,'ready':ready,'source':'yolo_rgbd',
                                'confidence':candidate['confidence'],'evidence':evidence,'pixel':uv.tolist()}
                        cv2.circle(image,tuple(np.rint(uv).astype(int)),7,(60,220,60),2)
                        message='抓点已锁定，可以取箭' if self.latch_target else ('YOLO抓点已稳定（箭身局部校正＋深度验证）' if ready else '箭身校正与深度通过，等待4帧稳定')
                    else:
                        stability.reset()
                        message=('YOLO未识别到箭羽' if not boxes else 'YOLO未识别到可信箭轴关键点' if not candidates else '; '.join(geometry_errors) or '存在多个抓点，暂不选取')
                    if not self.latch_target and time.time()-frame.stamp>.75:raise RuntimeError(f'识别处理耗时{infer_ms/1000:.2f}秒，结果已过期，等待下一帧')
                    cv2.putText(image,'YOLO red / refined cyan / grasp green',(12,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(20,90,30),2)
                    _,buf=cv2.imencode('.jpg',image)
                    with self.lock:
                        if generation!=self.generation:continue
                        self.target=target;self.preview=base64.b64encode(buf).decode()
                        self.state={'source':'yolo_rgbd','ready':bool(target and target['ready']),'message':message,
                            'frame_id':frame.token,'frame_stamp':frame.stamp,'infer_ms':round((time.monotonic()-started)*1000,1),
                            'tail_count':len(boxes),'axis_count':len(candidates),'target':target,'latched':bool(self.latch_target and target),**detector.last_diagnostics}
                except Exception as exc:
                    stability.reset()
                    with self.lock:
                        if generation==self.generation:
                            self.target=None;self.state.update(ready=False,target=None,message=str(exc),input_error=str(exc))
                self.stop.wait(max(.01,.2-(time.monotonic()-started)))
        except Exception as exc:
            with self.lock:self.state.update(ready=False,message='YOLO启动失败：'+str(exc))
    def snapshot(self):
        with self.lock:state=copy.deepcopy(self.state);preview=self.preview
        age=time.time()-state.get('frame_stamp',0)
        state['frame_age_s']=age if state.get('frame_stamp') else None
        if not state.get('latched') and age>.75:
            state.update(ready=False,target=None)
            if state.get('frame_stamp'):state['message']='YOLO识别画面已过期，禁止使用旧抓点'+('；'+state['input_error'] if state.get('input_error') else '')
            preview=''
        return state,preview
    def invalidate(self):
        # Invalidates in-flight inference too, so a reset cannot relatch an old arrow.
        with self.lock:
            self.generation+=1;self.target=None;self.preview=''
            self.state={'source':'yolo_rgbd','ready':False,'latched':False,'target':None,'message':'等待识别抓点'}

    def grasp_target(self):
        state,_=self.snapshot();target=state.get('target')
        if not state.get('ready') or not target:raise RuntimeError(state['message'])
        return np.asarray(target['xyz'],float)
    def close(self):
        self.stop.set();self.thread.join(timeout=3)
