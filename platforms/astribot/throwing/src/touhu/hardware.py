"""SDK adapter. Construct, use and close exclusively in the resident robot thread."""
from __future__ import annotations
import os
import time
import threading
import numpy as np
from .perception import Frame, vector


class Camera:
    def __init__(self,c):
        from src.common import MetaConnection
        self.conn=MetaConnection(); self.c=c
    def read(self):
        s=self.conn.get_meta_status('camera')
        if str(s.get('state','')).lower()!='active': raise RuntimeError('camera Meta 尚未 ACTIVE；请在仿真/AOS中启动')
        return decode_camera_packet(self.conn.call_meta('camera','get_images_compressed'),self.c)


def decode_camera_packet(d,c,now=None):
    """Official camera contract: by_camera contains sensor capture timestamps."""
    import cv2
    n=c['camera_name'];by_camera=d.get('by_camera') or {}
    stamp=by_camera.get(n)
    # Documented compatibility names; never use packet assembly _timestamp.
    if stamp is None:
        key={'right_D405':'right_timestamp','left_D405':'left_timestamp','Bolt':'head_timestamp'}.get(n)
        stamp=d.get(key) if key else None
    if stamp is None:raise RuntimeError('相机帧缺少采集时间戳，不能安全定位')
    stamp=float(stamp);now=time.time() if now is None else now
    if not np.isfinite(stamp) or not -.1<=now-stamp<=c['max_frame_age_s']:
        raise RuntimeError('相机帧过期或时钟未同步')
    raw=d.get('color',{}).get(n)
    if raw is None:raise RuntimeError(f'未收到相机 {n} 彩色图')
    bgr=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    dep=d.get('depth',{}).get(n)
    depth=cv2.imdecode(np.frombuffer(dep,np.uint8),cv2.IMREAD_UNCHANGED) if dep is not None else None
    if bgr is None:raise RuntimeError('彩色图解码失败')
    if c.get('image_size') and list(bgr.shape[1::-1])!=c['image_size']:
        raise RuntimeError('相机图像尺寸与标定不一致')
    if depth is None or depth.ndim!=2 or depth.shape!=bgr.shape[:2]:
        raise RuntimeError('缺少对齐的单通道深度图')
    return Frame(bgr,depth,stamp,stamp)


class Robot:
    def __init__(self,c,simulation=False):
        self.owner_thread=threading.get_ident()
        self.identity=None
        if simulation:
            from .sdk_identity import SimulationGuard
            self.identity=SimulationGuard();self.identity.verify()
        if os.environ.get('ROBOT_TYPE')!='T1': raise RuntimeError('必须显式设置 ROBOT_TYPE=T1')
        from astribot_sdk import Astribot
        # The installed SDK constructor calls acquire_control() implicitly.
        # Suppress that request until a confirmed pick enters acquire().
        class ExplicitControlAstribot(Astribot):
            def __init__(self,**kwargs):
                self._constructing=True
                try:super().__init__(**kwargs)
                finally:self._constructing=False
            def acquire_control(self,*args,**kwargs):
                if self._constructing:return {'granted':False,'lease_id':None}
                return super().acquire_control(*args,**kwargs)
        self.bot=ExplicitControlAstribot(node_name='touhu_pick',freq=250,remote_wbc=c.get('remote_wbc',True))
        self.c=c
        b=self.bot
        self.parts=[b.torso_name,b.arm_left_name,b.arm_right_name]
        # reset_wbc_first_loop/stop_robot are whole-body writes in SDK 3.4.2.
        # Lease every required part, including the held left gripper.
        self.owned=self.parts+[b.effector_left_name,b.effector_right_name,b.chassis_name,b.head_name]
        self.acquired=False
    def check_thread(self):
        if threading.get_ident()!=self.owner_thread:raise RuntimeError('SDK只能在所属worker中调用')
        if self.identity:self.identity.check_live()
    def observe(self):
        self.check_thread()
        # STATE_CACHE can briefly contain an incomplete SDK state packet.
        # Retry reads only; never substitute an earlier pose or replay motion.
        deadline=time.monotonic()+.15
        recorded=False
        while True:
            try:return self._observe_once()
            except KeyError as exc:
                if exc.args[0] not in {'cur_cart','cur_jpos','cur_jvel','names'}:raise
                self.state_read_retries=getattr(self,'state_read_retries',0)+1
                if not recorded:
                    self._record_state_gap(exc.args[0]);recorded=True
                if time.monotonic()>=deadline:
                    raise RuntimeError(f'官方SDK状态连续150毫秒缺少 {exc.args[0]}，本轮已停止；请检查SDK状态流') from exc
                time.sleep(.005)

    def _record_state_gap(self,field):
        # Diagnostic only: inspect key names, never use private cache as feedback.
        import json
        from .runtime_data import report_path
        b=getattr(self,'bot',None)
        cache_lock=getattr(b,'_state_cache_lock',None)
        keys=None
        if cache_lock is not None:
            with cache_lock:
                cache=getattr(b,'_state_cache',None)
                keys=sorted(cache) if isinstance(cache,dict) else None
        if b is not None:
            try:
                with report_path('sdk-state-gaps.jsonl').open('a') as f:
                    f.write(json.dumps({'time':time.time(),'missing_field':field,'cache_keys_after_error':keys})+'\n')
            except OSError:pass

    def _observe_once(self):
        b=self.bot
        if not b.is_robot_alive(): raise RuntimeError("机器人driver离线或未就绪")
        p=b.get_current_cartesian_pose(self.parts,frame='chassis')
        return {'stamp':time.time(),'right_pose':vector(p[2],7,'右臂位姿').tolist(),
                'poses':p,'base':b.get_current_joints_position([b.chassis_name])[0],
                'head':b.get_current_joints_position([b.head_name])[0],
                'base_velocity':b.get_current_joints_velocity([b.chassis_name])[0],
                'right_joints':b.get_current_joints_position([b.arm_right_name])[0],
                'right_velocity':b.get_current_joints_velocity([b.arm_right_name])[0]}
    def acquire(self):
        self.check_thread()
        if self.identity:
            self.identity.verify()  # refresh discovery before acquiring a new lease
            from .sdk_identity import compare_joint_feedback, fresh_driver_joints
            compare_joint_feedback(self.bot.get_current_joints_position([self.bot.arm_right_name])[0], fresh_driver_joints())
        if not self.bot.is_robot_alive(): raise RuntimeError('官方SDK驱动尚未就绪，不能申请运动控制')
        r=self.bot.acquire_control(objects=self.owned,priority=2,reason='Touhu single arrow pick')
        if not isinstance(r,dict) or r.get('granted') is not True:
            self.bot.release_control(); raise RuntimeError(f'控制权申请失败: {r}')
        self.acquired=True
        self.bot.reset_wbc_first_loop()
        self.bot.set_wbc_collision_avoidance(True)
        self.bot.set_effector_max_force([self.bot.effector_right_name],[self.c['gripper_max_force_n']])
    def move(self,pose,held):
        self.check_thread()
        self.bot.set_cartesian_pose(self.parts,[held[0],held[1],pose],control_way='filter',use_wbc=True,add_default_torso=False)
    def grip(self,q):
        self.check_thread()
        # Nonblocking, interruptible calibrated gripper joint command.
        self.bot.set_joints_position([self.bot.effector_right_name],[[float(q)]],control_way='direct',use_wbc=False,add_default_torso=False,dt=.01)
        self._grip_target=float(q)
    def feedback(self):
        self.check_thread()
        n=[self.bot.effector_right_name]
        q=float(self.bot.get_current_joints_position(n)[0][0])
        torque=float(self.bot.get_current_joints_torque(n)[0][0])
        if not np.isfinite([q,torque]).all(): raise RuntimeError('夹爪反馈缺失')
        return q,torque
    def throw_limits(self):
        self.check_thread()
        lower,upper=self.bot.get_joints_position_limit([self.bot.arm_right_name])
        velocity=self.bot.get_joints_velocity_limit([self.bot.arm_right_name])[0]
        return np.array(lower[0]),np.array(upper[0]),np.array(velocity)
    def stream_throw(self,pose,held,grip,dt):
        self.check_thread()
        # Official WBC solves every arm target. No local IK or actuator writes.
        self.bot.set_cartesian_pose(self.parts,[held[0],held[1],list(pose)],
            control_way='direct',use_wbc=True,add_default_torso=False,dt=dt)
        # A gripper target is latched by the official driver. Repeating an
        # unchanged joint-only command competes with the WBC pose stream.
        if getattr(self,'_grip_target',None)!=float(grip):
            self.bot.set_joints_position([self.bot.effector_right_name],[[float(grip)]],
                control_way='direct',use_wbc=False,add_default_torso=False,dt=dt)
            self._grip_target=float(grip)
    def halt(self):
        if self.acquired: self.bot.stop_robot()
    def release(self):
        if self.acquired:
            if self.bot.release_control(objects=self.owned) is not True: raise RuntimeError('控制权释放未确认')
            self.acquired=False
    def close(self):
        try: self.release()
        finally:
            try:self.bot.shutdown()
            finally:
                if self.identity:self.identity.close()


class MockRobot:
    """Deterministic functional simulation, explicitly not a MuJoCo physics result."""
    def __init__(self,c):
        self.c=c; self.pose=[.4,-.25,.6,0,0,0,1]; self.q=1.; self.acquired=False; self.empty=False
    def observe(self):
        return {'stamp':time.time(),'right_pose':self.pose.copy(),
                'poses':[[0,0,.5,0,0,0,1],[.4,.25,.6,0,0,0,1],self.pose.copy()],
                'base':[0,0,0],'head':[0,0],'base_velocity':[0,0,0]}
    def acquire(self): self.acquired=True
    def move(self,pose,held): self.pose=list(pose)
    def grip(self,q): self.q=max(float(q),.25) if not self.empty else float(q)
    def feedback(self): return self.q,(.3 if .1<self.q<.5 else 0.)
    def halt(self): pass
    def release(self): self.acquired=False
    def close(self): self.release()
