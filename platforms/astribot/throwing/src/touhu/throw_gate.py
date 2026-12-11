"""Readiness from fresh SDK position observations; no motion commands."""
import numpy as np

class ThrowGate:
    def __init__(self):self.invalidate()
    def invalidate(self):
        self.since=None;self.last=None;self.anchor=None;self.speeds={};self.reason='等待移动结束并停稳'
    def observe(self,obs,now,eligible):
        if self.last is not None and now-self.last>.15:self.since=None;self.anchor=None
        self.last=now
        base=np.asarray(obs.get('base_velocity',[]),float)
        arm=np.asarray(obs.get('right_velocity',[]),float)
        q=np.asarray(obs.get('right_joints',[]),float)
        pose=np.asarray(obs.get('right_pose',[]),float)
        self.speeds={'base_speed':float(np.linalg.norm(base)) if base.shape==(3,) else None,'arm_max_speed':float(np.max(np.abs(arm))) if arm.shape==(7,) else None}
        valid=(eligible and base.shape==(3,) and q.shape==(7,) and pose.shape==(7,) and
               np.isfinite(base).all() and np.isfinite(q).all() and np.isfinite(pose).all() and
               np.linalg.norm(base)<.002 and .99<np.linalg.norm(pose[3:])<1.01)
        if not valid:
            self.since=None;self.anchor=None;self.reason='请完成取箭准备并松开移动键，等待停稳';return
        if self.anchor is not None:
            aq,ap=self.anchor
            angle=2*np.arccos(np.clip(abs(pose[3:]@ap[3:])/(np.linalg.norm(pose[3:])*np.linalg.norm(ap[3:])),0,1))
            stable=(np.max(abs(q-aq))<=.006 and np.linalg.norm(pose[:3]-ap[:3])<=.002 and angle<=np.deg2rad(1))
            if not stable:self.since=None;self.anchor=None
        if self.since is None:self.since=now;self.anchor=(q.copy(),pose.copy())
        self.reason='等待末端位姿连续稳定0.5秒'
    def status(self,now,locked=False):
        fresh=self.last is not None and 0<=now-self.last<=.15
        duration=max(0,now-self.since) if self.since is not None and fresh else 0.
        ready=bool(not locked and fresh and duration>=.5)
        return {**self.speeds,'ready':ready,'locked':locked,'still_s':duration,'required_still_s':.5,
                'message':'投出流程已锁定，WASD/J/K已禁用；重置后恢复' if locked else
                          '已停稳，可以投出' if ready else self.reason if fresh else '等待新鲜停稳反馈'}
