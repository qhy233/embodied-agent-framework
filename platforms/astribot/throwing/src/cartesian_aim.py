"""Bounded pre-throw Cartesian targets in the fixed chassis frame (metres)."""
import math
from .throw_core import finite


def checked_pose(pose):
    if len(pose)!=7:
        raise ValueError('末端反馈必须是7维位姿')
    pose=[finite(v,'Cartesian pose') for v in pose]
    norm=math.sqrt(sum(v*v for v in pose[3:]))
    if not .99 <= norm <= 1.01:
        raise ValueError('末端反馈四元数无效')
    return pose[:3]+[v/norm for v in pose[3:]]


class CartesianAim:
    radius=.15
    speed=.04
    def __init__(self,pose,q,now):
        self.origin=checked_pose(pose)
        self.target=self.origin[:]
        self.measured=self.origin[:]
        self.last_q=q[:]
        self.last_at=now
        self.still_since=None
        self.ready=False
        self.at_limit=False
        self.message='松开方向键或摇杆，等待末端停稳后投掷'

    def update(self,pose,q,x,y,enabled,now,deadzone):
        pose=checked_pose(pose)
        if len(q)!=7:raise ValueError('右臂反馈必须是7个关节')
        q=[finite(v,'joint feedback') for v in q]
        dt=finite(now-self.last_at,'aim interval')
        if not 0<=dt<=.06:raise ValueError('末端控制反馈周期超时')
        offset=[v-o for v,o in zip(pose[:3],self.origin[:3])]
        if math.dist(pose[:3],self.origin[:3])>self.radius+1e-9:
            raise ValueError('实际末端已超出15cm范围，已中断')
        # Translation-only target: preserve x and the original orientation.
        if abs(offset[0])>.01:
            raise ValueError('末端前后位置偏差超过1cm，已中断')
        rotation=2*math.acos(min(1,abs(sum(a*b for a,b in zip(pose[3:],self.origin[3:])))))
        if rotation>math.radians(5):raise ValueError('末端朝向偏差超过5度，已中断')
        axis=lambda v:0. if abs(v)<=deadzone else math.copysign((abs(v)-deadzone)/(1-deadzone),v)
        right,up=axis(x),axis(y)
        length=max(1.,math.hypot(right,up));right/=length;up/=length
        tracking=math.dist(pose[:3],self.target[:3])
        if tracking>.02:raise ValueError('WBC末端跟随偏差超过2cm，已中断')
        if enabled:
            dy=self.target[1]-self.origin[1]-right*self.speed*dt
            dz=self.target[2]-self.origin[2]+up*self.speed*dt
            norm=math.hypot(dy,dz);scale=min(1.,self.radius/max(norm,1e-12))
            self.target=self.origin[:]
            self.target[1]+=dy*scale;self.target[2]+=dz*scale
            self.at_limit=norm>=self.radius-1e-6
        else:
            # No queued movement after releasing the enabling key/button.
            self.target=self.origin[:]
            self.target[1:3]=pose[1:3]
            self.at_limit=math.dist(self.target[:3],self.origin[:3])>=self.radius-1e-6
        speed=max(abs(a-b)/max(dt,1e-9) for a,b in zip(q,self.last_q))
        settled=not (right or up) and math.dist(pose[:3],self.target[:3])<=.005 and speed<=.08
        self.still_since=(self.still_since if self.still_since is not None else now) if settled else None
        self.ready=self.still_since is not None and now-self.still_since>=.15
        self.measured=pose;self.last_q=q[:];self.last_at=now
        self.message='可以投掷' if self.ready else '松开方向键或摇杆，等待末端停稳后投掷'
        return self.target[:]

    def snapshot(self):
        return dict(aim_origin_pose=self.origin[:],aim_target_pose=self.target[:],
            aim_measured_pose=self.measured[:],aim_offset_m=[a-b for a,b in zip(self.target[:3],self.origin[:3])],
            aim_distance_m=math.dist(self.target[:3],self.origin[:3]),
            aim_measured_distance_m=math.dist(self.measured[:3],self.origin[:3]),
            aim_radius_m=self.radius,aim_ready=self.ready,aim_at_limit=self.at_limit,aim_message=self.message)
