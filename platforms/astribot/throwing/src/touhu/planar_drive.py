"""Simulation-only planar root integration; not a wheel dynamics controller."""
import math

class PlanarDrive:
    def __init__(self): self.reset()
    def reset(self):
        self.pose=[0.,0.,0.];self.velocity=[0.,0.];self.target=[0.,0.];self.stamp=None
    def command(self,forward,turn,now):
        if any(type(v) not in (int,float) or not math.isfinite(v) or abs(v)>1 for v in (forward,turn)):
            raise ValueError('底盘输入必须在[-1,1]内')
        self.target=[forward*.15,turn*.5];self.stamp=now
        if not forward and not turn:self.velocity=[0.,0.]
    def stop(self): self.target=[0.,0.];self.velocity=[0.,0.];self.stamp=None
    def step(self,dt,now):
        if self.stamp is None or now-self.stamp>.35:self.stop()
        for i,acc in enumerate((.3,1.)):
            delta=self.target[i]-self.velocity[i]
            self.velocity[i]+=max(-acc*dt,min(acc*dt,delta))
        v,w=self.velocity;x,y,yaw=self.pose
        yaw+=w*dt
        x+=v*math.cos(yaw)*dt;y+=v*math.sin(yaw)*dt
        # Keep the robot within the local overview area, two metres from spawn.
        if math.hypot(x,y)>2:self.stop();return self.pose
        self.pose=[x,y,math.atan2(math.sin(yaw),math.cos(yaw))]
        return self.pose
