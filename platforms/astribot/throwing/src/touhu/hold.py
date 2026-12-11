"""Relative payload motion metrics; simulator measurements are not vision detections."""
import numpy as np


class HoldMonitor:
    def __init__(self,translation_limit_m=.004,angle_limit_deg=3.):
        self.translation_limit_m=translation_limit_m
        self.angle_limit_deg=angle_limit_deg
        self.baseline=None

    def reset(self):self.baseline=None

    def latch(self,point,axis):
        self.baseline=(np.array(point,float).copy(),np.array(axis,float).copy())

    def measure(self,point,axis):
        if self.baseline is None:return None
        point=np.asarray(point,float);axis=np.asarray(axis,float)
        distance=float(np.linalg.norm(point-self.baseline[0]))
        denominator=float(np.linalg.norm(axis)*np.linalg.norm(self.baseline[1]))
        angle=float(np.degrees(np.arccos(np.clip(axis@self.baseline[1]/denominator,-1,1)))) if denominator>0 else float('nan')
        valid=bool(np.isfinite(distance) and np.isfinite(angle))
        return {'source':'simulation_relative_pose','translation_mm':distance*1000 if valid else None,
                'angle_deg':angle if valid else None,'translation_limit_mm':self.translation_limit_m*1000,
                'angle_limit_deg':self.angle_limit_deg,
                'stable':bool(valid and distance<=self.translation_limit_m and angle<=self.angle_limit_deg)}
