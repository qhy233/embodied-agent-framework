"""Apply water alignment through an existing DirectStation."""
import time
from state_machine.direct.tcp_utils import wait_for_target

def _move_axis(station,hand,axis,delta,tolerance):
    target=[float(v) for v in station.get_end_effector_poses()[hand]]; target["xyz".index(axis)]+=delta
    if not station.move_tcp(hand,target): raise RuntimeError(f"水瓶Direct对齐失败：{hand}/{axis} {delta:+.3f}m")
    wait_for_target(station,hand,target,axes="xyz",tolerance_m=tolerance,timeout_s=station.timeout)

def apply_water_alignment(station,alignment,*,min_move_m=.001,max_move_m=.60,advisory_x_m=.25,advisory_y_m=.15,tolerance_m=.01,settle_seconds=1.):
    if settle_seconds<0: raise ValueError("settle_seconds不能为负数")
    for axis,delta in (("y",alignment.move_y_m),("x",alignment.move_x_m)):
        if abs(delta)>max_move_m: raise RuntimeError(f"水瓶视觉修正{axis.upper()}={delta:+.3f}m超过{max_move_m:.3f}m限制")
        advisory=advisory_y_m if axis=="y" else advisory_x_m
        if abs(delta)>advisory: print(f"警告：水瓶视觉修正{axis.upper()}={delta:+.3f}m超过建议值{advisory:.3f}m；未超过TCP安全上限{max_move_m:.3f}m，继续执行",flush=True)
        if abs(delta)>=min_move_m:
            _move_axis(station,alignment.hand,axis,delta,tolerance_m)
            if settle_seconds: time.sleep(settle_seconds)
