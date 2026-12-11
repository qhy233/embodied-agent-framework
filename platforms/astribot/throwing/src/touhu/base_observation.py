"""Application-level base check, record-only in identified official simulation."""
import numpy as np


def check_base_motion(report,obs,reference,elapsed_s,simulation=False):
    base=np.asarray(obs['base'],float);velocity=np.asarray(obs['base_velocity'],float)
    reference=np.asarray(reference,float)
    if any(v.shape!=(3,) or not np.isfinite(v).all() for v in (base,velocity,reference)):
        raise RuntimeError('底盘反馈缺失或无效')
    report['base_motion_policy']='record_only_simulation' if simulation else 'abort'
    if np.linalg.norm(base-reference)>.005 or np.linalg.norm(velocity)>.01:
        evidence={'base':base.tolist(),'reference':reference.tolist(),'velocity':velocity.tolist(),'elapsed_s':elapsed_s}
        if not simulation:
            report['base_guard_failure']=evidence
            raise RuntimeError('取投期间底盘移动或未停稳')
        warnings=report.setdefault('base_motion_warnings',{'count':0,'first':evidence})
        warnings['count']+=1;warnings['last']=evidence
