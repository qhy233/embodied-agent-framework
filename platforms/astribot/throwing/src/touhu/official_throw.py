"""Official SDK/WBC Cartesian throwing path. No MuJoCo or custom IK imports.

Trajectory math produces poses only. The official WBC owns joint solutions,
limits and collision handling; actual feedback gates the timed release.
"""
import math
import time
import numpy as np
from .throwing.throw_core import swing_progress


def configuration_errors(p,mode):
    errors=[]
    key='simulation_calibrated' if mode=='sdk_simulation' else 'hardware_calibrated'
    if p.get(key) is not True:errors.append('官方投掷轨迹尚未标定：'+key)
    if not p.get('calibration_id'):errors.append('缺少官方投掷标定编号')
    if p.get('frame')!='chassis':errors.append('投掷坐标系必须是chassis')
    for key,n in [('ready_orientation_xyzw',4),('start_min_m',3),('start_max_m',3)]:
        try:
            a=np.asarray(p.get(key),float)
            if a.shape!=(n,) or not np.isfinite(a).all():raise ValueError()
            if n==4 and abs(np.linalg.norm(a)-1)>.001:raise ValueError()
        except (ValueError,TypeError):errors.append('待标定 '+key)
    bounds={'radius_m':(.05,.5),'start_angle_deg':(-60,0),'arc_deg':(1,90),
            'windup_s':(1,10),'settle_s':(.2,3),'swing_s':(.3,10),
            'release_delay_s':(.01,9.9),'final_hold_s':(.1,2),'rate_hz':(20,250),
            'max_tracking_error_m':(.002,.02),'max_plane_error_m':(.001,.008)}
    for k,(lo,hi) in bounds.items():
        v=p.get(k)
        if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi:errors.append('投掷参数范围错误 '+k)
    if p.get('feedback_paced') and mode!='sdk_simulation':errors.append('跟随反馈节拍仅已验证用于官方仿真')
    if not errors:
        if p['release_delay_s']>=p['swing_s']:errors.append('松爪必须早于前摆结束')
        if np.any(np.array(p['start_min_m'])>=p['start_max_m']):errors.append('起投位置范围错误')
    return errors


def multiply(a,b):
    x,y,z,w=a;X,Y,Z,W=b
    return np.array([w*X+x*W+y*Z-z*Y,w*Y-x*Z+y*W+z*X,w*Z+x*Y-y*X+z*W,w*W-x*X-y*Y-z*Z])


def slerp(a,b,u):
    a=np.asarray(a,float);b=np.asarray(b,float);dot=float(a@b)
    if dot<0:b=-b;dot=-dot
    if dot>.9995:
        q=a+(b-a)*u;return q/np.linalg.norm(q)
    theta=math.acos(max(-1,min(1,dot)))
    return (math.sin((1-u)*theta)*a+math.sin(u*theta)*b)/math.sin(theta)


class CartesianArc:
    def __init__(self,origin,profile):
        self.origin=np.asarray(origin,float);self.p=profile
    def swing(self,t):
        a=math.radians(self.p['start_angle_deg']+self.p['arc_deg']*swing_progress(t/self.p['swing_s'],'trapezoid'))
        pos=self.origin[:3]+self.p['radius_m']*np.array([math.sin(a),0,math.cos(a)-1])
        q=multiply([0,math.sin(a/2),0,math.cos(a/2)],self.p['ready_orientation_xyzw'])
        return np.r_[pos,q].tolist()
    def target(self,kind,t):
        if kind=='windup':
            u=swing_progress(t/self.p['windup_s'],'smoothstep');end=self.swing(0)
            return np.r_[self.origin[:3]+(np.asarray(end[:3])-self.origin[:3])*u,slerp(self.origin[3:],end[3:],u)].tolist()
        return self.swing(0 if kind=='settling' else t if kind=='swing' else self.p['swing_s'])


def run(c,robot,p,contact_check=None,pose_check=None,sample=None):
    errors=configuration_errors(p,c.mode)
    if errors:raise ValueError('；'.join(errors))
    if c.sim is not None or c.mode not in ('real','sdk_simulation'):raise ValueError('官方投掷拒绝本地IK或Mock后端')
    base=c._guard(robot,robot.observe(),contact=contact_check is None,vision=False);origin=np.asarray(base['right_pose'])
    if contact_check:contact_check(base)
    if np.any(origin[:3]<p['start_min_m']) or np.any(origin[:3]>p['start_max_m']):raise ValueError('当前末端不在已标定起投范围')
    arc=CartesianArc(origin,p);lower,upper,velocity=robot.throw_limits()
    if any(x.shape!=(7,) or not np.isfinite(x).all() for x in (lower,upper,velocity)) or np.any(velocity<=0):raise ValueError('官方SDK关节限位反馈无效')
    for kind,duration in [('windup',p['windup_s']),('swing',p['swing_s'])]:
        for t in np.linspace(0,duration,101):(pose_check or c._bounded_pose)(arc.target(kind,t))
    grip,_=robot.feedback();grip=p.get('gripper_closed_q',grip);released=False;dispatch=None;last=time.monotonic();max_y=0.;max_speed=np.zeros(7)
    state={'status':'windup','aim_ready':False,'release_command_issued':False}
    c.update(handoff={'source':'successful_pick','same_sdk_session':True,'backend':'official_sdk_wbc'},
             planar_throw={'backend':'official_sdk_wbc','frame':'chassis','plane_y_m':float(origin[1]),'arc_deg':p['arc_deg'],'swing_s':p['swing_s'],'release_delay_s':p['release_delay_s'],'hardware_verified':False})
    try:
        for kind,duration in [('windup',p['windup_s']),('settling',p['settle_s']),('swing',p['swing_s']),('final_hold',p['final_hold_s'])]:
            c.phase('throw_'+kind,'官方WBC：'+{'windup':'对齐并后摆','settling':'停稳','swing':'正前方投掷','final_hold':'保持投出末态'}[kind]);start=time.monotonic();progress=0.;previous=arc.target(kind,0)
            while True:
                now=time.monotonic();step=min(now-last,.02);elapsed=min(now-start,duration)
                if now-last>.06:raise RuntimeError('官方SDK控制周期超过60ms，停止投掷')
                last=now;obs=c._guard(robot,base,contact=not released and contact_check is None,vision=False)
                if contact_check and not released:contact_check(obs)
                q=np.asarray(obs['right_joints']);v=np.asarray(obs['right_velocity']);actual=np.asarray(obs['right_pose'])
                if q.shape!=(7,) or v.shape!=(7,) or not np.isfinite(np.r_[q,v,actual]).all():raise RuntimeError('官方SDK反馈无效')
                if np.any(q<lower) or np.any(q>upper) or np.any(abs(v)>velocity):raise RuntimeError('实际关节位置或速度超过官方SDK限值')
                if p.get('feedback_paced'):
                    # Hold the last official WBC target when feedback lags, instead
                    # of letting the wall clock push the trajectory farther ahead.
                    if np.linalg.norm(actual[:3]-np.asarray(previous[:3]))<.008:progress+=step
                    elapsed=min(progress,duration)
                    if now-start>duration*4+5:raise RuntimeError('官方WBC阶段跟随超时')
                target=arc.target(kind,elapsed);previous=target;yerr=abs(actual[1]-origin[1]);max_y=max(max_y,float(yerr));max_speed=np.maximum(max_speed,abs(v))
                if yerr>p['max_plane_error_m'] or np.linalg.norm(actual[:3]-target[:3])>p['max_tracking_error_m']:
                    c.update(planar_failure={'phase':kind,'elapsed_s':elapsed,'actual':actual.tolist(),'target':target,'error_m':float(np.linalg.norm(actual[:3]-target[:3])),'y_error_m':float(yerr)})
                    raise RuntimeError('官方WBC轨迹跟随误差超限，停止并保留夹持')
                opening=kind=='swing' and elapsed>=p['release_delay_s'] and not released
                command_grip=p.get('gripper_open_q',c.config['gripper_open_q']) if opening else grip
                robot.stream_throw(target,base['poses'],command_grip,1/p['rate_hz'])
                if opening:grip=command_grip;dispatch=elapsed;released=True;state['release_command_wall_elapsed_s']=now-start
                if sample:sample(kind,elapsed,obs,released)
                state.update(status=kind,release_command_issued=released,release_command_elapsed_s=dispatch)
                c.update(throw_state=dict(state),holding=not released)
                if elapsed>=duration:break
                c.cancel.wait(max(0,1/p['rate_hz']-(time.monotonic()-now)))
        state['status']='done';c.update(throw_state=state);c.phase('throw_done','官方SDK取投指令完成；请检查实际箭矢结果')
    except Exception:
        robot.halt();state['status']='aborted';c.update(throw_state=state);raise
    finally:c.update(planar_throw_result={'backend':'official_sdk_wbc','release_command_elapsed_s':dispatch,'release_command_wall_elapsed_s':state.get('release_command_wall_elapsed_s'),'feedback_paced':bool(p.get('feedback_paced')),'max_actual_y_error_m':max_y,'max_actual_joint_velocity_rad_s':max_speed.tolist(),'physical_release_verified':False})
