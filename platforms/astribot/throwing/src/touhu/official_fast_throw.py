from .runtime_data import report_path
"""Bounded 75deg / 300ms / 270ms-release trial on the official simulator."""
import json,math,time
from pathlib import Path
import numpy as np
from .base_observation import check_base_motion
from .official_sequence import Sequence,arm_geometry
from .throwing.throw_core import swing_progress

ROOT=Path(__file__).resolve().parents[2]
PARAMETERS={'elbow_delta_deg':-75.,'swing_s':.300,'release_delay_s':.270,'rate_hz':100,'curve':'trapezoid'}

def elbow_target(q,t):
    result=np.array(q,float).copy()
    result[3]+=math.radians(PARAMETERS['elbow_delta_deg'])*swing_progress(t/PARAMETERS['swing_s'],'trapezoid')
    return result

def motion_metrics(samples):
    if not samples:return {}
    initial=samples[0]['q'][3]
    delta=lambda s:math.degrees(s['q'][3]-initial)
    at_end=next((s for s in samples if s['wall_t']>=.3),None)
    reached=next((s for s in samples if abs(delta(s)+75)<=2),None)
    return {'actual_elbow_delta_deg':delta(samples[-1]),
            'actual_delta_at_300ms_deg':None if at_end is None else delta(at_end),
            'actual_target_reached_s':None if reached is None else reached['wall_t'],
            'motion_timing_met':bool(at_end and at_end['wall_t']<=.32 and abs(delta(at_end)+75)<=2)}

def run(c,robot):
    if c.mode!='sdk_simulation' or robot.identity is None:raise RuntimeError('快速投掷测试仅允许官方仿真')
    def guard():
        if c.cancel.is_set() or c.quit.is_set():raise RuntimeError('停止请求已生效')
        if time.monotonic()-c.heartbeat>3:raise RuntimeError('投掷测试心跳丢失')
    def emit(stage,message):
        if stage=='closing':c.update(holding=True)
        c.phase(stage,message)
    report={'passed':False,'scope':'official_300ms_throw_270ms_release','parameters':PARAMETERS.copy(),
            'backend':'official_sdk_wbc','hardware_verified':False,'samples':[],'commands':[],
            'tracking_policy':'simulation_record_only','tracking_limits_m':{'tcp':.04,'plane':.008},'tracking_exceedances':[]}
    flow=Sequence(robot,c.official_scene,lambda:c.official_vision.snapshot()[0],c.cancel,emit,guard)
    released=False
    try:
        if c.state['holding']:
            if c.teleop_origin is None:raise RuntimeError('持箭状态缺少准备位，请先完成取箭到准备位')
            flow.acquire()
        else:
            flow.pick();c.update(holding=True);flow.raise_ready()
        c.phase('throw_preflight','检查75度/0.300秒前摆，0.270秒松爪；官方SDK/WBC')
        b=robot.bot;scene=c.official_scene;start=flow.check();qs=b.get_current_joints_position(robot.parts)
        q=np.array(start['right_joints']);report['initial_geometry']=arm_geometry(q,start['poses'][0])
        geometry=report['initial_geometry']
        if abs(geometry['upper_elevation_deg'])>5 or abs(geometry['elbow_interior_deg']-45)>5:
            raise RuntimeError('快速测试需要大臂水平、大小臂45度准备位，先重置取箭')
        lo,hi,velocity=robot.throw_limits();goal=elbow_target(q,.3)
        peak=np.abs(goal-q)/(.3*.9)
        report.update(joint_limits={'lower':lo.tolist(),'upper':hi.tolist(),'velocity':velocity.tolist()},peak_command_velocity_rad_s=peak.tolist())
        if np.any(goal<lo) or np.any(goal>hi) or np.any(peak>velocity):raise RuntimeError('轨迹超过官方SDK关节位置或速度限制')
        path=[]
        for t in np.linspace(0,.3,61):
            guard();target=elbow_target(q,t)
            pose=b.get_forward_kinematics(robot.parts,[qs[0],qs[1],target.tolist()])[b.arm_right_name]
            distance=b.get_self_closest_point(qs[0],qs[1],target.tolist())[0]
            path.append({'t':float(t),'pose':pose,'q':target.tolist(),'collision_m':float(distance)})
        report['plan']=path
        if min(p['collision_m'] for p in path)<.04:raise RuntimeError('前摆轨迹自碰撞间距不足40mm')
        if b.set_wbc_tracking_weights(100.,100.,100.,0.,100.)!='success':raise RuntimeError('WBC权重设置失败')
        b.reset_wbc_first_loop()
        # Initialize the official WBC stream at the current pose before starting
        # the timed segment; the reset itself must not consume swing time.
        warmup=time.monotonic()
        while time.monotonic()-warmup<.2:
            guard();flow.check()
            b.set_joints_position(robot.parts,[qs[0],qs[1],q.tolist()],control_way='direct',use_wbc=True,add_default_torso=False,dt=.01)
            c.cancel.wait(.01)
        grip=robot.feedback();relative=scene.payload_relative();initial_object=scene.object_pose()
        if grip[0]<10 or np.linalg.norm(relative)>.08:raise RuntimeError('未确认闭合夹爪中有箭矢')
        # The interaction-phase grip check is relative to the current hold;
        # old long-hold drift measurements remain in their own report.
        report['initial']={'robot':start,'gripper':grip,'object':initial_object,'relative':relative.tolist()}
        c.phase('throw_swing','官方WBC前摆75度/0.300秒，开始后0.270秒发送松爪')
        first=last=time.monotonic();release_object=None;max_error=0.;max_y=0.;max_gap=0.
        report['swing_start_monotonic']=first
        report['swing_start_unix']=time.time()
        while time.monotonic()-first<1.5:
            now=time.monotonic();t=now-first;gap=now-last;last=now
            guard();obs=robot.observe();actual=np.array(obs['right_joints']);v=np.array(obs['right_velocity'])
            max_gap=max(max_gap,gap)
            if gap>.06:raise RuntimeError('SDK控制周期超过60ms，已中断')
            check_base_motion(report,obs,start['base'],t,simulation=True)
            if np.any(actual<lo-.002) or np.any(actual>hi+.002) or np.any(abs(v)>velocity):raise RuntimeError('实际关节反馈超过官方限值')
            target=elbow_target(q,min(t,.3));expected=path[min(60,int(round(min(t,.3)/.005)))]['pose']
            error=float(np.linalg.norm(np.array(obs['right_pose'][:3])-expected[:3]));max_error=max(max_error,error)
            yerr=abs(obs['right_pose'][1]-start['right_pose'][1]);max_y=max(max_y,yerr)
            obj=scene.object_pose();rel=scene.payload_relative()
            report['samples'].append({'wall_t':t,'q':actual.tolist(),'velocity':v.tolist(),'right_pose':obs['right_pose'],
                'object':obj,'relative':rel.tolist(),'tcp_error_m':error,'plane_error_m':yerr,'gripper':robot.feedback()[0]})
            report.update(max_tracking_error_m=max_error,max_plane_error_m=max_y,max_tick_s=max_gap)
            # User-authorized simulation diagnostic: retain all measured error
            # evidence but do not truncate the timed segment on tracking lag.
            # SDK limits, identity, base, payload, heartbeat and stop remain.
            if error>.04 or yerr>.008:
                report['tracking_exceedances'].append({'wall_t':t,'tcp_error_m':error,'plane_error_m':yerr})
            if not released and np.linalg.norm(rel-relative)>.03:raise RuntimeError('松爪前箭矢滑移超过30mm')
            if t>=.270 and not released:
                report['release_command_s']=time.monotonic()-first
                robot.grip(0);report['release_return_s']=time.monotonic()-first
                released=True;release_object=np.array(obj['pose'][:3]);c.update(holding=False)
            if t<=.6:
                dispatch=time.monotonic()-first
                b.set_joints_position(robot.parts,[qs[0],qs[1],target.tolist()],control_way='direct',use_wbc=True,add_default_torso=False,dt=.01)
                report['commands'].append({'wall_t':dispatch,'trajectory_t':min(t,.3),'q':target.tolist()})
            if released and np.linalg.norm(rel-relative)>.04 and 'first_separation_s' not in report:report['first_separation_s']=t
            report.update(max_tracking_error_m=max_error,max_plane_error_m=max_y,max_tick_s=max_gap)
            c.cancel.wait(max(0,.01-(time.monotonic()-now)))
        final=scene.object_pose();separation=float(np.linalg.norm(scene.payload_relative()))
        dx=float(final['pose'][0]-release_object[0]) if release_object is not None else 0.
        report.update(final_object=final,forward_displacement_m=dx,final_separation_m=separation)
        report.update(motion_metrics(report['samples']))
        report['arrow_departed_forward']=bool(released and 'first_separation_s' in report and separation>.08 and dx>.03)
        report['release_timing_met']=bool(released and .270<=report['release_command_s']<=.290)
        report['passed']=bool(report['arrow_departed_forward'] and report['motion_timing_met'] and report['release_timing_met'])
        report['execution_complete']=True
        c.phase('throw_done','0.300秒前摆、0.270秒松爪测试通过；箭矢已前向离手' if report['passed'] else '投出流程已执行完；实测效果未通过全部指标，请查看记录')
    except Exception as exc:
        report['error']=str(exc);raise
    finally:
        report['release_command_issued']=released
        report.update(motion_metrics(report['samples']))
        c.teleop_origin=None;c.teleop_payload=None
        c.update(official_throw_trial=report)
        report_path('official-fast-throw-latest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        robot.halt()
