from .runtime_data import report_path
"""Official simulator regression round with explicitly labelled scene-TF localization.

Robot commands use the public SDK; all Cartesian moves use official WBC.
The ONLY object write is the official reset service before pickup begins.
Hardware/vision calibration remains separate and locked.
"""
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
from .perception import pose_matrix
from .official_throw import slerp, multiply, run as throw_run, configuration_errors

ROOT=Path(__file__).resolve().parents[2]


def errors(p,require_validated=True):
    out=[]
    if require_validated and p.get('validated') is not True:out.append('官方仿真完整取投验证未完成')
    if p.get('localization') not in ('official_scene_tf','official_yolo_rgbd'):out.append('仿真场景定位来源不正确')
    scene=ROOT/'sim/official/scene_kinematic.xml'
    if p.get('scene_sha256')!=hashlib.sha256(scene.read_bytes()).hexdigest():out.append('场景已改变，需要重新验证取投参数')
    if p.get('hardware_calibrated') is not False:out.append('仿真参数不能用于真机')
    for name,n in [('recognition_right_joints_rad',7),('ready_right_joints_rad',7),('ready_pose',7)]:
        try:
            value=np.asarray(p.get(name),float)
            if value.shape!=(n,) or not np.isfinite(value).all():raise ValueError()
            if name=='ready_pose' and abs(np.linalg.norm(value[3:])-1)>.001:raise ValueError()
        except (ValueError,TypeError):out.append('仿真参数无效：'+name)
    limit=p.get('max_payload_drift_m',.006)
    if type(limit) not in (int,float) or not math.isfinite(limit) or not .006<=limit<=.010:
        out.append('仿真持箭滑移容差必须为6至10毫米')
    if require_validated and p.get('workflow_pending'):out.append('待完成六步流程：'+'、'.join(p['workflow_pending']))
    out+=configuration_errors(p.get('throw',{}),'sdk_simulation')
    return out


def release_evidence(release,final,grasp_point,tcp):
    separation=float(np.linalg.norm(np.asarray(grasp_point)-np.asarray(tcp[:3])))
    dx=float(final[0]-release[0]);dz=float(final[2]-release[2])
    if not np.isfinite([separation,dx,dz]).all() or separation<.08 or dx<.03 or dz>-.03:
        raise RuntimeError('已松爪，但箭矢未通过前向离手验证')
    return {'forward_displacement_m':dx,'fall_m':-dz,'tool_separation_m':separation}


def run(c,robot,p):
    if c.mode!='sdk_simulation' or c.sim is not None or not robot.identity:
        raise ValueError('场景参考点取投仅允许身份确认的官方仿真')
    scene=c.official_scene
    if scene is None:raise RuntimeError('官方场景观测未启动')
    report={'passed':False,'localization':p['localization'],'robot_control':'official_sdk_wbc',
            'hardware_verified':False,'max_allowed_payload_drift_m':p.get('max_payload_drift_m',.006),'stages':[],'throw_samples':[],'started_at':time.time()}
    base=robot.observe();deadline=time.monotonic()+120
    held_reference=None
    def check():
        if time.monotonic()>deadline:raise RuntimeError('官方取投超过120秒')
        return c._guard(robot,base,contact=False,vision=False)
    def locate_arrow():
        if p['localization']!='official_yolo_rgbd':
            raise RuntimeError('当前用户流程只允许YOLO抓点，禁止场景坐标回退')
        vision=getattr(c,'official_vision',None)
        if vision is None:raise RuntimeError('官方YOLO识别未启动')
        c.phase('sdk_scanning','右腕YOLO实时识别箭羽与箭轴，等待稳定RGB-D抓点')
        until=time.monotonic()+12;reason='尚无抓点'
        while time.monotonic()<until:
            check()
            try:
                point=vision.grasp_target()
                report['yolo_target']=vision.snapshot()[0]
                return point
            except RuntimeError as exc:reason=str(exc)
            c.cancel.wait(.05)
        raise RuntimeError('未获得YOLO抓点：'+reason)
    def bounded(pose):
        v=np.asarray(pose,float)
        if v.shape!=(7,) or not np.isfinite(v).all() or np.any(v[:3]<[-.1,-.5,.9]) or np.any(v[:3]>[.7,.05,1.8]):
            raise RuntimeError('目标超出已验证的仿真取投空间')
        if abs(np.linalg.norm(v[3:])-1)>.001:raise RuntimeError('姿态四元数无效')
    def relative(obs):
        return scene.payload_relative()
    def contact(obs):
        drift=float(np.linalg.norm(relative(obs)-held_reference))
        report['max_payload_drift_m']=max(report.get('max_payload_drift_m',0),drift)
        if drift>p.get('max_payload_drift_m',.006):
            report['slip_evidence']={'reference':held_reference.tolist(),'relative':relative(obs).tolist(),'tcp':obs['right_pose'],'object':scene.object_pose(),'grip':robot.feedback()}
            raise RuntimeError(f'箭矢相对夹爪滑移{drift*1000:.1f}毫米，停止并保持夹爪')
    def record(stage):
        obs=check();q,t=robot.feedback()
        item={'stage':stage,'pose':obs['right_pose'],'joints':obs['right_joints'],
              'arrow':scene.object_pose(),'grip_q':q,'grip_torque':t}
        report['stages'].append(item);return item
    def wait(seconds):
        until=time.monotonic()+seconds
        while time.monotonic()<until:
            obs=check()
            if held_reference is not None:contact(obs)
            c.cancel.wait(.02)
    def grip(target):
        q0=robot.feedback()[0];start=time.monotonic()
        while time.monotonic()-start<1.5:
            check();robot.grip(q0+(target-q0)*min(1.,time.monotonic()-start));c.cancel.wait(.01)
    def move(target,label,speed=.04,tolerance=.003):
        bounded(target);robot.bot.reset_wbc_first_loop()
        origin=np.asarray(check()['right_pose']);target=np.asarray(target)
        angle=2*np.arccos(np.clip(abs(origin[3:]@target[3:]),0,1))
        duration=max(1.,np.linalg.norm(target[:3]-origin[:3])/speed,angle/.5)
        c.phase(label,{'approaching':'WBC接近箭身','grasping':'WBC对齐抓点','test_lift':'试提15毫米并验证箭矢跟随',
                     'extracting':'WBC抽出箭筒','preparing':'WBC移到起投位'}[label]);start=time.monotonic();last=start;progress=0.;previous=origin.copy()
        while time.monotonic()-start<duration*3+4:
            obs=check();now=time.monotonic()
            if np.linalg.norm(np.asarray(obs['right_pose'][:3])-previous[:3])<.008:
                progress+=min(now-last,.02)
            last=now;u=min(1.,progress/duration)
            pose=np.r_[origin[:3]+(target[:3]-origin[:3])*u,slerp(origin[3:],target[3:],u)]
            previous=pose.copy()
            actual=np.asarray(obs['right_pose']);error=float(np.linalg.norm(actual[:3]-pose[:3]))
            if error>.05:
                report['tracking_failure']={'phase':label,'target':pose.tolist(),'actual':actual.tolist(),'joint_velocity':obs['right_velocity'],'control':str(robot.bot.get_control_rights_status()),'age_s':time.time()-scene.object_pose()['received_at']}
                raise RuntimeError(label+'：WBC跟随误差超过50毫米')
            if held_reference is not None:contact(obs)
            robot.bot.set_cartesian_pose(robot.parts[1:],[base['poses'][1],pose.tolist()],
                control_way='direct',use_wbc=True,add_default_torso=True,dt=.004)
            if u>=1 and np.linalg.norm(actual[:3]-target[:3])<tolerance and abs(actual[3:]@target[3:])>.999:
                return record(label)
            c.cancel.wait(max(0,.004-(time.monotonic()-now)))
        report['tracking_timeout']={'phase':label,'progress':progress,'duration':duration,'target':target.tolist(),'actual':obs['right_pose']}
        raise RuntimeError(label+'：WBC未到达位置容差范围')
    try:
        check();robot.acquire();robot.bot.set_head_follow_effector(False)
        c.update(holding=False,localization_source=p['localization'],sdk_connection={'readable':True,'motion_verified':False,'backend':'official_sdk_wbc'})
        c.phase('scene_preparing','新一轮：官方SDK回到取箭准备位，然后恢复场景箭矢')
        # Deliberate new-round reset; never repeated after grasp or after failure.
        grip(0)
        names=[robot.bot.torso_name,robot.bot.arm_right_name]
        startq=[np.asarray(q) for q in robot.bot.get_current_joints_position(names)]
        targetq=[np.asarray([.27,-.54,.27,0]),np.asarray(p['recognition_right_joints_rad'])]
        lo,hi=robot.bot.get_joints_position_limit(names);vel=robot.bot.get_joints_velocity_limit(names)
        duration=5.
        for q,a,b,v,q0 in zip(targetq,lo,hi,vel,startq):
            if np.any(q<np.asarray(a)) or np.any(q>np.asarray(b)):raise RuntimeError('准备位关节超过官方限位')
            duration=max(duration,float(np.max(1.5*abs(q-q0)/np.asarray(v))))
        start=time.monotonic()
        while time.monotonic()-start<duration+.5:
            check();u=min(1.,(time.monotonic()-start)/duration);u=u*u*(3-2*u)
            robot.bot.set_joints_position(names,[(a+(b-a)*u).tolist() for a,b in zip(startq,targetq)],
                control_way='direct',use_wbc=False,add_default_torso=False,dt=.01)
            c.cancel.wait(.01)
        # Refresh held torso/left poses after explicit preparation.
        base=robot.observe();scene.reset_arrow_for_new_round();wait(1)
        point=locate_arrow()
        if not (.35<point[0]<.6 and -.35<point[1]<-.1 and 1.<point[2]<1.3):raise RuntimeError('箭矢未回到初始箭筒范围')
        record('start');grip(100);record('empty_closed');grip(0)
        # Keep the validated vertical pad attitude during extraction; tilting
        # the wrist with the resting shaft pushes wrist-6 into its lower limit.
        quat=np.array([0,0,np.sqrt(.5),np.sqrt(.5)])
        offset=pose_matrix([0,0,0,*quat])[:3,:3]@[0,-.040,0]
        report['grasp_orientation_xyzw']=quat.tolist();report['tool_to_grasp_world_m']=offset.tolist()
        target=np.r_[point-offset,quat];approach=target.copy();approach[0]-=.08
        move(approach,'approaching',.05)
        target[:3]=locate_arrow()-offset;move(target,'grasping',.02)
        c.phase('closing','闭爪；随后用实际箭矢运动验证夹持');grip(100);record('closed')
        held_reference=relative(check());c.update(holding=True)
        before=scene.grasp_point();lift=target.copy();lift[2]+=.015
        move(lift,'test_lift',.015);wait(.3)
        delta=scene.grasp_point()-before;report['lift_delta_m']=delta.tolist()
        if abs(delta[2]-.015)>.006 or np.linalg.norm(delta[:2])>.008:raise RuntimeError('试提时箭矢没有跟随，禁止投掷')
        extracted=target.copy();extracted[2]+=.32;move(extracted,'extracting',.04,.015)
        # The vertical extraction ends near wrist-6's official lower limit.
        # Use a verified official joint-space transfer, rather than forcing WBC
        # through the wrist singularity. The subsequent throw is Cartesian WBC.
        c.phase('preparing','官方SDK缓慢收臂到起投位')
        q0=np.asarray(check()['right_joints']);q1=np.asarray(p['ready_right_joints_rad'])
        lower,upper,velocity=robot.throw_limits()
        if np.any(q1<lower) or np.any(q1>upper):raise RuntimeError('起投关节姿态越界')
        held_q=robot.bot.get_current_joints_position(robot.parts)
        min_distance=float('inf')
        for u in np.linspace(0,1,41):
            check();q=(q0+(q1-q0)*u).tolist()
            fk=robot.bot.get_forward_kinematics(robot.parts,[held_q[0],held_q[1],q])
            bounded(fk[robot.bot.arm_right_name])
            distance,*_=robot.bot.get_self_closest_point(held_q[0],held_q[1],q)
            min_distance=min(min_distance,float(distance))
            if not np.isfinite(distance) or distance<0:raise RuntimeError('官方碰撞检查拒绝收臂路径')
        report['ready_transfer_min_self_distance_m']=min_distance
        duration=max(6.,float(np.max(1.5*abs(q1-q0)/np.minimum(velocity,.5))))
        start=time.monotonic()
        while time.monotonic()-start<duration+1:
            obs=check();contact(obs);u=min(1.,(time.monotonic()-start)/duration);u=u*u*(3-2*u)
            robot.bot.set_joints_position([robot.bot.arm_right_name],[(q0+(q1-q0)*u).tolist()],
                control_way='direct',use_wbc=False,add_default_torso=False,dt=.01)
            c.cancel.wait(.01)
        bounded(check()['right_pose']);record('preparing')
        robot.bot.reset_wbc_first_loop()
        a=scene.object_pose()['pose'];wait(2);b=scene.object_pose()['pose']
        report['hold_drift_m']=float(np.linalg.norm(np.asarray(a[:3])-b[:3]))
        if report['hold_drift_m']>.006:raise RuntimeError('起投位箭矢漂移超限')
        record('hold_verified')
        def sample(kind,t,obs,released):
            row={'phase':kind,'t':t,'tcp':obs['right_pose'],'object':scene.object_pose()['pose'],'released':released}
            report['throw_samples'].append(row)
            if released and 'release' not in report:report['release']=row
        throw_run(c,robot,p['throw'],contact_check=contact,pose_check=bounded,sample=sample)
        held_reference=None;wait(1)
        release=report.get('release')
        if release is None:raise RuntimeError('没有发出松爪指令')
        final=scene.object_pose();obs=check()
        evidence=release_evidence(release['object'],final['pose'],scene.grasp_point(),obs['right_pose'])
        report.update(final_object=final,**evidence);dx=evidence['forward_displacement_m']
        report['passed']=True
        c.update(holding=False,sdk_connection={'readable':True,'motion_verified':True,'backend':'official_sdk_wbc'},planar_throw_result={**c.state.get('planar_throw_result',{}),
                 'physical_release_verified':True,'forward_displacement_m':dx,'localization':'official_scene_tf'},
                 official_round_result={k:v for k,v in report.items() if k not in ('stages','throw_samples')})
        c.phase('throw_done','官方仿真取投通过：箭矢已向前离手；可再次点击开始新一轮')
    except Exception as exc:
        report['error']=str(exc);robot.halt();raise
    finally:
        report['throw_result']=c.state.get('planar_throw_result');report['throw_failure']=c.state.get('planar_failure')
        report['finished_at']=time.time()
        report_path('official-last-round.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
