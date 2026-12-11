from .runtime_data import report_path
"""Official SDK/WBC staged sequence. Only original-YOLO RGB-D sets grasp targets."""
import json,time
from pathlib import Path
import numpy as np
from .base_observation import check_base_motion
from .perception import pose_matrix
from .official_throw import slerp
ROOT=Path(__file__).resolve().parents[2]

def grasp_target_pose(point,quat,outward_shift_m):
    """Place the detected shaft farther along the pads, away from the palm.

    Official tool frame: -Y points toward fingertips. This does not move
    the YOLO grasp point along the arrow; it changes the tool's insertion.
    """
    shift=float(outward_shift_m)
    if not np.isfinite(shift) or not 0<=shift<=.015:
        raise ValueError('仿真夹持外移量必须在0到15毫米之间')
    point=np.asarray(point,float);quat=np.asarray(quat,float)
    if point.shape!=(3,) or quat.shape!=(4,) or not np.isfinite(np.r_[point,quat]).all():
        raise ValueError('抓点或夹爪姿态无效')
    local=np.array([0.,-.040-shift,0.])
    rotation=pose_matrix([0,0,0,*quat])[:3,:3]
    return np.r_[point-rotation@local,quat],local

def arm_geometry(joints,torso_pose):
    """Forward-only angle measurement; all commands still go through SDK/WBC."""
    g=json.loads((ROOT/'config/official_arm_geometry.json').read_text())
    r=pose_matrix(torso_pose)[:3,:3];upper=None
    for i,(quat,q) in enumerate(zip(g['mount_quaternions_wxyz'],joints)):
        w,x,y,z=quat
        mount=pose_matrix([0,0,0,x,y,z,w])[:3,:3]
        co,si=np.cos(q),np.sin(q);rz=np.array([[co,-si,0],[si,co,0],[0,0,1]])
        r=r@mount@rz
        if i==2:upper=r@np.array(g['upper_vector'])
    forearm=r@np.array(g['forearm_vector'])
    angle=np.degrees(np.arccos(np.clip(-upper@forearm/np.linalg.norm(upper)/np.linalg.norm(forearm),-1,1)))
    return {'upper_elevation_deg':float(np.degrees(np.arcsin(upper[2]/np.linalg.norm(upper)))),'elbow_interior_deg':float(angle),'upper_vector_m':upper.tolist(),'forearm_vector_m':forearm.tolist()}

class Sequence:
    def __init__(self,robot,scene,vision,cancel,emit=lambda *_:None,guard=lambda:None,invalidate_vision=lambda:None):
        self.robot=robot;self.scene=scene;self.vision=vision;self.cancel=cancel;self.emit=emit
        self.guard=guard;self.invalidate_vision=invalidate_vision
        self.base=robot.observe();self.reference=None;self.started=time.monotonic()
        self.report={'scope':'pick_only','passed':False,'full_round_passed':False,'robot_control':'official_sdk_wbc','localization':'official_yolo_rgbd','stages':[],'motion_samples':[]}
    def check(self):
        self.guard()
        if self.cancel.is_set():raise RuntimeError('收到停止请求')
        if time.monotonic()-self.started>240:raise RuntimeError('分段验证超过240秒')
        obs=self.robot.observe()
        check_base_motion(self.report,obs,self.base['base'],time.monotonic()-self.started,
                          simulation=getattr(self.robot,'identity',None) is not None)
        if self.reference is not None:
            drift=float(np.linalg.norm(self.scene.payload_relative()-self.reference))
            self.report['max_payload_drift_m']=max(self.report.get('max_payload_drift_m',0),drift)
            if drift>.01:raise RuntimeError(f'箭矢滑移{drift*1000:.1f}mm超过10mm仿真限值')
        return obs
    def wait(self,seconds):
        end=time.monotonic()+seconds
        while time.monotonic()<end:self.check();self.cancel.wait(.01)
    def record(self,name):
        obs=self.check();row={'stage':name,**obs,'gripper':self.robot.feedback(),'object':self.scene.object_pose()}
        self.report['stages'].append(row);return row
    def move(self,target,label,speed=.03,tolerance=.003):
        target=np.array(target,float)
        if target.shape!=(7,) or not np.isfinite(target).all() or np.any(target[:3]<[-.15,-.6,.85]) or np.any(target[:3]>[.75,.05,1.85]):raise RuntimeError('末端目标超出仿真验证范围')
        held=self.check();origin=np.array(held['right_pose']);angle=2*np.arccos(np.clip(abs(origin[3:]@target[3:]),0,1))
        duration=max(.5,np.linalg.norm(target[:3]-origin[:3])/speed,angle/.70)
        message={'approaching':'伸手接近箭矢','grasping':'对齐箭身抓取点','test_lift':'试提，检查箭矢是否夹稳','extracting':'从箭筒中提起箭矢','ready_clearance':'将箭尖提过箭筒口'}.get(label,label)
        self.emit(label,message);self.robot.bot.reset_wbc_first_loop()
        t=time.monotonic();last=t;progress=0.;previous=origin.copy();sample_time=0
        while time.monotonic()-t<3*duration+8:
            obs=self.check();now=time.monotonic();actual=np.array(obs['right_pose'])
            if np.linalg.norm(actual[:3]-previous[:3])<.008:progress+=min(now-last,.02)
            last=now;u=min(1,progress/duration)
            cmd=np.r_[origin[:3]+(target[:3]-origin[:3])*u,slerp(origin[3:],target[3:],u)]
            previous=cmd
            error=float(np.linalg.norm(actual[:3]-cmd[:3]))
            if now-sample_time>.1:
                self.report['motion_samples'].append({'stage':label,'t':now-t,'progress':progress,'actual':actual.tolist(),'cmd':cmd.tolist(),'error_m':error,'joints':obs['right_joints']});sample_time=now
                if len(self.report['motion_samples'])%30==0:self.save()
            if error>.04:raise RuntimeError(label+' WBC跟随误差超过40mm')
            self.robot.bot.set_cartesian_pose(self.robot.parts,[held['poses'][0],held['poses'][1],cmd.tolist()],control_way='direct',use_wbc=True,add_default_torso=False,dt=.01)
            if u>=1 and np.linalg.norm(actual[:3]-target[:3])<tolerance and abs(actual[3:]@target[3:])>.999:
                self.wait(.3);return self.record(label)
            self.cancel.wait(max(0,.01-(time.monotonic()-now)))
        raise RuntimeError(label+' WBC运动未在时限内到达目标')
    def acquire(self):
        if self.robot.identity is None:raise RuntimeError('此取箭配置仅用于已核验的官方仿真')
        self.robot.acquire();self.robot.bot.set_head_follow_effector(False)
        self.report['wbc_tracking_weights']={'torso':100.,'left_ee':100.,'right_ee':100.}
        if self.robot.bot.set_wbc_tracking_weights(100.,100.,100.)!='success':
            raise RuntimeError('官方WBC权重设置未确认')
    def prepare_observation(self):
        self.emit('preparing_camera','官方SDK恢复腕部观察姿态')
        b=self.robot.bot;p=json.loads((ROOT/'config/official_fixture.json').read_text())
        import yaml,astribot_sdk
        profile=yaml.safe_load((Path(astribot_sdk.__file__).parent/'robot_config/astribot_t1_v3/profile/robot_profile.yaml').read_text())
        # Keep the chassis in the same position/velocity packet as the arm.
        # Explicit velocities avoid differentiating an SDK target from before
        # the simulation reset when this first upper-body command is sent.
        names=list(self.robot.parts)+[b.chassis_name];q0=b.get_current_joints_position(names)
        q1=[[.27,-.54,.27,0],profile['poses']['home'][b.arm_left_name],p['recognition_right_joints_rad'],list(self.base['base'])]
        lower,upper=b.get_joints_position_limit(names)
        for q,lo,hi in zip(q1,lower,upper):
            if np.any(np.array(q)<lo) or np.any(np.array(q)>hi):raise RuntimeError('观察姿态超过官方关节限位')
        start=time.monotonic()
        while time.monotonic()-start<6.5:
            self.check();progress=min(1,(time.monotonic()-start)/6);u=progress*progress*(3-2*progress)
            speeds=[((np.array(z)-a)*progress*(1-progress)).tolist() for a,z in zip(q0,q1)]
            b.set_joints_position(names,[(np.array(a)+(np.array(z)-a)*u).tolist() for a,z in zip(q0,q1)],velocity=speeds,control_way='direct',use_wbc=False,add_default_torso=False,dt=.01)
            self.cancel.wait(.01)
        # Explicitly end the previous WBC/direct stream before the observation
        # pause; otherwise a stale stream can resume when its packet times out.
        self.robot.halt()
        self.wait(1)
    def clear_target(self):
        getattr(self,'invalidate_vision',lambda:None)()

    def reset(self):
        self.clear_target()
        self.report['scope']='simulation_reset';self.acquire()
        self.emit('resetting_scene','官方仿真整场景归零：底盘、手臂和箭矢')
        self.robot.halt()
        epoch=self.scene.reset_simulation_for_new_round(self.guard)
        b=self.robot.bot
        # The SDK position filter still remembers the pre-reset base target.
        # Replace it with an explicit direct zero command and wait for fresh
        # SDK feedback before starting a new motion episode.
        t=time.monotonic();settled=None
        while time.monotonic()-t<10:
            self.guard()
            b.set_joints_position([b.chassis_name],[[0.,0.,0.]],velocity=[[0.,0.,0.]],control_way='direct',use_wbc=False,add_default_torso=False,dt=.01)
            obs=self.robot.observe()
            self.report.setdefault('reset_settle_samples',[]).append({'t':time.monotonic()-t,'base':obs['base'],'velocity':obs['base_velocity']})
            stable=np.linalg.norm(obs['base'])<.001 and np.linalg.norm(obs['base_velocity'])<.003
            settled=(settled or time.monotonic()) if stable else None
            if settled is not None and time.monotonic()-settled>.5:break
            self.cancel.wait(.01)
        else:raise RuntimeError('官方重置后SDK底盘反馈未停稳归零')
        self.scene.complete_simulation_reset(epoch,confirmed_base=obs['base'])
        b.reset_wbc_first_loop()
        self.restore_observation_base()
        self.base=self.robot.observe()
        self.robot.grip(0);self.wait(1);self.emit('reset_opened','夹爪已张开，恢复观察姿态')
        self.prepare_observation();self.scene.reset_arrow_for_new_round();self.wait(1);self.clear_target()
        self.find_target()
        self.report['reset_passed']=True;self.report['passed']=True
    def restore_observation_base(self):
        """After official world reset, use SDK for the verified straight retreat."""
        self.emit('resetting_base','底盘自动回到取箭位置，无需手动驾驶')
        b=self.robot.bot;start=np.asarray(self.robot.observe()['base']);target=np.array([-.1615,0.,0.])
        if np.linalg.norm(start)>.002:raise RuntimeError('官方重置后底盘没有归零')
        t=time.monotonic();settled=None
        while time.monotonic()-t<24:
            self.guard()
            if self.cancel.is_set():raise RuntimeError('收到停止请求')
            obs=self.robot.observe();q=np.asarray(obs['base'])
            if not np.isfinite(q).all() or abs(q[1])>.005 or abs(q[2])>.001:
                raise RuntimeError('自动归位底盘偏离直线路径')
            progress=min(1,(time.monotonic()-t)/12)
            u=progress*progress*(3-2*progress)
            velocity=(target-start)*(6*progress*(1-progress)/12)
            b.set_joints_position([b.chassis_name],[(start+(target-start)*u).tolist()],velocity=[velocity.tolist()],control_way='direct',use_wbc=False,add_default_torso=False,dt=.01)
            if u>=1:self.emit_once_base_settling()
            arrived=u>=1 and np.linalg.norm(q-target)<.001 and np.linalg.norm(obs['base_velocity'])<.002
            settled=(settled or time.monotonic()) if arrived else None
            if settled is not None and time.monotonic()-settled>=1.:
                self.report['base_reset']={'target':target.tolist(),'actual':q.tolist(),'velocity':obs['base_velocity'],'continuous_still_s':time.monotonic()-settled}
                return
            self.cancel.wait(.01)
        raise RuntimeError('底盘自动归位超时')
    def emit_once_base_settling(self):
        if not getattr(self,'_base_settling_announced',False):
            self._base_settling_announced=True
            self.emit('settling_base','底盘已归位，等待连续停稳后再恢复手臂')
    def find_target(self):
        """Bounded observation-only wrist search, never a grasp-point fallback."""
        self.emit('recognizing','等待YOLO抓点，检出后锁定')
        b=self.robot.bot
        baseline=np.array(self.check()['right_joints'])
        nominal=np.array(json.loads((ROOT/'config/official_fixture.json').read_text())['recognition_right_joints_rad'])
        baseline[5:7]=nominal[5:7]
        lo,hi=b.get_joints_position_limit([b.arm_right_name])
        for joint,offset in [(None,0.),(5,0.),(5,.04),(5,-.04),(5,.08),(5,-.08),(6,.04),(6,-.04),(5,.02),(5,-.02),(5,.06),(5,-.06),(5,.10),(6,.08),(6,-.08),(6,.12),(6,-.12)]:
            if joint is not None:
                if self.robot.feedback()[0]>10:raise RuntimeError('夹爪已闭合，禁止观察扫描')
                self.clear_target()
                self.emit('observing','轻转手腕，寻找清晰箭羽')
                q0=np.array(self.check()['right_joints']);goal=baseline.copy();goal[joint]+=offset
                if np.any(goal<lo[0]) or np.any(goal>hi[0]):continue
                t=time.monotonic()
                while time.monotonic()-t<1.2:
                    self.check();u=min(1,(time.monotonic()-t));u=u*u*(3-2*u)
                    b.set_joints_position([b.arm_right_name],[(q0+(goal-q0)*u).tolist()],control_way='direct',use_wbc=False,add_default_torso=False,dt=.01)
                    self.cancel.wait(.01)
                self.wait(.6);self.clear_target()
            deadline=time.monotonic()+3;v=None
            while time.monotonic()<deadline:
                self.check();v=self.vision()
                if v.get('ready') and v.get('target'):
                    self.report['observation_search']={'joint':joint+1 if joint is not None else None,'offset_rad':offset,'target':v}
                    return v
                self.cancel.wait(.05)
        raise RuntimeError('观察范围内未取得可信YOLO抓点：'+str((v or {}).get('message','')))
    def pick(self):
        if self.robot.feedback()[0]>10:raise RuntimeError('夹爪已闭合，不能自动张爪重试；请先重置仿真取箭')
        self.acquire();self.robot.grip(0);self.wait(.5)
        # Preserve the verified observation angle found by reset; returning
        # to one fixed wrist pose would discard that freshly confirmed view.
        v=self.find_target()
        self.report['yolo_target']=v
        point=np.array(v['target']['xyz']);quat=np.array([0.,0.,np.sqrt(.5),np.sqrt(.5)])
        profile=json.loads((ROOT/'config/official_fixture.json').read_text())
        shift=profile.get('grasp_outward_shift_m',0.)
        target,local=grasp_target_pose(point,quat,shift)
        self.report['grasp_placement']={'outward_shift_m':float(shift),
            'shaft_point_in_tool_m':local.tolist(),'scope':'official_simulation_only',
            'dynamic_validation':'pending' if shift else 'legacy'}
        approach=target.copy();approach[0]-=.07
        self.report['latched_grasp_target']=target.tolist();self.record('recognized')
        # A single stationary-camera localization is latched for this bounded
        # approach. Camera occlusion during approach never switches to scene TF.
        self.report['pick_speed_scale']=2.0
        self.report['pick_linear_speed_m_s']={'approaching':.04,'grasping':.02,'test_lift':.02,'extracting':.04}
        self.move(approach,'approaching',.04)
        self.move(target,'grasping',.02)
        self.report['possibly_holding']=True
        self.emit('closing','闭爪并验证试提');self.robot.grip(100);self.wait(1.5);self.record('closed')
        self.reference=self.scene.payload_relative();self.report['payload_reference']=self.reference.tolist();before=self.scene.grasp_point()
        lifted=target.copy();lifted[2]+=.015;self.move(lifted,'test_lift',.02);self.wait(.5)
        delta=self.scene.grasp_point()-before;self.report['lift_delta_m']=delta.tolist()
        if abs(delta[2]-.015)>.006 or np.linalg.norm(delta[:2])>.008:raise RuntimeError('试提箭矢没有正确跟随')
        extracted=target.copy();extracted[2]+=.32;self.move(extracted,'extracting',.04,.006)
        self.wait(1);self.record('picked');self.report['pick_passed']=True;self.report['passed']=True
    def raise_ready(self,clear_first=True):
        """Public SDK joint targets routed through WBC, validated against feedback."""
        import math
        self.report['scope']='pick_and_ready';self.report['passed']=False
        self.emit('ready_clearance','先将箭尖提过箭筒口')
        if clear_first:
            clear=np.array(self.check()['right_pose']);clear[2]+=.04
            self.move(clear,'ready_clearance',.04,.006)
        arrow=self.scene.object_pose()['pose']
        tip=(pose_matrix(arrow)@np.array([0.,0.,-.275,1.]))[:3]
        self.report['ready_tip_clearance_m']=float(tip[2]-1.05)
        if tip[2]<1.08:raise RuntimeError('箭尖尚未高于箭筒口30mm，不能转臂')
        b=self.robot.bot;held=self.check();qs=b.get_current_joints_position(self.robot.parts)
        # SDK-model offset between the T1 shoulder and elbow: x=30mm,z=270mm.
        alpha=math.atan2(.03,.27)
        goal=np.array([math.pi/2-alpha,0,math.pi/2,3*math.pi/4+alpha,0,0,0])
        lo,hi,vel=self.robot.throw_limits();q0=np.clip(np.array(held['right_joints']),lo,hi)
        if np.any(goal<lo) or np.any(goal>hi):raise RuntimeError('45度准备位超过官方关节限位')
        path=[]
        for u in np.linspace(0,1,31):
            q=q0+(goal-q0)*u
            fk=b.get_forward_kinematics(self.robot.parts,[qs[0],qs[1],q.tolist()])
            pose=np.array(fk[b.arm_right_name]);collision=b.get_self_closest_point(qs[0],qs[1],q.tolist())
            if collision[0]<.04:raise RuntimeError('起投路径自碰撞距离不足40mm')
            if pose[2]<1.38 or pose[2]>1.85:raise RuntimeError('起投路径高度超出验证范围')
            path.append({'u':float(u),'q':q.tolist(),'pose':pose.tolist(),'collision_distance_m':collision[0]})
        self.report['ready_path_fk']=path
        self.save()
        self.report['ready_target_joints']=goal.tolist()
        self.report['ready_target_pose']=path[-1]['pose']
        distance=sum(np.linalg.norm(np.array(a['pose'][:3])-z['pose'][:3]) for a,z in zip(path[1:],path[:-1]))
        duration=max(4.,distance/.05,float(np.max(abs(goal-q0)))/.4)
        if b.set_wbc_tracking_weights(100.,100.,100.,0.,100.)!='success':raise RuntimeError('右肘WBC权重设置失败')
        self.report['ready_wbc_weights']=[100.,100.,100.,0.,100.]
        b.reset_wbc_first_loop();self.emit('raising_ready','官方WBC抬臂到45度投掷准备位')
        start=last=time.monotonic();progress=0.;previous_pose=np.array(held['right_pose']);sample_t=0
        while time.monotonic()-start<duration*4+8:
            obs=self.check();now=time.monotonic();actual=np.array(obs['right_joints'])
            if np.linalg.norm(np.array(obs['right_pose'][:3])-previous_pose[:3])<.008:progress+=min(now-last,.02)
            last=now;u=min(1,progress/duration);q=q0+(goal-q0)*u
            expected=np.array(b.get_forward_kinematics(self.robot.parts,[qs[0],qs[1],q.tolist()])[b.arm_right_name]);previous_pose=expected
            pose_error=float(np.linalg.norm(np.array(obs['right_pose'][:3])-expected[:3]))
            if now-sample_t>.1:
                self.report['motion_samples'].append({'stage':'raising_ready','t':now-start,'u':u,'joints':actual.tolist(),'command_joints':q.tolist(),'actual':obs['right_pose'],'cmd_pose':expected.tolist(),'error_m':pose_error});sample_t=now
                if len(self.report['motion_samples'])%20==0:self.save()
            if pose_error>.04:raise RuntimeError('起投WBC末端跟随误差超过40mm')
            if np.any(actual<lo-.002) or np.any(actual>hi+.002):raise RuntimeError('起投实际关节超限（含0.002rad反馈容差）')
            b.set_joints_position(self.robot.parts,[qs[0],qs[1],q.tolist()],control_way='direct',use_wbc=True,add_default_torso=False,dt=.01)
            if u>=1 and pose_error<.006 and abs(np.array(obs['right_pose'][3:])@expected[3:])>.999:
                self.wait(1);final=self.record('ready45');geometry=arm_geometry(final['right_joints'],final['poses'][0]);self.report['ready_geometry']=geometry
                if abs(geometry['upper_elevation_deg'])>5 or abs(geometry['elbow_interior_deg']-45)>5:raise RuntimeError('实际大臂水平或45度夹角检查未通过：'+str(geometry))
                self.report['ready_passed']=True;self.report['passed']=True;return
            self.cancel.wait(max(0,.01-(time.monotonic()-now)))
        raise RuntimeError('官方WBC未到达45度起投姿态')
    def save(self):
        report_path('official-sequence-latest.json').write_text(json.dumps(self.report,ensure_ascii=False,indent=2))
