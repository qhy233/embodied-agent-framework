"""Single-pick state machine; perception and SDK have separate owned workers."""
from __future__ import annotations
from collections import deque
import base64
import copy
import json
import hashlib
import os
from pathlib import Path
import threading
import time
import cv2
import numpy as np
from .perception import Detector, ImageArrowDetector, Frame, Stability, calibration_errors, confirm_shaft, pose_matrix, vector, shaft_depth, deproject
from .hardware import Camera, Robot, MockRobot

ROOT=Path(__file__).resolve().parents[2]
ACTIVE={'opening','approaching','rechecking','closing','verifying','test_lift','lift_check','extracting','preparing'}


def motion_errors(c):
    errors=calibration_errors(c)
    if not c['motion_enabled']: errors.append('当前配置未开启 SDK 运动')
    if not c['command_frame_verified']: errors.append('尚未确认 WBC 指令坐标系为 chassis')
    for key,n in [('grasp_quaternion_xyzw',4),('ee_to_grasp_point_m',3),('approach_offset_m',3),('prepare_pose',7),('workspace_min_m',3),('workspace_max_m',3)]:
        try: vector(c.get(key),n,key)
        except (ValueError,TypeError): errors.append(f'待设置 {key}')
    for key in ['gripper_open_q','gripper_closed_q','gripper_contact_q_min','gripper_contact_q_max','gripper_min_abs_torque']:
        v=c.get(key)
        if not isinstance(v,(int,float)) or not np.isfinite(v): errors.append(f'待标定 {key}')
    if not c.get('gripper_calibration_id'): errors.append('尚未登记空夹/夹箭反馈标定')
    if errors: return errors
    if np.any(np.array(c['workspace_min_m'])>=c['workspace_max_m']): errors.append('工作空间上下界错误')
    if abs(np.linalg.norm(c['grasp_quaternion_xyzw'])-1)>.02 or abs(np.linalg.norm(c['prepare_pose'][3:])-1)>.02: errors.append('目标四元数未归一化')
    a,b=sorted([c['gripper_open_q'],c['gripper_closed_q']])
    if not a<c['gripper_contact_q_min']<c['gripper_contact_q_max']<b: errors.append('夹箭区间须严格位于空夹与全开之间')
    if c['gripper_min_abs_torque']<=0: errors.append('接触力矩阈值必须为正')
    return errors


def mock_config(c):
    c=copy.deepcopy(c)
    c.update(K=[[600,0,320],[0,600,240],[0,0,1]],image_size=[640,480],T_ee_camera=np.eye(4).tolist(),
             depth_aligned_to_color=True,calibration_id='FUNCTIONAL-MOCK-ONLY',motion_enabled=True,
             command_frame_verified=True,grasp_quaternion_xyzw=[0,0,0,1],ee_to_grasp_point_m=[0,0,0],
             approach_offset_m=[-.04,0,0],prepare_pose=[.4,-.25,.72,0,0,0,1],
             workspace_min_m=[.1,-.6,.1],workspace_max_m=[.9,.2,1.2],max_speed_m_s=.5,
             gripper_open_q=1.,gripper_closed_q=0.,gripper_contact_q_min=.15,gripper_contact_q_max=.45,
             gripper_min_abs_torque=.1,gripper_calibration_id='FUNCTIONAL-MOCK-ONLY',recognition_pose=[.4,-.25,.6,0,0,0,1])
    return c


class PickController:
    ACTIONS=('pick_scan','pick_start','pick_stop','pick_reset','pick_heartbeat','pick_mock_scenario','pick_reload_config','pick_sim_reset','pick_sim_vision','throw_begin','throw_input','sim_drive_begin','sim_drive_input','sim_restart','sdk_check','sdk_round','sdk_pick','sdk_pick_ready','sdk_pick_reset','sdk_teleop_begin','sdk_teleop_input','sdk_throw_trial','sdk_throw_commit')
    def __init__(self,mode=None,config=None):
        self.mode=mode or os.getenv('TOUHU_BACKEND') or os.getenv('ASTRIBOT_APP_MODE','real')
        if self.mode not in ('mock','mujoco','real','sdk_simulation'):raise ValueError('未知机器人后端')
        self.sim=None;self.sim_vision='image' if self.mode=='mujoco' else 'yolo'
        self.path=Path(os.getenv('TOUHU_CONFIG',str(ROOT/'config/pick.json')))
        self.config=config or json.loads(self.path.read_text())
        if self.mode=='mock': self.config=mock_config(self.config)
        if self.mode=='mujoco':
            from .simulation import Simulation,simulation_config
            self.sim=Simulation();self.config=simulation_config(self.config)
        self.recognition_pose=list(self.sim.initial_pose) if self.sim else copy.deepcopy(self.config.get('recognition_pose'))
        self.lock=threading.RLock(); self.cancel=threading.Event(); self.quit=threading.Event()
        self.pose_history=deque(maxlen=150)
        self.scan=False; self.job=None; self.owner=None; self.heartbeat=0.; self.observation=None
        self.vision_thread=None; self.robot_thread=None; self.target=None; self.preview=None
        self.scenario='success'; self.stability=Stability(); self.last_frame=None
        self.payload_root=None;self.root_stability=Stability()
        self.throw_input=None;self.throw_seq=-1;self.drive_input=None;self.drive_seq=-1
        self.teleop_input=None;self.teleop_seq=-1;self.teleop_origin=None;self.teleop_offset=0.;self.teleop_vertical=0.;self.teleop_payload=None
        from .throw_gate import ThrowGate
        self.throw_gate=ThrowGate();self.throw_locked=False;self.throw_reset_id=None
        self.official_profile=json.loads(Path(os.getenv('TOUHU_THROW_CONFIG',str(ROOT/'config/official_throw.json'))).read_text())
        self.state={'phase':'idle','busy':False,'holding':False,'mode':self.mode,'message':'将机器人移动到箭筒前方，然后开启识别',
                    'target':None,'grip':None,'history':[],'checks':{},'config_errors':motion_errors(self.config)}
        self.fixture_profile=None
        if self.mode=='sdk_simulation' and os.getenv('TOUHU_OFFICIAL_LOCALIZATION') in ('scene_tf','yolo_rgbd'):
            self.fixture_profile=json.loads((ROOT/'config/official_fixture.json').read_text())
        self.official_scene=None
        self.official_vision=None
        if self.mode=='sdk_simulation' and os.getenv('TOUHU_OFFICIAL_SCENE_VIEW')=='1':
            from .official_scene import OfficialScene
            self.official_scene=OfficialScene()
            if os.getenv('TOUHU_OFFICIAL_LOCALIZATION')=='yolo_rgbd':
                from .official_vision import OfficialYoloVision
                self.official_vision=OfficialYoloVision(self.official_scene,self.config,ROOT)
    def update(self,**items):
        with self.lock:self.state.update(items)
    def phase(self,name,message):
        with self.lock:
            self.state.update(phase=name,message=message)
            self.state['history']=(self.state['history']+[{'phase':name,'message':message,'time':time.time()}])[-25:]
    def snapshot(self):
        with self.lock:
            s=copy.deepcopy(self.state);t=copy.deepcopy(self.target)
            if t:
                t['age_s']=round(time.time()-t['stamp'],3)
                t['ready']=bool(t['ready'] and t['age_s']<self.config['target_expiry_s'])
            if self.mode in ('real','sdk_simulation'):
                from .official_throw import configuration_errors
                s['official_blockers']=self._official_errors()
                s['official_pick_blockers']=self._official_pick_errors()
                s['official_ready_blockers']=s['official_pick_blockers']+([] if (self.fixture_profile or {}).get('ready_validated') is True else ['官方取箭到45度准备位尚未验证'])
                s['localization_source']=self.fixture_profile.get('localization','camera_rgbd') if self.fixture_profile else 'camera_rgbd'
                s['official_trial_profile']=self.fixture_profile['throw'] if self.fixture_profile else self.official_profile
                s['motion_backend']='official_sdk_wbc'
                s['official_teleop_available']=self.mode=='sdk_simulation' and not s['official_pick_blockers']
                s['official_throw_gate']={**self.throw_gate.status(time.monotonic(),self.throw_locked),'reset_id':self.throw_reset_id}
                s['official_teleop_arm_ready']=self.teleop_origin is not None and bool(self.state['holding'])
            s.update(target=t,preview=self.preview,scanning=self.scan,scenario=self.scenario,control_session=self.owner,
                     camera_name=self.config['camera_name'],offset_mm=self.config['grasp_offset_m']*1000,
                     robot_connected=self.observation is not None)
            if self.sim:s.update(simulation=self.sim.diagnostics(),overview=self.sim.overview,vision_source=self.sim_vision)
            elif self.official_scene:s.update(self.official_scene.snapshot())
            if self.official_vision:
                vision,overlay=self.official_vision.snapshot();s['official_vision']=vision;s['target']=vision.get('target')
                if overlay:s['preview']=overlay
            return s
    def action(self,name,p):
        with self.lock:
            if name not in self.ACTIONS: raise KeyError(name)
            if name=='pick_heartbeat':
                if p.get('session')==self.owner:self.heartbeat=time.monotonic()
                return {'success':True}
            if name=='pick_stop':
                self.cancel.set();self.scan=False
                if not self.state['busy']:self.phase('stopped','已停止识别；已有夹持不会自动松开')
                return {'success':True,'stopping':self.state['busy']}
            if name in ('sdk_throw_trial','sdk_throw_commit'):
                if self.mode!='sdk_simulation' or self.sim is not None:raise ValueError('快速投掷测试仅支持官方仿真')
                if self.state['busy']:raise ValueError('当前动作尚未完成')
                if self.throw_locked:raise ValueError('投出已锁定，请先重置下一轮')
                if name=='sdk_throw_commit':
                    if self.state['phase'] not in ('ready45','success'):raise ValueError('请先恢复投前准备状态')
                    if not self.state['holding'] or self.teleop_origin is None:raise ValueError('先完成取箭到准备位')
                    if not self.throw_gate.status(time.monotonic())['ready']:raise ValueError('尚未停稳，请松开移动键后等待按钮亮起')
                errors=self._official_pick_errors()
                if errors:raise ValueError('；'.join(errors))
                if not (self.fixture_profile or {}).get('ready_validated'):raise ValueError('准备位未验证')
                if p.get('confirmed') is not True:raise ValueError('请确认仿真投掷测试')
                owner=p.get('session')
                if not isinstance(owner,str) or not 8<=len(owner)<=100:raise ValueError('缺少控制会话')
                self.cancel.clear();self.owner=owner;self.heartbeat=time.monotonic()
                self.throw_locked=True;self.throw_gate.invalidate();self.teleop_input=None;self.teleop_seq=-1
                self.job={'kind':'sdk_throw_trial'};self.update(busy=True,official_throw_trial=None)
                self.phase('throw_test','开始官方仿真0.300秒前摆、0.270秒松爪测试');self._ensure_workers()
                return {'success':True,'accepted':True}
            if name=='sdk_teleop_begin':
                if self.throw_locked:raise ValueError('投出已锁定，不再接受移动控制')
                if self.mode!='sdk_simulation' or self.sim is not None:raise ValueError('键盘互动仅允许官方仿真')
                if self.state['busy']:raise ValueError('正在执行动作，暂不接受键盘移动')
                errors=self._official_pick_errors()
                if errors:raise ValueError('；'.join(errors))
                owner=p.get('session')
                if not isinstance(owner,str) or not 8<=len(owner)<=100:raise ValueError('缺少控制会话')
                self.throw_gate.invalidate()
                self.cancel.clear();self.owner=owner;self.teleop_input=None;self.teleop_seq=-1
                self.state['busy']=True;self.job={'kind':'sdk_teleop'}
                self.phase('sdk_teleop','等待新鲜键盘输入');self._ensure_workers()
                return {'success':True,'accepted':True}
            if name=='sdk_teleop_input':
                if self.throw_locked:raise ValueError('投出已锁定，不再接受移动控制')
                from .official_teleop import packet
                if self.mode!='sdk_simulation' or self.state['phase']!='sdk_teleop' or not self.state['busy']:raise ValueError('键盘控制会话已结束')
                if p.get('session')!=self.owner:raise ValueError('控制会话不匹配')
                seq,values=packet(p)
                if seq<=self.teleop_seq:raise ValueError('过期或重复的键盘输入')
                if (values[2] or values[3]) and (self.teleop_origin is None or not self.state['holding']):raise ValueError('先完成取箭到准备位，再微调末端')
                self.throw_gate.invalidate()
                if not self.state['holding'] and any(values) and self.official_vision:
                    self.official_vision.invalidate()
                self.teleop_seq=seq;self.teleop_input={'values':values,'received_at':time.monotonic()}
                return {'success':True}
            if name in ('sdk_check','sdk_round','sdk_pick','sdk_pick_ready','sdk_pick_reset'):
                if self.mode not in ('real','sdk_simulation') or self.sim is not None:raise ValueError('需要官方SDK后端，不接受本地IK')
                if self.state['busy']:raise ValueError('任务执行中')
                if name in ('sdk_pick','sdk_pick_ready','sdk_pick_reset'):
                    errors=self._official_pick_errors()
                    if errors:raise ValueError('独立取箭未就绪：'+'；'.join(errors))
                    if p.get('confirmed') is not True:raise ValueError('请确认仿真取箭操作')
                    if name=='sdk_pick_ready' and (self.fixture_profile or {}).get('ready_validated') is not True:raise ValueError('官方取箭到45度准备位尚未验证')
                    if name in ('sdk_pick','sdk_pick_ready'):
                        if self.state['holding']:raise ValueError('已持箭；先重置仿真取箭，不能自动张爪重试')
                        vision,_=self.official_vision.snapshot()
                        if not vision.get('ready'):raise ValueError('等待可信YOLO抓点：'+vision.get('message',''))
                if name=='sdk_round':
                    from .official_throw import configuration_errors
                    errors=self._official_errors()
                    if errors:raise ValueError('官方取投尚未就绪：'+'；'.join(errors))
                    if self.state['holding'] and not self.fixture_profile:raise ValueError('夹爪仍可能持箭，请先人工检查，不自动张爪重试')
                    if p.get('confirmed') is not True:raise ValueError('请确认开始官方取投')
                owner=p.get('session')
                if not isinstance(owner,str) or not 8<=len(owner)<=100:raise ValueError('缺少控制会话')
                self.cancel.clear();self.owner=owner;self.heartbeat=time.monotonic()
                self.throw_gate.invalidate()
                if name=='sdk_pick_reset':self.throw_locked=False;self.throw_reset_id=owner
                self.job={'kind':name,'return_to_recognition':self.state['phase']=='throw_done'}
                self.state.update(busy=True,throw_state=None,planar_throw=None,planar_throw_result=None,official_round_result=None,sdk_connection={'readable':False,'motion_verified':False})
                self.phase('sdk_checking' if name=='sdk_check' else 'opening',{'sdk_check':'检查官方SDK/WBC连接','sdk_pick':'官方YOLO独立取箭已开始','sdk_pick_ready':'两倍速取箭并进入45度准备位','sdk_pick_reset':'恢复仿真取箭场景','sdk_round':'官方SDK自动取投已开始'}[name])
                self._ensure_workers()
                return {'success':True,'accepted':True}
            if name=='sim_drive_input':
                if not self.sim or self.state['phase']!='drive_active' or not self.state['busy']:
                    raise ValueError('未进入仿真底盘驾驶')
                if p.get('session')!=self.owner:raise ValueError('控制会话不匹配')
                seq=p.get('seq')
                if type(seq) is not int or seq<=self.drive_seq:raise ValueError('底盘输入序号过期')
                for k in ('forward','turn'):
                    v=p.get(k)
                    if type(v) not in (int,float) or not np.isfinite(v) or abs(v)>1:raise ValueError('底盘轴必须在[-1,1]内')
                self.drive_seq=seq;self.drive_input={**p,'stamp':time.monotonic()}
                return {'success':True}
            if name in ('sim_drive_begin','sim_restart'):
                if not self.sim:raise ValueError('仅支持本地MuJoCo')
                if self.state['busy']:raise ValueError('任务执行中，请先停止')
                if p.get('confirmed') is not True:raise ValueError('请确认操作')
                owner=p.get('session')
                if not isinstance(owner,str) or not 8<=len(owner)<=100:raise ValueError('缺少控制会话')
                self.cancel.clear();self.scan=False;self.owner=owner;self.heartbeat=time.monotonic()
                self.target=None;self.stability.reset();self.drive_input=None;self.drive_seq=-1
                self.job={'kind':'drive' if name=='sim_drive_begin' else 'scene_restart','previous_phase':self.state['phase'],'auto_stop':p.get('auto_stop') is True}
                self.state.update(busy=True)
                self.phase('drive_active' if name=='sim_drive_begin' else 'scene_restarting',
                    'W/S前进后退，A/D转向；松键停止' if name=='sim_drive_begin' else '正在重置机器人和箭矢')
                self._ensure_workers()
                return {'success':True,'accepted':True}
            if name=='throw_input':
                if not self.sim or not self.state['busy'] or not self.state['phase'].startswith('throw_'):raise ValueError('未进入投箭控制')
                if p.get('session')!=self.owner:raise ValueError('控制会话不匹配')
                seq=p.get('seq')
                if type(seq) is not int or seq<=self.throw_seq:raise ValueError('投箭输入序号过期')
                for k in ('x','y'):
                    v=p.get(k)
                    if type(v) not in (int,float) or not np.isfinite(v) or abs(v)>1:raise ValueError('投箭轴必须在[-1,1]内')
                for k in ('enabled','trigger','connected'):
                    if type(p.get(k)) is not bool:raise ValueError('投箭开关必须为布尔值')
                self.throw_seq=seq;self.throw_input={**p,'stamp':time.monotonic()}
                return {'success':True}
            if name=='throw_begin':
                if not self.sim:raise ValueError('取投联调仅开放本地MuJoCo；真机尚未验证')
                if self.state['busy'] or not self.state['holding'] or self.state['phase']!='success':raise ValueError('须先成功取箭并保持夹持')
                if p.get('confirmed') is not True:raise ValueError('请确认进入投箭控制')
                owner=p.get('session')
                if not isinstance(owner,str) or not 8<=len(owner)<=100:raise ValueError('缺少控制会话')
                self.cancel.clear();self.scan=False;self.owner=owner;self.heartbeat=time.monotonic()
                self.throw_input=None;self.throw_seq=-1;self.job={'kind':'throw','keyboard_teleop':p.get('keyboard_teleop') is True}
                self.state.update(busy=True,throw_state=None,planar_throw=None,planar_throw_result=None,manual_control=p.get('keyboard_teleop') is True)
                self.phase('throw_aiming','取箭控制已交接：上下左右微调，停稳后投掷')
                return {'success':True,'accepted':True}
            if name=='pick_start':
                if self.state['busy'] or self.state['holding']: raise ValueError('当前任务尚未结束或夹爪仍持箭')
                if not self.scan: raise ValueError('先开启识别')
                if p.get('confirmed') is not True: raise ValueError('需要确认机器人已停稳且运动区域已清空')
                errors=motion_errors(self.config)
                if errors: raise ValueError('；'.join(errors))
                t=self.target
                if not t or not t['ready'] or time.time()-t['stamp']>self.config['target_expiry_s']: raise ValueError('没有新鲜且稳定的箭身目标')
                owner=p.get('session')
                if not isinstance(owner,str) or not 8<=len(owner)<=100: raise ValueError('缺少控制会话')
                self.cancel.clear();self.owner=owner;self.heartbeat=time.monotonic()
                self.job=copy.deepcopy(t);self.state.update(busy=True,grip=None)
                self.phase('opening','单次取箭已确认，检查控制权并张开夹爪')
                return {'success':True,'accepted':True}
            if self.state['busy']: raise ValueError('任务执行中，请先停止')
            if name=='pick_sim_reset':
                if not self.sim or p.get('confirmed') is not True:raise ValueError('仅允许确认后重置本地物理仿真')
                if self.scan:raise ValueError('请先停止识别')
                self.sim.reset();self.state.update(holding=False,grip=None);self.target=None;self.stability.reset();self.phase('idle','物理场景已重置')
                return {'success':True}
            if name=='pick_sim_vision':
                if not self.sim or p.get('source') not in ('image','yolo','reference'):raise ValueError('仅支持仿真图像识别/YOLO/几何参考')
                self.sim_vision=p['source'];self.target=None;self.stability.reset();return {'success':True}
            if name=='pick_reset':
                errors=motion_errors(self.config)
                if errors:raise ValueError('；'.join(errors))
                if self.recognition_pose is None:raise ValueError('尚未记录识别位置，请先在识别位置开启识别')
                self._bounded_pose(self.recognition_pose)
                owner=p.get('session')
                if not isinstance(owner,str) or not 8<=len(owner)<=100:raise ValueError('缺少控制会话')
                self.cancel.clear();self.owner=owner;self.heartbeat=time.monotonic()
                self.target=None;self.stability.reset();self.scan=True
                self.job={'kind':'reset'};self.state.update(busy=True,checks={})
                self.phase('reset_opening','复位：张开右夹爪')
                self._ensure_workers()
                return {'success':True,'accepted':True}
            if name=='pick_mock_scenario':
                if self.mode!='mock':raise ValueError('场景注入仅允许Mock')
                if p.get('scenario') not in ('success','no_shaft','empty_grasp','camera_lost','slip'):raise ValueError('未知场景')
                self.scenario=p['scenario'];self.target=None;self.stability.reset();return {'success':True}
            if name=='pick_reload_config':
                if self.scan: raise ValueError('先停止识别再重载配置')
                c=json.loads(self.path.read_text());self._validate_options(c)
                if self.mode=='mujoco':raise ValueError('本地仿真参数从场景生成，修改后重启仿真服务')
                self.config=mock_config(c) if self.mode=='mock' else c
                self.target=None;self.stability.reset();self.update(config_errors=motion_errors(self.config))
                return {'success':True,'errors':self.state['config_errors']}
            if name=='pick_scan':
                if self.state['holding']: raise ValueError('请先复位：张开夹爪并退回识别位置')
                self._validate_options(self.config)
                self.cancel.clear();self.scan=True;self.phase('scanning','正在等待箭羽与连续箭身证据')
                self._ensure_workers()
                return {'success':True}
    def _ensure_workers(self):
        if not self.robot_thread or not self.robot_thread.is_alive():
            self.robot_thread=threading.Thread(target=self._robot_loop,daemon=True,name='touhu-sdk');self.robot_thread.start()
        if not self.vision_thread or not self.vision_thread.is_alive():
            self.vision_thread=threading.Thread(target=self._vision_loop,daemon=True,name='touhu-vision');self.vision_thread.start()
    @staticmethod
    def _validate_options(c):
        for key,lo,hi in [('grasp_offset_m',.04,.06),('max_frame_age_s',.05,2),('target_expiry_s',.1,2),('max_speed_m_s',.005,.5),('stable_frames',3,20),('confidence',.1,.95),('test_lift_m',.01,.02),('gripper_max_force_n',10,20)]:
            v=c.get(key)
            if not isinstance(v,(float,int)) or not np.isfinite(v) or not lo<=v<=hi:raise ValueError(f'{key} 超出范围 [{lo}, {hi}]')
        if c.get('robot_type')!='T1':raise ValueError('此Demo仅针对T1')
        if c['stable_frames']!=int(c['stable_frames']):raise ValueError('stable_frames 必须为整数')
        if c['motion_enabled'] and c['max_speed_m_s']>.05 and c['calibration_id']!='FUNCTIONAL-MOCK-ONLY':raise ValueError('真实SDK/物理仿真速度上限为0.05 m/s')
    def _vision_loop(self):
        camera=detector=None;image_detector=ImageArrowDetector()
        while not self.quit.is_set():
            if not self.scan:
                if self.sim:
                    try:
                        if camera is None:
                            from .simulation import SimCamera
                            camera=SimCamera(self.sim,self.config)
                        frame=camera.read()  # Driving can start before recognition.
                        _,buf=cv2.imencode('.jpg',frame.bgr)
                        with self.lock:self.preview=base64.b64encode(buf).decode()
                    except Exception as e:self.update(preview_error=str(e))
                self.quit.wait(.1);continue
            try:
                if self.mode=='mock':self._mock_frame()
                else:
                    if camera is None or camera.c is not self.config:
                        if camera is not None and hasattr(camera,'close'):camera.close()
                        if self.sim:
                            from .simulation import SimCamera
                            camera=SimCamera(self.sim,self.config)
                        else:camera=Camera(self.config)
                    source=self.sim_vision if self.sim else 'yolo'
                    frame=camera.read()
                    if frame.token==self.last_frame:self.quit.wait(.03);continue
                    self.last_frame=frame.token
                    if self.sim:
                        with self.lock:self.pose_history.append(camera.frame_observation)
                    if source=='reference':boxes,candidates=camera.reference_candidates()
                    elif source=='image':boxes,candidates=image_detector.infer(frame.bgr)
                    else:
                        if detector is None:detector=Detector(ROOT)
                        boxes,candidates=detector.infer(frame.bgr,self.config['confidence'])
                    with self.lock:
                        # A source change/stop invalidates in-flight results.
                        if self.scan and (not self.sim or source==self.sim_vision):
                            self._process(frame,boxes,candidates)
            except Exception as e:
                with self.lock:
                    self.target=None;self.stability.reset();self.state['checks']={'error':str(e)}
                    if not self.state['busy']:self.state['message']=str(e)
            self.quit.wait(.1)
        if camera is not None and hasattr(camera,'close'):camera.close()
    def _process(self,frame,boxes,candidates):
        c=self.config;image=frame.bgr.copy(); errors=calibration_errors(c); valid=[];roots=[]
        for b in boxes:
            x1,y1,x2,y2=map(int,b[:4]);cv2.rectangle(image,(x1,y1),(x2,y2),(90,220,240),2)
        for candidate in candidates:
            root=tuple(np.rint(candidate['root']).astype(int));mid=tuple(np.rint(candidate['mid']).astype(int))
            cv2.line(image,root,mid,(240,170,70),2);cv2.circle(image,root,4,(240,170,70),-1)
        if not boxes:
            errors.append('YOLO 未检出箭羽；仿真请使用红羽＋箭身图像识别' if self.sim and self.sim_vision=='yolo' else '画面未检出箭羽，请让红色箭羽与下方箭杆进入腕部视野')
        elif not candidates:
            errors.append('已找到箭羽，但未找到相连的细箭杆；检查遮挡与画面边缘')
        with self.lock:
            obs=min(self.pose_history,key=lambda o:abs(o["stamp"]-frame.stamp)) if self.pose_history else None
        if not errors and obs is not None:
            if time.time()-frame.stamp>c['max_frame_age_s']: errors.append('推理完成时图像已过期')
            elif abs(obs['stamp']-frame.stamp)>.15: errors.append('相机与右臂位姿时间不同步')
            else:
                for candidate in candidates:
                    try:
                        T=pose_matrix(obs['right_pose'])@np.asarray(c['T_ee_camera'],float)
                        root_uv=np.array(candidate['root'])
                        root_point=deproject(root_uv,shaft_depth(frame,root_uv,c),c)
                        roots.append((T@np.r_[root_point,1])[:3])
                        point,uv,evidence=confirm_shaft(frame,np.array(candidate['root']),np.array(candidate['mid']),c)
                        xyz=(T@np.r_[point,1])[:3]
                        valid.append((xyz,uv,evidence,candidate))
                    except ValueError as e: errors.append(str(e))
        elif obs is None:errors.append('等待机器人右臂位姿')
        # Lock nearest 3D target, never silently jump to a neighbouring arrow.
        if self.target and valid:
            valid.sort(key=lambda v:np.linalg.norm(v[0]-self.target['xyz']))
            if np.linalg.norm(valid[0][0]-self.target['xyz'])>.035:valid=[];errors.append('目标已移动或丢失，需重新稳定')
        else:valid.sort(key=lambda v:-v[3]['confidence'])
        with self.lock:
            # After closure the pads hide the grasp point. Track the still-visible
            # feather root from RGB-D independently; never promote it to a grasp target.
            if len(roots)==1:
                stable=self.root_stability.push(roots[0],frame.token,3,.006)
                self.payload_root={'xyz':roots[0].tolist(),'stamp':frame.stamp,'ready':stable}
            else:self.payload_root=None;self.root_stability.reset()
            if valid:
                xyz,uv,evidence,cand=valid[0]
                ambiguous=bool(len(valid)>1 and np.linalg.norm(valid[1][0]-xyz)<.025)
                ready=not ambiguous and self.stability.push(xyz,frame.token,int(c['stable_frames']),c['max_target_jump_m'])
                self.target={'xyz':xyz.tolist(),'stamp':frame.stamp,'ready':ready,'confidence':cand['confidence'],'evidence':evidence}
                cv2.circle(image,tuple(np.rint(uv).astype(int)),8,(60,210,90),2)
                self.state['checks']={'feather':True,'shaft':True,'depth':True,'stable':ready,'ambiguous':ambiguous}
            else:
                self.target=None;self.stability.reset()
                self.state['checks']={'feather':bool(boxes),'shaft':False,'stable':False,'error':'; '.join(errors) or '尚未找到可信箭身'}
            if not self.state['busy'] and not self.state['holding']:
                self.state.update(phase='ready' if self.target and self.target['ready'] else 'scanning',
                                  message='箭身定位稳定，可以确认取箭' if self.target and self.target['ready'] else self.state['checks'].get('error','等待多帧稳定'))
            ok,buf=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,85])
            if ok:self.preview=base64.b64encode(buf).decode()
    def _mock_frame(self):
        if self.scenario=='camera_lost':raise ValueError('Mock：相机断流，拒绝继续')
        im=np.full((480,640,3),225,np.uint8)
        cv2.line(im,(320,180),(320,425),(35,40,45),6)
        cv2.ellipse(im,(320,150),(24,55),0,0,360,(50,65,210),-1)
        point=[.5,-.25,.6]
        with self.lock:
            if not self.scan:return
            if self.state['phase'] in ('test_lift','lift_check','extracting','preparing','success') and self.observation:
                point[2]=max(.6,self.observation['right_pose'][2])
            exists=self.scenario!='no_shaft'
            if not exists:cv2.rectangle(im,(285,207),(355,450),(225,225,225),-1)
            ready=exists and self.stability.push(point,time.time(),int(self.config['stable_frames']),.015)
            self.target={'xyz':point,'stamp':time.time(),'ready':ready,'confidence':.94,'evidence':{'offset_mm':self.config['grasp_offset_m']*1000,'shaft_rows':13,'depth_m':.5}} if exists else None
            self.state['checks']={'feather':True,'shaft':exists,'depth':exists,'stable':ready}
            if not self.state['busy'] and not self.state['holding']:
                self.state.update(phase='ready' if ready else 'scanning',message='Mock：箭身定位稳定' if ready else 'Mock：等待连续箭身证据')
            cv2.putText(im,'MOCK - NOT PHYSICS',(20,35),cv2.FONT_HERSHEY_SIMPLEX,.7,(45,45,45),2)
            cv2.circle(im,(320,270),10,(70,180,70),2)
            _,buf=cv2.imencode('.jpg',im);self.preview=base64.b64encode(buf).decode()
    def _robot_loop(self):
        robot=None
        try:
            if self.sim:
                from .simulation import SimRobot
                robot=SimRobot(self.sim,self.config)
            else:robot=MockRobot(self.config) if self.mode=='mock' else Robot(self.config,simulation=self.mode=='sdk_simulation')
            while not self.quit.is_set():
                obs=robot.observe()
                with self.lock:
                    self.observation=obs;self.pose_history.append(obs);job=self.job;self.job=None
                    eligible=(not self.state['busy'] and not self.throw_locked and self.state['holding'] and self.teleop_origin is not None and self.state['phase'] in ('ready45','success'))
                    self.throw_gate.observe(obs,time.monotonic(),eligible)
                    if self.recognition_pose is None and not self.state['busy'] and not self.state['holding']:
                        self.recognition_pose=list(obs['right_pose'])
                if job:
                    completed_reset=False
                    try:
                        if job.get('kind')=='sdk_check':
                            if robot.identity:
                                from .sdk_identity import compare_joint_feedback, fresh_driver_joints
                                compare_joint_feedback(obs['right_joints'], fresh_driver_joints())
                            self.update(sdk_connection={'readable':True,'motion_verified':False,'backend':'official_sdk_wbc'})
                            self.phase('sdk_ready','官方SDK状态读取成功；运动仍需标定检查')
                        elif job.get('kind')=='sdk_round':self._official_round(robot,job)
                        elif job.get('kind') in ('sdk_pick','sdk_pick_ready','sdk_pick_reset'):self._official_pick(robot,job)
                        elif job.get('kind')=='sdk_teleop':
                            from .official_teleop import run
                            run(self,robot)
                        elif job.get('kind')=='sdk_throw_trial':
                            from .official_fast_throw import run
                            run(self,robot)
                        elif job.get('kind')=='scene_restart':self._restart_scene(robot);completed_reset=True
                        elif job.get('kind')=='drive':self._drive_robot(robot,job)
                        elif job.get('kind')=='reset':self._reset_robot(robot);completed_reset=True
                        elif job.get('kind')=='throw':self._throw(robot,job.get('keyboard_teleop',False))
                        else:self._pick(robot,job)
                    except Exception as e:
                        try:robot.halt()
                        except Exception as halt:self.update(stop_error=str(halt))
                        self.phase('stopped' if self.cancel.is_set() else 'failed',str(e))
                    finally:
                        try:robot.release()
                        except Exception as e:self.update(release_error=str(e))
                        with self.lock:
                            self.state['busy']=False
                            if completed_reset and not self.cancel.is_set():self.scan=True
                            else:self.cancel.set();self.scan=False
                # Keep the adapter on its owning thread across stop/reset/scan.
                if not self.state['busy'] and self.state['holding'] and hasattr(robot,'payload_drift'):
                    stable=self._contact(robot)  # Maintain grip even after stopping the arm.
                    if self.state['phase']=='success' and not stable:
                        robot.halt();self.phase('failed','准备位持箭出现滑动或接触丢失，已停止，夹爪保持闭合')
                self.quit.wait(.02)
        except Exception as e:
            self.phase('failed',str(e));self.update(busy=False);self.scan=False;self.job=None;self.cancel.set()
        finally:
            if robot:
                try:robot.close()
                except Exception as e:self.update(release_error=str(e))
            self.observation=None
    def _official_pick_errors(self):
        errors=[];p=self.fixture_profile or {}
        if self.mode!='sdk_simulation':errors.append('独立取箭仅开放官方仿真，真机标定锁保留')
        if p.get('pick_validated') is not True:errors.append('官方YOLO独立取箭尚未验证')
        if p.get('hardware_calibrated') is not False:errors.append('仿真配置不能作为真机标定')
        if p.get('localization')!='official_yolo_rgbd' or not self.official_vision:errors.append('缺少官方右腕YOLO定位')
        if not self.official_scene:errors.append('官方场景反馈未启动')
        scene=ROOT/'sim/official/scene_kinematic.xml'
        if not scene.is_file() or hashlib.sha256(scene.read_bytes()).hexdigest()!=p.get('scene_sha256'):errors.append('场景与取箭验证记录不一致')
        return errors

    def _official_pick(self,robot,job):
        from .official_sequence import Sequence
        def guard():
            if self.quit.is_set() or self.cancel.is_set():raise RuntimeError('停止请求已生效')
            if time.monotonic()-self.heartbeat>3:raise RuntimeError('控制页面心跳丢失，停止动作')
        def emit(stage,message):
            if stage=='closing':self.update(holding=True)
            if stage=='reset_opened':self.update(holding=False)
            self.phase(stage,message)
        flow=Sequence(robot,self.official_scene,lambda:self.official_vision.snapshot()[0],self.cancel,emit,guard,
                      invalidate_vision=getattr(self.official_vision,'invalidate',lambda:None))
        self.update(official_pick_result=None)
        try:
            base=np.asarray(robot.observe()['base'])
            if job['kind']!='sdk_pick_reset' and not (-.18<=base[0]<=-.14 and abs(base[1])<.005 and abs(base[2])<.001):raise RuntimeError('请点击“重置仿真取箭”，自动恢复底盘与取箭场景')
            if job['kind']=='sdk_pick_reset':
                self.teleop_origin=None;self.teleop_offset=0.;self.teleop_vertical=0.;self.teleop_payload=None
                self.update(official_teleop={})
                flow.reset();self.update(holding=False);self.phase('sdk_ready','仿真取箭场景已重置，等待YOLO抓点稳定')
            else:
                flow.pick();self.update(holding=True)
                if job['kind']=='sdk_pick_ready':
                    flow.raise_ready();self.teleop_origin=list(robot.observe()['right_pose']);self.teleop_offset=0.;self.teleop_vertical=0.;self.teleop_payload=None
                    self.phase('ready45','官方WBC起投准备完成：大臂水平、大小臂约45度，保持夹持')
                else:self.phase('success','官方YOLO取箭成功：已验证试提并抽出箭筒，当前保持夹持')
            robot.halt()
            if job['kind']=='sdk_pick_ready':
                self._settle_ready_for_throw(robot,guard)
            self.update(sdk_connection={'readable':True,'motion_verified':True,'backend':'official_sdk_wbc'})
        except Exception as exc:
            flow.report['error']=str(exc);raise
        finally:
            if flow.report.get('possibly_holding'):self.update(holding=True)
            self.update(official_pick_result={k:v for k,v in flow.report.items() if k not in ('stages','motion_samples','yolo_target','ready_path_fk')})
            flow.save()

    def _settle_ready_for_throw(self,robot,guard):
        """Complete pick-ready handoff without requiring a keyboard session."""
        self.phase('settling_ready45','准备位已到达，自动等待停稳后即可直接投出')
        self.throw_gate.invalidate()
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            guard();obs=robot.observe()
            with self.lock:
                self.observation=obs
                self.throw_gate.observe(obs,time.monotonic(),bool(self.state['holding'] and self.teleop_origin is not None))
                ready=self.throw_gate.status(time.monotonic())['ready']
            if ready:
                self.phase('ready45','已持箭并停稳，可直接点击“投出”，无需键盘操作')
                return
            self.cancel.wait(.02)
        self.phase('ready45','准备位已到达，等待实际反馈停稳后自动允许投出')

    def _official_errors(self):
        if self.fixture_profile:
            from .official_fixture import errors
            result=errors(self.fixture_profile)
            if not self.official_scene:result.append('官方场景观测未启动')
            elif self.official_scene.error:result.append(self.official_scene.error)
            return result
        from .official_throw import configuration_errors
        return motion_errors(self.config)+configuration_errors(self.official_profile,self.mode)

    def _official_round(self,robot,job):
        if self.fixture_profile:
            from .official_fixture import run
            return run(self,robot,self.fixture_profile)
        # Same resident SDK object from camera-aligned pick through release.
        # Never resets/teleports a scene, never instantiates local IK.
        self.target=None;self.stability.reset();self.scan=True
        if job.get('return_to_recognition'):self._reset_robot(robot)
        base=robot.observe();self.phase('sdk_scanning','官方相机识别箭身，等待稳定目标')
        deadline=time.monotonic()+12;target=None
        while time.monotonic()<deadline:
            self._guard(robot,base,vision=False)
            with self.lock:target=copy.deepcopy(self.target)
            if target and target['ready'] and time.time()-target['stamp']<self.config['target_expiry_s']:break
            self.cancel.wait(.05)
        else:raise RuntimeError('官方相机未提供稳定目标：'+str(self.state.get('checks',{}).get('error','识别超时')))
        self._pick(robot,target)
        if not self.state['holding'] or not self._contact(robot):raise RuntimeError('未夹稳箭矢，禁止投掷')
        self.scan=False
        from .official_throw import run
        run(self,robot,self.official_profile)

    def _restart_scene(self,robot):
        # Reset on the existing worker so grip/hold bookkeeping resets with physics.
        if not self.sim:raise RuntimeError('仅支持本地MuJoCo')
        robot.grip(self.config['gripper_open_q']);self.sim.reset()
        with self.lock:
            self.cancel.clear();self.throw_input=None;self.throw_seq=-1
            self.target=None;self.stability.reset();self.root_stability.reset();self.payload_root=None
            self.pose_history.clear();self.observation=None;self.last_frame=None
            self.recognition_pose=list(self.sim.initial_pose)
            self.state.update(holding=False,grip=None,checks={},throw_state=None,handoff=None,throw_timing=None,planar_throw=None,planar_throw_result=None)
            self.phase('scanning','新一轮已就绪：机器人和箭矢已回到初始位置，正在重新识别')
    def _drive_robot(self,robot,job):
        if not self.sim:raise RuntimeError('仅支持本地MuJoCo')
        entered=time.monotonic();consumed=-1;neutral_since=None
        try:
            while not self.quit.is_set() and not self.cancel.is_set():
                with self.lock:packet=dict(self.drive_input) if self.drive_input else None
                now=time.monotonic()
                if now-(packet['stamp'] if packet else entered)>.35:break
                if packet and packet['forward']==0 and packet['turn']==0:
                    neutral_since=neutral_since or now
                    if job.get('auto_stop') and now-neutral_since>.12:break
                else:neutral_since=None
                if packet and packet['seq']>consumed:
                    self.sim.drive_command(packet['forward'],packet['turn']);consumed=packet['seq']
                if self.state['holding'] and not self._contact(robot):
                    self.update(holding=False)
                    raise RuntimeError('底盘移动时持箭接触丢失，已停车')
                self.cancel.wait(.01)
        finally:self.sim.drive_stop()
        self.phase('success' if self.state['holding'] and job['previous_phase']=='success' else 'idle','底盘已停止；可重新识别或进入投掷模式')
    def _throw(self,robot,keyboard_teleop=False):
        from .throw_bridge import run_throw
        run_throw(self,robot,keyboard_teleop=keyboard_teleop)
    def _guard(self,robot,base,contact=False,vision=True,allow_base=False):
        if self.quit.is_set() or self.cancel.is_set():raise RuntimeError('停止请求已生效')
        if time.monotonic()-self.heartbeat>3:raise RuntimeError('控制页面心跳丢失，停止动作')
        obs=robot.observe()
        with self.lock:self.observation=obs;self.pose_history.append(obs)
        if allow_base and not self.sim:raise RuntimeError('底盘与末端混合控制仅限本地仿真')
        # Scene-TF localization does not depend on the head camera/frame.
        # Preserve the strict head check for RGB-D and all hardware paths.
        head_locked=not (self.mode=='sdk_simulation' and self.fixture_profile is not None)
        if (not allow_base and np.linalg.norm(np.asarray(obs['base'])-base['base'])>.005) or (head_locked and np.linalg.norm(np.asarray(obs['head'])-base['head'])>.02):
            raise RuntimeError('取箭期间底盘或头部发生移动：base='+str(obs['base'])+'，head='+str(obs['head'])+'，参考base='+str(base['base'])+'，参考head='+str(base['head']))
        if not allow_base and np.linalg.norm(obs['base_velocity'])>.01:raise RuntimeError('底盘尚未停稳：'+str(obs['base_velocity']))
        if vision and self.state['phase'] in ('approaching','rechecking'):
            with self.lock: t=copy.deepcopy(self.target)
            if not t or time.time()-t['stamp']>self.config['target_expiry_s']:
                # Hold position while reacquiring, never advance on stale evidence.
                robot.halt();paused=time.monotonic()
                while time.monotonic()-paused<.8:
                    obs=self._guard(robot,base,contact,vision=False)
                    with self.lock:t=copy.deepcopy(self.target)
                    if t and t['ready'] and time.time()-t['stamp']<self.config['target_expiry_s']:
                        obs['vision_pause_s']=time.monotonic()-paused
                        break
                    self.cancel.wait(.04)
                else:
                    reason=self.state.get('checks',{}).get('error','相机数据过期')
                    raise RuntimeError('已暂停接近但未恢复箭身观测：'+str(reason))
        if contact and not self._contact(robot):raise RuntimeError('夹持不稳定：接触丢失或箭相对夹爪滑动，停止举臂')
        return obs
    def _contact(self,robot):
        q,t=robot.feedback();c=self.config
        ok=c['gripper_contact_q_min']<=q<=c['gripper_contact_q_max'] and abs(t)>=c['gripper_min_abs_torque']
        if hasattr(robot,'contact_evidence'):ok=bool(ok and robot.contact_evidence())
        drift=robot.payload_drift() if hasattr(robot,'payload_drift') else None
        if drift is not None:ok=bool(ok and drift['stable'])
        self.update(grip={'position':q,'abs_torque':abs(t),'contact':ok,'slip':drift})
        return ok
    def _bounded_pose(self,pose):
        p=vector(pose,7,'目标位姿');c=self.config
        if np.any(p[:3]<c['workspace_min_m']) or np.any(p[:3]>c['workspace_max_m']):raise ValueError('目标超出配置工作空间')
        return p
    def _move(self,robot,target,base,contact=False,tolerance=None,precision=False,carrying=False):
        c=self.config;dst=self._bounded_pose(target);start=np.asarray(robot.observe()['right_pose'],float)
        distance=np.linalg.norm(dst[:3]-start[:3])
        if distance>c['max_segment_m']:raise ValueError('单段运动过长，请先调整机器人位置')
        if np.dot(start[3:],dst[3:])<0:dst[3:]*=-1
        speed=c['max_speed_m_s'];angular_speed=c.get('max_angular_speed_rad_s',.25) if self.sim else .25
        if carrying and self.sim:
            speed=c.get('carry_speed_m_s',speed);angular_speed=c.get('carry_angular_speed_rad_s',angular_speed)
        if precision:speed=min(speed,c.get('precision_speed_m_s',speed));angular_speed=min(angular_speed,.25)
        duration=max(.5,distance/speed,np.arccos(np.clip(abs(np.dot(start[3:],dst[3:])),0,1))*2/angular_speed)
        begin=time.monotonic();deadline=begin+duration+3
        while True:
            obs=self._guard(robot,base,contact)
            paused=obs.get('vision_pause_s',0.);begin+=paused;deadline+=paused
            alpha=min(1.,(time.monotonic()-begin)/duration)
            pose=start+(dst-start)*alpha;pose[3:]/=np.linalg.norm(pose[3:])
            robot.move(pose.tolist(),base['poses'])
            error=np.linalg.norm(np.asarray(obs['right_pose'][:3])-dst[:3])
            angle=2*np.arccos(np.clip(abs(np.dot(obs['right_pose'][3:],dst[3:])),0,1))
            if alpha>=1 and error<(c['position_tolerance_m'] if tolerance is None else tolerance) and angle<.08:return
            if time.monotonic()>deadline:raise RuntimeError(('本地 IK' if self.sim else 'WBC')+' 未在期限内到达目标')
            self.cancel.wait(.02)
    def _grip(self,robot,target,base,opening=False):
        c=self.config;q0,_=robot.feedback();begin=time.monotonic()
        while time.monotonic()-begin<1.2:
            self._guard(robot,base);a=min(1.,(time.monotonic()-begin)/.8)
            robot.grip(q0+(target-q0)*a);self.cancel.wait(.02)
        q,_=robot.feedback()
        if opening and abs(q-target)>.05*abs(c['gripper_open_q']-c['gripper_closed_q']):raise RuntimeError('夹爪未充分打开')
    def _wait_target(self,expected,after,robot,base,seconds=3):
        deadline=time.monotonic()+seconds
        while time.monotonic()<deadline:
            self._guard(robot,base)
            with self.lock:t=copy.deepcopy(self.target)
            if t and t['ready'] and t['stamp']>after and time.time()-t['stamp']<self.config['target_expiry_s']:
                if np.linalg.norm(np.asarray(t['xyz'])-expected)>.012:raise RuntimeError('新观测箭身不在预期位置，拒绝继续')
                return t
            self.cancel.wait(.05)
        raise RuntimeError('未获得新的箭身确认；可能遮挡、无深度或目标丢失')
    def _pick(self,robot,target):
        c=self.config
        if motion_errors(c):raise ValueError('运动配置不完整')
        if self.mode=='mock':robot.empty=self.scenario=='empty_grasp'
        base=self._guard(robot,robot.observe())
        if np.linalg.norm(base['base_velocity'])>.01:raise RuntimeError('底盘未停稳')
        robot.acquire();self._guard(robot,base)
        xyz=np.asarray(target['xyz']);q=c['grasp_quaternion_xyzw']
        R=pose_matrix([0,0,0,*q])[:3,:3]
        grasp=np.r_[xyz-R@np.asarray(c['ee_to_grasp_point_m']),q]
        approach=grasp.copy();approach[:3]+=c['approach_offset_m']
        prep=self._bounded_pose(c['prepare_pose']);self._bounded_pose(approach);self._bounded_pose(grasp)
        self._grip(robot,c['gripper_open_q'],base,opening=True)
        self.phase('approaching','本地 IK 接近箭身，MuJoCo 执行器跟踪' if self.sim else 'WBC 接近箭身，保持左臂和腰部目标')
        self._move(robot,approach,base)
        self.phase('rechecking','接近后重新检查同一支箭的箭身')
        self._wait_target(xyz,time.time(),robot,base)
        self._move(robot,grasp,base,precision=True)
        # Last visible evidence must be recent before closing. No stale detections.
        self._wait_target(xyz,time.time(),robot,base)
        self.update(holding=True)  # possible payload: never auto-open after an unverified closure
        self.phase('closing','闭合右夹爪')
        self._grip(robot,c['gripper_closed_q'],base)
        self.phase('verifying','联合检查夹爪位置与力矩，排除空夹')
        for _ in range(12):
            self._guard(robot,base)
            if not self._contact(robot):raise RuntimeError('未确认夹住箭身：空夹或夹持反馈不足；不举臂')
            self.cancel.wait(.05)
        self.update(holding=True)
        if hasattr(robot,'begin_hold_check'):robot.begin_hold_check()
        root_before=self._wait_payload_root(time.time(),robot,base) if self.sim else None
        self.phase('test_lift','夹持反馈通过，低速试提15毫米')
        lift=grasp.copy();lift[2]+=c['test_lift_m'];self._move(robot,lift,base,contact=True,tolerance=.0015,precision=True)
        self.phase('lift_check','检查箭身是否随夹爪上移')
        if self.mode=='mock' and self.scenario=='slip':raise RuntimeError('Mock：试提后滑落，停止举臂')
        if self.sim:
            root_after=self._wait_payload_root(time.time(),robot,base)
            delta=np.asarray(root_after)-root_before
            self.update(lift_evidence={'root_before':root_before.tolist(),'root_after':root_after.tolist(),'delta_m':delta.tolist(),'expected_lift_m':c['test_lift_m']})
            if abs(delta[2]-c['test_lift_m'])>.006 or np.linalg.norm(delta[:2])>.008:
                raise RuntimeError('箭羽根部未随夹爪试提，可能滑动或空夹；停止举臂')
        else:self._wait_target(xyz+[0,0,c['test_lift_m']],time.time(),robot,base)
        self._guard(robot,base,contact=True)
        if c.get('extraction_lift_m',0)>c['test_lift_m']:
            self.phase('extracting','保持箭身竖直，向上拔出箭筒后再调整姿态')
            extracted=grasp.copy();extracted[2]+=c['extraction_lift_m']
            self._move(robot,extracted,base,contact=True,carrying=True)
        self.phase('preparing','夹持与随动检查通过，移动到已配置的准备位')
        self._move(robot,prep,base,contact=True,carrying=True)
        if self.sim:
            self.phase('hold_check','已到准备位，检查持箭稳定性')
            until=time.monotonic()+2
            while time.monotonic()<until:
                self._guard(robot,base,contact=True);self.cancel.wait(.04)
        self.phase('success','取箭完成，右臂已到准备位；夹爪保持闭合')
    def _wait_payload_root(self,after,robot,base):
        deadline=time.monotonic()+3
        while time.monotonic()<deadline:
            self._guard(robot,base,contact=True)
            with self.lock:r=copy.deepcopy(self.payload_root)
            if r and r['ready'] and r['stamp']>after and time.time()-r['stamp']<self.config['target_expiry_s']:
                return np.asarray(r['xyz'])
            self.cancel.wait(.05)
        raise RuntimeError('夹爪遮挡抓点后，未获得可见箭羽根部的稳定RGB-D随动证据')
    def _reset_robot(self,robot):
        base=robot.observe();self._guard(robot,base);robot.acquire()
        self._grip(robot,self.config['gripper_open_q'],base,opening=True)
        q,t=robot.feedback()
        self.update(holding=False,grip={'position':q,'abs_torque':abs(t),'contact':False})
        self.phase('reset_retreating','复位：夹爪已张开，右臂后退')
        start=np.asarray(robot.observe()['right_pose'],float)
        destination=np.asarray(self.recognition_pose,float)
        # Withdraw from the shaft first, retaining height and orientation.
        retreat=start.copy();retreat[0]=min(start[0],destination[0])
        self._move(robot,retreat,base)
        self.phase('reset_returning','复位：返回识别位置')
        self._move(robot,destination,base)
        with self.lock:
            self.target=None;self.stability.reset();self.state['checks']={}
            self.phase('scanning','复位完成，已张开夹爪并返回识别位置，重新识别箭身')
    def shutdown(self):
        self.cancel.set();self.scan=False;self.quit.set()
        for t in [self.robot_thread,self.vision_thread]:
            if t and t.is_alive():t.join(timeout=2)
        if self.sim:self.sim.close()
        if self.official_vision:self.official_vision.close()
        if self.official_scene:self.official_scene.close()
