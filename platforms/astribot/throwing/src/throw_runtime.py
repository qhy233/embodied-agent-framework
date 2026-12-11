"""Bounded, single-owner input mailbox and SDK-owning control worker."""
from __future__ import annotations
import json
import secrets
import threading
import time
from dataclasses import asdict
from pathlib import Path
from src.throw_core import ThrowProfile,ThrowController,ACTIVE,finite
from src.embedded_throw import EmbeddedThrowSession
from src.capabilities import MockRobot,RealRobot,SimulationRobot
from src.simulation import SimulationGuard,readable_error


def boolean(payload,key):
    if type(payload.get(key)) is not bool:
        raise ValueError(f'{key} must be boolean')
    return payload[key]


class ThrowRuntime:
    def __init__(self,mode,config_path=None,robot_factory=None):
        if mode not in {'real','mock','simulation'}:
            raise ValueError('mode must be real, mock or simulation')
        self.mode=mode
        self.config_path=Path(config_path or Path(__file__).resolve().parents[1]/'config'/('simulation.json' if mode=='simulation' else 'throw.json'))
        self.factory=robot_factory
        self.lock=threading.RLock()
        self.worker=None
        self.stop_event=threading.Event()
        self.session=''
        self.finished_session=''
        self.packet=None
        self.seq=-1
        self.arrow_update=None
        self.closed=False
        self.state=dict(status='idle',busy=False,reason='',joints=[],shoulder_offset=[0,0],
                        arrow_present=False,arrow_source='none',release_command_issued=False,
                        release_command_elapsed_s=None,release_dispatch_elapsed_s=None,
                        controller_connected=False,input_age_s=None,profile={},
                        hardware_calibrated=False,error='',stop_hold_error='',cleanup_error='',
                        simulation_check='unchecked',simulation_evidence={},measured_joints=[],measured_gripper=None,
                        aim_origin_pose=[],aim_target_pose=[],aim_measured_pose=[],aim_offset_m=[0,0,0],
                        aim_distance_m=0.,aim_measured_distance_m=0.,aim_radius_m=.15,aim_ready=False,aim_at_limit=False,aim_message='')
        self.refresh_config()

    def refresh_config(self):
        self.config=json.loads(self.config_path.read_text())
        self.profile=ThrowProfile(**self.config['profile'])
        self.state.update(profile=asdict(self.profile),hardware_calibrated=self.config.get('hardware_calibrated') is True)

    def snapshot(self):
        with self.lock:
            s=dict(self.state)
            s['input_age_s']=None if self.packet is None else round(time.monotonic()-self.packet['at'],3)
            return s

    def start(self,payload):
        if not boolean(payload,'arrow_present'):
            raise ValueError('没有夹住箭，不能进入投掷模式')
        if not boolean(payload,'confirmed'):
            raise ValueError('请确认已经持箭、底盘停止且进入投掷模式')
        source=payload.get('arrow_source','operator')
        if source not in {'operator','pick_module'}:
            raise ValueError('arrow_source must be operator or pick_module')
        with self.lock:
            if self.closed or (self.worker and self.worker.is_alive()):
                raise ValueError('投掷控制器仍在运行或关闭中')
            self.refresh_config()
            if self.mode in {'real','simulation'}:
                if self.mode=='real' and self.config.get('hardware_calibrated') is not True:
                    raise ValueError('T1投掷参数尚未标定；请完成config/throw.json标定，当前仅允许Mock')
                envelope=self.config.get('start_envelope_rad')
                if not isinstance(envelope,list) or len(envelope)!=7:
                    raise ValueError('真实模式需要标定7个关节的起投姿态范围 start_envelope_rad')
                for pair in envelope:
                    if not isinstance(pair,list) or len(pair)!=2 or finite(pair[0],'lower')>=finite(pair[1],'upper'):
                        raise ValueError('invalid calibrated start envelope')
            self.stop_event=threading.Event()
            self.session=secrets.token_urlsafe(24)
            self.finished_session=''
            self.seq=-1;self.packet=None;self.arrow_update=None
            self.state.update(status='connecting',busy=True,reason='',error='',stop_hold_error='',cleanup_error='',
                              joints=[],shoulder_offset=[0,0],arrow_present=True,arrow_source=source,
                              release_command_issued=False,release_command_elapsed_s=None,
                              release_dispatch_elapsed_s=None,controller_connected=False,
                              aim_origin_pose=[],aim_target_pose=[],aim_measured_pose=[],aim_offset_m=[0,0,0],
                              aim_distance_m=0.,aim_measured_distance_m=0.,aim_ready=False,aim_at_limit=False,aim_message='')
            self.worker=threading.Thread(target=self._run,name='touhu-throw-control',daemon=True)
            self.worker.start()
            return {'success':True,'session':self.session,'mode':self.mode}

    def simulation_action(self,payload,prepare=False):
        if self.mode!='simulation':
            raise ValueError('仅仿真模式提供此操作')
        if prepare and not boolean(payload,'confirmed'):
            raise ValueError('请确认让模拟右臂缓慢移动到起投姿态')
        with self.lock:
            if self.closed or (self.worker and self.worker.is_alive()):
                raise ValueError('请先停止当前动作并等待清理完成')
            self.refresh_config()
            self.stop_event=threading.Event()
            self.session='';self.finished_session=''
            self.state.update(status='preparing' if prepare else 'checking',busy=True,error='',reason='',
                              simulation_check='checking',simulation_evidence={},
                              release_command_issued=False,release_command_elapsed_s=None,
                              release_dispatch_elapsed_s=None,stop_hold_error='',cleanup_error='')
            self.worker=threading.Thread(target=self._simulation_worker,args=(prepare,),daemon=True,
                                         name='touhu-simulation')
            self.worker.start()
        return {'success':True,'started':True}

    def _simulation_worker(self,prepare):
        robot=None
        try:
            if not prepare:
                evidence=SimulationGuard().verify(read_state=True)
                with self.lock:self.state.update(simulation_check='passed',simulation_evidence=evidence,
                    measured_joints=evidence['measured_joints'][0],measured_gripper=evidence['measured_joints'][1][0],status='idle')
                return
            robot=SimulationRobot(self.config,preparing=True)
            q,g,lo,hi,vel=robot.connect(self.profile)
            target=[finite(v,'ready joint') for v in self.config['ready_joints_rad']]
            grip=finite(self.config['ready_gripper'],'ready gripper')
            duration=finite(self.config['prepare_s'],'prepare duration')
            if duration<2 or duration>10 or len(target)!=7:
                raise ValueError('仿真准备姿态或时长不合法')
            verifier=ThrowController(self.profile,q,g,lo,hi,vel,time.monotonic())
            verifier._check_segment(q,target,duration)
            if not 0<=grip<=100:
                raise ValueError('仿真夹爪准备位置必须在[0,100]内')
            with self.lock:self.state.update(simulation_check='passed',simulation_evidence=robot.evidence)
            begin=time.monotonic();last=begin;deadline=begin
            while not self.stop_event.is_set():
                now=time.monotonic()
                if now-last>self.profile.max_tick_gap_s:
                    raise RuntimeError('准备动作控制周期超时，已中断')
                last=now
                t=min(1,(now-begin)/duration);u=t*t*(3-2*t)
                command=[a+(b-a)*u for a,b in zip(q,target)]
                robot.write(command,g+(grip-g)*u,1/self.profile.rate_hz)
                with self.lock:self.state['joints']=command
                if now-begin>=duration+0.5:break
                deadline+=1/self.profile.rate_hz
                self.stop_event.wait(max(0,deadline-time.monotonic()))
            measured=robot.feedback()
            with self.lock:
                self.state.update(measured_joints=measured[0],measured_gripper=measured[1][0])
                if self.stop_event.is_set():self.state.update(status='aborted',reason='operator_stop')
                elif any(not a<=v<=b for v,(a,b) in zip(measured[0],self.config['start_envelope_rad'])):
                    raise ValueError('模拟右臂未到达起投范围，请检查仿真反馈')
                else:self.state.update(status='prepared',arrow_present=False)
        except (Exception,SystemExit) as error:
            with self.lock:self.state.update(status='error',simulation_check='failed',error=readable_error(error))
        finally:
            if robot:
                try:robot.hold()
                except Exception as e:
                    with self.lock:self.state['stop_hold_error']=str(e)
                try:robot.close()
                except Exception as e:
                    with self.lock:self.state['cleanup_error']=str(e)
            with self.lock:self.state['busy']=False

    def _authorize(self,payload):
        if not self.state['busy'] or payload.get('session')!=self.session or not self.session:
            raise ValueError('投掷会话无效或已结束；请重新进入投掷模式')

    def input(self,payload):
        source=payload.get('input_source','gamepad')
        if source not in {'keyboard','virtual','gamepad'} or (self.mode=='real' and source!='gamepad'):
            raise ValueError('真实模式只接受遥控器输入，键盘仅限仿真/Mock')
        x=finite(payload.get('x'),'x');y=finite(payload.get('y'),'y')
        if abs(x)>1 or abs(y)>1:
            raise ValueError('摇杆范围为[-1,1]')
        fields={k:boolean(payload,k) for k in ['enable','trigger','connected']}
        seq=payload.get('seq')
        if type(seq) is not int or seq<0:
            raise ValueError('seq must be a non-negative integer')
        with self.lock:
            if not self.state['busy'] and self.finished_session and payload.get('session')==self.finished_session:
                return {'success':True,'ended':True}
            self._authorize(payload)
            if seq<=self.seq:
                raise ValueError('过期或重复的遥控输入')
            self.seq=seq
            self.packet=dict(x=x,y=y,seq=seq,at=time.monotonic(),**fields)
            self.state['controller_connected']=fields['connected']
            # Do not wait for another ordinary packet after a disconnect.
            if not fields['connected']:
                self.state['reason']='controller_disconnected';self.stop_event.set()
        return {'success':True}

    def arrow_status(self,payload):
        present=boolean(payload,'present')
        with self.lock:
            self._authorize(payload)
            self.arrow_update=(present,time.monotonic())
            if not present and not self.state['release_command_issued']:
                self.state['reason']='no_arrow';self.stop_event.set()
        return {'success':True}

    def stop(self,payload=None):
        with self.lock:
            if self.state['busy']:
                self.state['reason']='operator_stop'
                self.stop_event.set()
        return {'success':True,'requested':True}

    def _run(self):
        robot=None;core=None;normal_done=False
        try:
            robot=self.factory() if self.factory else (MockRobot() if self.mode=='mock' else SimulationRobot(self.config) if self.mode=='simulation' else RealRobot(self.config))
            q,grip,lo,hi,vel=robot.connect(self.profile)
            if self.mode=='simulation':
                with self.lock:self.state.update(simulation_check='passed',simulation_evidence=robot.evidence,measured_joints=q,measured_gripper=grip)
            pose=None
            if self.profile.aim_mode=='cartesian':
                q,grip,pose=robot.aim_feedback()
            session=EmbeddedThrowSession(self.profile,q,grip,lo,hi,vel,time.monotonic(),
                pose=pose,evidence_timeout_s=None)
            core=session.core;aim=session.aim
            with self.lock:self.state.update(session.snapshot())
            # Pick-module evidence is streamed at >=10Hz; operator confirmation
            # expires via profile.arrow_ttl_s and must be renewed every throw.
            if self.state['arrow_source']=='pick_module':
                core.arrow_at=time.monotonic()-self.profile.arrow_ttl_s+0.5
            started_at=time.monotonic()
            next_tick=started_at;last_seq=-1;last_arrow=None;last_feedback=started_at
            while not self.stop_event.is_set():
                now=time.monotonic()
                with self.lock:
                    packet=dict(self.packet) if self.packet else None
                    arrow=self.arrow_update
                if packet and packet['seq']!=last_seq:
                    core.feed(packet['x'],packet['y'],packet['enable'],packet['trigger'],packet['connected'],packet['at'])
                    last_seq=packet['seq']
                if arrow and arrow!=last_arrow:
                    core.set_arrow(*arrow);last_arrow=arrow
                if self.state['arrow_source']=='pick_module' and not core.released:
                    if arrow is None or now-arrow[1]>0.5:
                        # Allow a half-second initial handoff window, no firing
                        # until an actual pick-module presence update has arrived.
                        core.pending_fire=False
                        if now-started_at>0.5 or (arrow and now-arrow[1]>0.5):
                            core.abort('arrow_evidence_timeout')
                measured_pose=None;measured_q=None
                if aim is not None and core.status=='aiming':
                    measured_q,measured_grip,measured_pose=robot.aim_feedback()
                    now=time.monotonic()
                    with self.lock:self.state.update(measured_joints=measured_q,measured_gripper=measured_grip)
                command=session.step(now,joints=measured_q,pose=measured_pose)
                if self.stop_event.is_set():
                    break
                was_released=self.state['release_command_issued']
                if command is not None:
                    if command['kind']=='cartesian':
                        robot.write_cartesian(command['pose'],command['gripper'],dt=command['dt'])
                    else:
                        robot.write(command['joints'],command['gripper'],dt=command['dt'])
                snap=session.snapshot()
                with self.lock:
                    self.state.update(snap)
                    if aim is not None and core.status!='aiming':
                        self.state.update(aim_ready=False,aim_message='末端调整已结束')
                    if core.released and not was_released:
                        self.state['release_dispatch_elapsed_s']=time.monotonic()-core.phase_at
                if core.status not in ACTIVE:
                    normal_done=core.status=='done'
                    break
                if self.mode=='simulation' and core.status!='aiming' and now-last_feedback>=0.2:
                    measured=robot.feedback()
                    with self.lock:self.state.update(measured_joints=measured[0],measured_gripper=measured[1][0])
                    last_feedback=now
                next_tick+=1/self.profile.rate_hz
                self.stop_event.wait(max(0,next_tick-time.monotonic()))
                # No catch-up command bursts: a late loop is rejected by core.tick.
            if self.stop_event.is_set():
                with self.lock:
                    core.abort(self.state['reason'] or 'shutdown')
                    self.state.update(status=core.status,reason=core.reason,arrow_present=False)
            if self.mode=='simulation' and normal_done:
                measured=robot.feedback()
                with self.lock:self.state.update(measured_joints=measured[0],measured_gripper=measured[1][0])
        except (Exception,SystemExit) as error:
            with self.lock:
                self.state.update(status='error',error=readable_error(error),reason='control_error')
        finally:
            if robot:
                if not normal_done:
                    try:robot.hold()
                    except Exception as e:
                        with self.lock:self.state['stop_hold_error']=str(e)
                try:robot.close()
                except Exception as e:
                    with self.lock:self.state.update(cleanup_error=str(e),status='error')
            with self.lock:
                self.state.update(busy=False,controller_connected=False,arrow_present=False,aim_ready=False,aim_message='本轮已结束')
                self.finished_session=self.session
                self.session=''

    def close(self):
        with self.lock:
            self.closed=True
            if self.state['busy']:
                self.state['reason']='shutdown'
            self.stop_event.set()
            worker=self.worker
        if worker and worker.is_alive():
            worker.join(timeout=2)
            if worker.is_alive():
                raise RuntimeError('SDK worker did not exit within 2s; physical stop may be required')
