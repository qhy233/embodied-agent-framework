"""UI bridge to the pickup App on this PC or the configured simulation LAN host.

No SDK, IK, MuJoCo instance, fixture or independent motion loop is created here.
"""
import json
import ipaddress
import os
import secrets
import threading
import time
import urllib.request
import urllib.error
from urllib.parse import urlsplit
from pathlib import Path
from .throw_core import finite

BASE='http://127.0.0.1:12322'

def validate_upstream_url(value):
    """Explicit deployment configuration, never a browser-supplied endpoint."""
    p=urlsplit(value)
    try:address=ipaddress.ip_address(p.hostname or '')
    except ValueError:raise ValueError('取投服务必须使用明确的局域网IPv4地址')
    if (address.version!=4 or not (address.is_loopback or address in ipaddress.ip_network('127.0.0.1/24'))
        or p.scheme!='http' or p.port!=12322 or p.username or p.password
        or p.path not in ('','/') or p.query or p.fragment):
        raise ValueError('取投服务地址必须是本机或192.168.0网段的HTTP 12322端口')
    return value.rstrip('/')


def request(path,payload=None):
    data=None if payload is None else json.dumps(payload).encode()
    base=validate_upstream_url(os.getenv('TOUHU_UPSTREAM_URL',BASE))
    req=urllib.request.Request(base+path,data=data,headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(req,timeout=.8) as response:return json.load(response)
    except urllib.error.HTTPError as e:
        try:message=json.load(e).get('detail',str(e))
        except Exception:message=str(e)
        raise ValueError(str(message)) from e


class SharedSimulationRuntime:
    def __init__(self,transport=request,start_poll=True):
        self.transport=transport;self.lock=threading.RLock();self.quit=threading.Event()
        self.session='';self.finished='';self.kind='';self.seq=-1;self.heartbeat=0.
        self.auto=False;self.auto_started=0.;self.auto_stage='';self.auto_fired=False
        self.entered_at=0.;self.saw_active=False;self.discovered_at=0.;self.actions=set()
        profile=json.loads((Path(__file__).parents[1]/'config/simulation.json').read_text())['profile']
        self.state=dict(status='connecting',busy=False,profile=profile,hardware_calibrated=False,
            shared_auto_running=False,shared_auto_available=False,shared_connected=False,shared_overview='',shared_preview='',shared_frame_age_s=None,
            shared_frame_id=None,shared_time_s=None,shared_phase='',shared_message='',shared_holding=False,
            shared_planar_throw={},shared_planar_result={},shared_manual_control=False,shared_target_ready=False,shared_throw_available=False,shared_owned=False,shared_drive_available=False,shared_restart_available=False,shared_base_pose=[0,0,0],shared_base_velocity=[0,0],
            shared_backend='本地MuJoCo + IK（非官方WBC）',error='',reason='',
            aim_offset_m=[0,0,0],aim_distance_m=0.,aim_measured_distance_m=0.,aim_radius_m=.15,
            aim_ready=False,aim_message='',release_command_issued=False,release_dispatch_elapsed_s=None)
        self.thread=None
        if start_poll:
            self.thread=threading.Thread(target=self._poll,daemon=True,name='touhu-shared-view');self.thread.start()

    def _read(self):
        raw=self.transport('/api/state/snapshot');data=raw.get('touhu',{})
        if data.get('mode')!='mujoco':raise ValueError('12322不是本地MuJoCo模式，已拒绝共享控制')
        return data

    def _post(self,name,payload):
        if name not in self.actions:raise ValueError('共享仿真尚未提供接口：'+name)
        result=self.transport('/api/actions/'+name,payload)
        if result.get('success') is not True:raise ValueError(str(result.get('error',result)))
        return result

    def refresh(self):
        with self.lock:return self._refresh()

    def _refresh(self):
        data=self._read();now=time.monotonic()
        if now-self.discovered_at>1:
            actions=self.transport('/api/actions').get('actions',[])
            self.actions={a.get('id',a.get('name')) for a in actions};self.discovered_at=now
        if self.auto:self._advance_auto(data,now)
        sim=data.get('simulation',{});throw=data.get('throw_state') or {};phase=data.get('phase','')
        stamp=sim.get('preview_stamp',sim.get('overview_stamp'));age=max(0,time.time()-stamp) if isinstance(stamp,(int,float)) else None
        with self.lock:
            ours=bool(self.session)
            if ours and data.get('control_session') != self.session:
                self.finished=self.session;self.session='';self.kind='';self.auto=False;ours=False
            active=bool(data.get('busy'))
            if ours and (self.kind in ('pick','drive') or phase.startswith('throw_')):self.saw_active=True
            if ours and not self.auto and not active and (self.saw_active or now-self.entered_at>1):
                self.finished=self.session;self.session='';self.kind='';self.auto=False;ours=False
            status=throw.get('status','aiming') if phase.startswith('throw_') else {
                'drive_active':'driving','scene_restarting':'preparing','success':'prepared','failed':'error','stopped':'aborted','idle':'idle','scanning':'idle'
            }.get(phase,'preparing' if active else 'idle')
            self.state.update(throw if phase.startswith('throw_') else dict(aim_ready=False,release_command_issued=False))
            self.state.update(status=status,busy=active or self.auto,shared_auto_running=self.auto,shared_auto_available={'sim_restart','pick_start','throw_begin','throw_input','pick_heartbeat','pick_stop'}<=self.actions,shared_connected=True,shared_owned=ours,
                shared_overview='',shared_preview=data.get('preview') or '',
                shared_frame_age_s=age,shared_frame_id=sim.get('frame_id'),shared_time_s=sim.get('time_s'),
                shared_phase=phase,shared_message=data.get('message',''),shared_holding=bool(data.get('holding')),
                shared_planar_throw=data.get('planar_throw') or {},shared_planar_result=data.get('planar_throw_result') or {},
                shared_manual_control=bool(data.get('manual_control')),
                shared_target_ready=bool((data.get('target') or {}).get('ready')),
                shared_drive_available={'sim_drive_begin','sim_drive_input'}<=self.actions,
                shared_restart_available='sim_restart' in self.actions,
                shared_base_pose=sim.get('base_pose',[0,0,0]),shared_base_velocity=sim.get('base_velocity',[0,0]),
                shared_throw_available={'throw_begin','throw_input','pick_heartbeat','pick_stop'}<=self.actions,
                measured_joints=sim.get('right_q',[]),shared_backend=sim.get('backend','本地MuJoCo + IK（非官方WBC）'),
                error=data.get('message','') if phase=='failed' else '',reason=throw.get('reason',''),
                release_dispatch_elapsed_s=throw.get('release_command_elapsed_s'))
        return data

    def _advance_auto(self,data,now):
        """Explicit one-click local simulation round, using the same upstream owner.

        Reset occurs only before picking. No resets/fixtures during the handoff.
        Manual input and browser focus are irrelevant to this bounded sequence.
        """
        if data.get('control_session')!=self.session:
            self.auto=False
            return
        phase=data.get('phase','')
        if phase in ('failed','stopped','throw_done'):
            self.auto=False
            return
        if now-self.auto_started>90:
            self.stop();raise ValueError('一键取投超过90秒，已停止')
        if now-self.heartbeat>.15:
            self._post('pick_heartbeat',dict(session=self.session));self.heartbeat=now
        if self.auto_stage=='scan' and not data.get('busy') and (data.get('target') or {}).get('ready'):
            self._post('pick_start',dict(session=self.session,confirmed=True));self.auto_stage='pick'
        elif self.auto_stage=='pick' and phase=='success' and not data.get('busy'):
            if not data.get('holding'):self.stop();raise ValueError('未夹稳箭矢，自动投掷已取消')
            self._post('throw_begin',dict(session=self.session,confirmed=True,keyboard_teleop=False))
            self.auto_stage='throw';self.seq=0
        elif self.auto_stage=='throw' and data.get('busy') and phase.startswith('throw_'):
            # Send at least one neutral input before a single rising trigger.
            ready=bool((data.get('throw_state') or {}).get('aim_ready'))
            trigger=self.seq>0 and ready and not self.auto_fired
            self.seq+=1
            self._post('throw_input',dict(session=self.session,seq=self.seq,x=0,y=0,enabled=True,trigger=trigger,connected=True))
            if trigger:self.auto_fired=True

    def _poll(self):
        while not self.quit.is_set():
            try:self.refresh()
            except Exception as e:
                with self.lock:self.state.update(shared_auto_running=False,shared_auto_available=False,shared_connected=False,shared_overview='',shared_preview='',error=str(e),aim_ready=False)
                # Manual mode never synthesizes input. Explicit automatic rounds own their heartbeat.
            self.quit.wait(.05 if self.auto else .2)

    def snapshot(self):
        with self.lock:return dict(self.state)

    def _new_session(self,kind):
        self.session=secrets.token_urlsafe(24);self.finished='';self.kind=kind;self.seq=-1
        self.entered_at=time.monotonic();self.saw_active=False;self.heartbeat=0.
        return self.session

    def start(self,payload):
        if payload.get('confirmed') is not True or payload.get('arrow_present') is not True:
            raise ValueError('请确认已持箭和运动区域')
        with self.lock:
            data=self.refresh()
            if self.auto or data.get('busy') or data.get('phase')!='success' or not data.get('holding'):
                raise ValueError('须先在同一仿真中完成取箭并夹稳，不能用勾选代替实际持箭')
            token=self._new_session('throw')
            try:self._post('throw_begin',dict(session=token,confirmed=True,keyboard_teleop=payload.get('keyboard_teleop') is True))
            except Exception:self.session='';self.kind='';raise
            self.state.update(busy=True,status='aiming',shared_owned=True)
            return dict(success=True,session=token,mode='shared_simulation')

    def pick_action(self,payload):
        operation=payload.get('operation')
        with self.lock:
            data=self.refresh()
            if data.get('busy') or self.auto:raise ValueError('共享仿真正在执行动作')
            if operation=='auto':
                if payload.get('confirmed') is not True:raise ValueError('请确认一键仿真')
                required={'sim_restart','pick_start','throw_begin','throw_input','pick_heartbeat','pick_stop'}
                if not required<=self.actions:raise ValueError('共享仿真缺少自动取投接口')
                token=self._new_session('auto')
                try:self._post('sim_restart',dict(session=token,confirmed=True))
                except Exception:self.session='';self.kind='';raise
                self.auto=True;self.auto_started=time.monotonic();self.auto_stage='scan';self.auto_fired=False
                self.state.update(busy=True,shared_owned=True,shared_auto_running=True)
                return dict(success=True,session=token)
            if operation=='scan':return self._post('pick_scan',{})
            if operation!='scan' and payload.get('confirmed') is not True:raise ValueError('请确认运动区域')
            if operation=='manual' and data.get('holding'):
                return self.start(dict(confirmed=True,arrow_present=True,keyboard_teleop=True))
            if operation=='manual' and payload.get('arm'):
                raise ValueError('先完成取箭，持箭后才能用Shift调整末端')
            if operation not in {'start','reset','drive','restart','manual'}:raise ValueError('未知仿真操作')
            if payload.get('confirmed') is not True:raise ValueError('请确认运动区域')
            token=self._new_session('drive' if operation in ('drive','manual') else 'pick')
            action={'start':'pick_start','reset':'pick_reset','drive':'sim_drive_begin','restart':'sim_restart','manual':'sim_drive_begin'}[operation]
            try:self._post(action,dict(session=token,confirmed=True,auto_stop=operation=='manual'))
            except Exception:self.session='';self.kind='';raise
            self.state.update(busy=True,shared_owned=True)
            return dict(success=True,session=token)

    def input(self,payload):
        with self.lock:
            token=payload.get('session')
            if token and token==self.finished:return dict(success=True,ended=True)
            if not self.session or token!=self.session:raise ValueError('共享控制会话无效')
            if self.auto:raise ValueError('一键取投执行中，请使用停止按钮，不接受手动输入')
            x=finite(payload.get('x'),'x');y=finite(payload.get('y'),'y');seq=payload.get('seq')
            if abs(x)>1 or abs(y)>1 or type(seq) is not int or seq<=self.seq:raise ValueError('共享输入范围/序号无效')
            if any(type(payload.get(k)) is not bool for k in ['enable','trigger','connected']):raise ValueError('输入开关必须是布尔值')
            # Never turn stale cached packets into fresh upstream control.
            data=self._read()
            if not data.get('busy') and time.monotonic()-self.entered_at>.05:
                self.finished=self.session;self.session='';self.kind=''
                return dict(success=True,ended=True)
            if data.get('control_session') != token:
                self.finished=self.session;self.session='';self.kind=''
                return dict(success=True,ended=True)
            self.seq=seq
            if not payload['connected']:return self.stop()
            if time.monotonic()-self.heartbeat>.15:
                self._post('pick_heartbeat',dict(session=token));self.heartbeat=time.monotonic()
            if self.kind=='drive':
                self._post('sim_drive_input',dict(session=token,seq=seq,forward=0 if payload['enable'] else y,turn=0 if payload['enable'] else -x))
            if self.kind=='throw':
                self._post('throw_input',dict(session=token,seq=seq,x=x,y=y,enabled=payload['enable'],trigger=payload['trigger'],connected=True))
            return dict(success=True)

    def stop(self,payload=None):
        with self.lock:
            if not self.session:return dict(success=True,requested=False)
            if payload is not None and payload.get('session') != self.session:
                return dict(success=True,requested=False)
            data=self._read()
            if (data.get('busy') or self.auto) and data.get('control_session') == self.session:
                self._post('pick_stop',{})
            else:
                self.finished=self.session;self.session='';self.kind='';self.auto=False;self.state.update(shared_owned=False,shared_auto_running=False)
                return dict(success=True,requested=False)
            self.finished=self.session;self.session='';self.kind='';self.auto=False;self.state.update(shared_owned=False,shared_auto_running=False)
            return dict(success=True,requested=True)

    def arrow_status(self,payload):
        if payload.get('session')!=self.session:raise ValueError('共享控制会话无效')
        if payload.get('present') is not False:raise ValueError('实际持箭由共享仿真检测，不能手动覆盖为true')
        return self.stop()

    def simulation_action(self,payload,prepare=False):
        if prepare:raise ValueError('共享仿真必须连续取箭交接，不单独重置起投姿态')
        self.refresh();return dict(success=True)

    def close(self):
        self.quit.set()
        try:self.stop()
        except Exception:pass  # Upstream input/heartbeat watchdog remains effective.
        if self.thread:self.thread.join(timeout=2)
