"""UI bridge to the pick App's single official SDK/WBC worker.

Rejects local MuJoCo. No fallback, local inverse kinematics or scene reset.
"""
import threading
import time
from .shared_simulation import SharedSimulationRuntime,request


class OfficialRuntime(SharedSimulationRuntime):
    def __init__(self,target='sdk_simulation',transport=request,start_poll=True):
        if target not in ('sdk_simulation','real'):raise ValueError('官方目标必须是sdk_simulation或real')
        self.target=target
        super().__init__(transport,start_poll=False)
        self.state.update(official_target=target,official_blockers=[],shared_backend='官方SDK / WBC（尚未验证连接）')
        if start_poll:
            self.thread=threading.Thread(target=self._poll,daemon=True,name='touhu-official-view');self.thread.start()

    def _read(self):
        data=self.transport('/api/state/snapshot').get('touhu',{})
        if data.get('mode')!=self.target or data.get('motion_backend')!='official_sdk_wbc':
            raise ValueError('当前12322仍非所选官方SDK后端；拒绝回退到本地逆解')
        return data

    def _refresh(self):
        data=super()._refresh()
        blockers=data.get('official_blockers',[])
        pick_blockers=data.get('official_pick_blockers',['独立取箭接口未就绪'])
        self.state.update(official_blockers=blockers,official_target=self.target,
            official_teleop_available=data.get('official_teleop_available',False),
            official_teleop_arm_ready=data.get('official_teleop_arm_ready',False),
            official_teleop=data.get('official_teleop',{}),
            official_throw_gate=data.get('official_throw_gate',{}),official_throw_trial=data.get('official_throw_trial'),
            official_pick_blockers=pick_blockers,official_ready_blockers=data.get('official_ready_blockers',['准备位未验证']),
            official_ready_available='sdk_pick_ready' in self.actions and not data.get('official_ready_blockers',['准备位未验证']),official_pick_result=data.get('official_pick_result'),
            official_pick_available='sdk_pick' in self.actions and not pick_blockers,
            official_pick_reset_available='sdk_pick_reset' in self.actions and not pick_blockers,
            official_pick_running=self.auto and self.auto_stage in ('pick','pick_ready'),
            shared_auto_running=self.auto and self.auto_stage=='auto',
            shared_backend='官方SDK / WBC',official_localization=data.get('localization_source','camera_rgbd'),official_vision=data.get('official_vision',{}),official_round_result=data.get('official_round_result'),official_trial_profile=data.get('official_trial_profile',{}),shared_auto_available='sdk_round' in self.actions and not blockers,
            shared_throw_available=False,shared_drive_available=False,shared_restart_available=False,
            official_readable=bool((data.get('sdk_connection') or {}).get('readable')),
            shared_message=data.get('message',''))
        if data.get('phase')=='throw_done':self.state['status']='done' if (data.get('official_throw_trial') or {}).get('passed') else 'completed_unverified'
        elif data.get('phase') in ('throw_test','throw_preflight','throw_swing'):self.state['status']='swing'
        elif self.auto_stage in ('pick','pick_ready') and data.get('busy'):self.state['status']='picking'
        elif self.auto_stage=='pick_reset' and data.get('busy'):self.state['status']='resetting'
        elif data.get('phase')=='sdk_teleop':self.state['status']='interactive'
        elif data.get('phase')=='ready45':self.state['status']='ready45'
        elif data.get('phase')=='success' and (data.get('official_pick_result') or {}).get('pick_passed'):self.state['status']='picked'
        return data

    def pick_action(self,payload):
        op=payload.get('operation')
        if op not in ('auto','check','pick','pick_ready','pick_reset','teleop','throw'):raise ValueError('未知官方取投操作')
        with self.lock:
            data=self.refresh()
            if self.auto or data.get('busy'):raise ValueError('官方流程正在执行')
            if op=='throw':
                if self.target!='sdk_simulation':raise ValueError('投出按钮仅支持官方仿真')
                if payload.get('confirmed') is not True:raise ValueError('请确认投出')
                if not (data.get('official_throw_gate') or {}).get('ready'):raise ValueError('尚未停稳或投出已锁定')
                previous=self.session
                token=self._new_session('auto')
                try:self._post('sdk_throw_commit',dict(session=token,confirmed=True))
                except Exception:self.session='';self.kind='';raise
                self.finished=previous;self.auto=True;self.auto_started=time.monotonic();self.auto_stage='throw'
                self.state.update(busy=True,shared_owned=True,official_throw_gate={'ready':False,'locked':True,'message':'投出流程已锁定'})
                return dict(success=True,session=token)
            if op=='teleop':
                if self.target!='sdk_simulation' or not data.get('official_teleop_available'):
                    raise ValueError('官方仿真键盘互动未就绪')
                token=self._new_session('teleop')
                try:self._post('sdk_teleop_begin',dict(session=token))
                except Exception:self.session='';self.kind='';raise
                self.state.update(busy=True,shared_owned=True)
                return dict(success=True,session=token)
            if op=='auto':
                if payload.get('confirmed') is not True:raise ValueError('请确认开始官方取投')
                if data.get('official_blockers'):raise ValueError('；'.join(data['official_blockers']))
            if op in ('pick','pick_ready','pick_reset'):
                if payload.get('confirmed') is not True:raise ValueError('请确认仿真取箭操作')
                blockers=data.get('official_pick_blockers',['独立取箭接口未就绪'])
                if blockers:raise ValueError('；'.join(blockers))
                if op=='pick_ready' and data.get('official_ready_blockers',['准备位未验证']):raise ValueError('；'.join(data.get('official_ready_blockers',['准备位未验证'])))
                if op in ('pick','pick_ready'):
                    if data.get('holding'):raise ValueError('已持箭，请先重置仿真取箭')
                    if not (data.get('official_vision') or {}).get('ready'):raise ValueError('等待可信YOLO抓点')
            token=self._new_session('auto')
            action={'auto':'sdk_round','check':'sdk_check','pick':'sdk_pick','pick_ready':'sdk_pick_ready','pick_reset':'sdk_pick_reset'}[op]
            try:self._post(action,dict(session=token,confirmed=op!='check'))
            except Exception:self.session='';self.kind='';raise
            self.auto=True;self.auto_started=time.monotonic();self.auto_stage=op
            self.state.update(busy=True,shared_owned=True,shared_auto_running=op=='auto')
            return dict(success=True,session=token)

    def _advance_auto(self,data,now):
        if data.get('control_session')!=self.session:
            self.auto=False;return
        if not data.get('busy') and (self.saw_active or now-self.auto_started>1):
            self.auto=False;return
        if data.get('busy'):self.saw_active=True
        limit=250 if self.auto_stage in ('pick','pick_ready') else 120
        if now-self.auto_started>limit:
            self.stop();raise ValueError(f'官方操作超过{limit}秒，已请求停止')
        if now-self.heartbeat>.15:
            self._post('pick_heartbeat',dict(session=self.session));self.heartbeat=now

    def start(self,payload):raise ValueError('官方模式请使用一键取投；手动投掷未开放')
    def input(self,payload):
        with self.lock:
            token=payload.get('session')
            if self.auto_stage=='throw' and (self.auto or (self.state.get('official_throw_gate') or {}).get('locked')):
                return dict(success=True,ended=True)
            if token and token==self.finished:return dict(success=True,ended=True)
            if self.target!='sdk_simulation' or self.kind!='teleop' or not token or token!=self.session:
                raise ValueError('键盘控制会话无效')
            data=self._read()
            if not data.get('busy'):
                self.finished=self.session;self.session='';self.kind=''
                return dict(ended=True)
            return self._post('sdk_teleop_input',payload)
