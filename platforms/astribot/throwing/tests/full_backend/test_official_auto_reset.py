import threading,time
from types import SimpleNamespace
import numpy as np
import pytest
from src.touhu.official_scene import OfficialScene
from src.touhu.official_sequence import Sequence
from .test_official_pick_action import controller


def test_reset_action_accepts_displaced_base(monkeypatch):
 c=controller(monkeypatch)
 assert c.action('sdk_pick_reset',{'session':'reset-after-driving','confirmed':True})['accepted']
 assert c.job['kind']=='sdk_pick_reset'


def test_world_reset_ack_without_physics_feedback_is_not_success(monkeypatch):
 scene=OfficialScene.__new__(OfficialScene);scene.lock=threading.Lock();scene.reset_epoch=2
 scene.chassis={'position':[.7,.2,.9],'received_at':time.time()}
 class Queue:
  def put(self,cmd):cmd['done'].set()
 scene.reset_requests=Queue();ticks=iter(range(30))
 monkeypatch.setattr(time,'monotonic',lambda:next(ticks));monkeypatch.setattr(time,'sleep',lambda _:None)
 with pytest.raises(RuntimeError,match='归零反馈'):scene.reset_simulation_for_new_round()


def test_reset_checks_new_epoch_and_zero_base(monkeypatch):
 scene=OfficialScene.__new__(OfficialScene);scene.lock=threading.Lock();scene.reset_epoch=2
 scene.chassis={'position':[.7,.2,.9],'received_at':time.time()}
 class Queue:
  def put(self,cmd):
   assert cmd['whole_scene'];cmd['done'].set();scene.reset_epoch+=1
   scene.chassis={'position':[0,0,0],'received_at':time.time()}
 scene.reset_requests=Queue()
 scene.reset_simulation_for_new_round()


def test_reset_stops_then_resets_world_before_driving_and_opening(monkeypatch):
 flow=Sequence.__new__(Sequence);calls=[];flow.report={};flow.guard=lambda:None
 clock=[0.];monkeypatch.setattr(time,'monotonic',lambda:clock[0]);flow.cancel=SimpleNamespace(wait=lambda dt:clock.__setitem__(0,clock[0]+dt))
 flow.acquire=lambda:calls.append('acquire');flow.emit=lambda *a:None
 flow.robot=SimpleNamespace(halt=lambda:calls.append('stop'),bot=SimpleNamespace(chassis_name='chassis',reset_wbc_first_loop=lambda:calls.append('wbc'),set_joints_position=lambda *a,**kw:None),
  observe=lambda:{'base':[0,0,0],'base_velocity':[0,0,0]},grip=lambda _:calls.append('open'))
 flow.scene=SimpleNamespace(reset_simulation_for_new_round=lambda guard:calls.append('world'),reset_arrow_for_new_round=lambda:calls.append('arrow'),complete_simulation_reset=lambda epoch,**kw:None)
 flow.restore_observation_base=lambda:calls.append('drive');flow.wait=lambda _:None
 flow.prepare_observation=lambda:calls.append('arm');flow.find_target=lambda:calls.append('yolo')
 flow.reset()
 assert calls==['acquire','stop','world','wbc','drive','open','arm','arrow','yolo']
 assert flow.report['reset_passed']


def test_reset_homing_remains_cancellable():
 flow=Sequence.__new__(Sequence);flow.emit=lambda *a:None;flow.guard=lambda:None;flow.cancel=threading.Event();flow.cancel.set()
 flow.robot=SimpleNamespace(bot=object(),observe=lambda:{'base':[0,0,0]})
 with pytest.raises(RuntimeError,match='停止'):flow.restore_observation_base()


def test_old_rotation_history_only_cleared_for_confirmed_reset_epoch():
 scene=OfficialScene.__new__(OfficialScene);scene.lock=threading.Lock();scene.reset_epoch=3;scene.chassis_max_yaw=.7
 scene.chassis={'position':[0,0,0],'received_at':time.time()}
 with pytest.raises(RuntimeError):scene.complete_simulation_reset(2)
 assert scene.chassis_max_yaw==.7
 scene.complete_simulation_reset(3)
 assert scene.chassis_max_yaw==0
 scene.chassis['position']=[.1,0,.2]
 with pytest.raises(RuntimeError):scene.complete_simulation_reset(3)


def test_displaced_base_routes_to_full_reset_worker(monkeypatch):
 from src.touhu import official_sequence
 c=controller(monkeypatch);calls=[]
 fake=SimpleNamespace(report={},reset=lambda:calls.append('reset'),save=lambda:None)
 monkeypatch.setattr(official_sequence,'Sequence',lambda *a,**kw:fake)
 robot=SimpleNamespace(observe=lambda:{'base':[.8,.3,1.2]},halt=lambda:None)
 c._official_pick(robot,{'kind':'sdk_pick_reset'})
 assert calls==['reset'] and not c.state['holding']
 with pytest.raises(RuntimeError,match='重置仿真取箭'):c._official_pick(robot,{'kind':'sdk_pick_ready'})

@pytest.mark.parametrize('always_moving',[False,True])
def test_homing_waits_for_continuous_quiet_window(monkeypatch,always_moving):
 clock=[0.];position=np.zeros(3);events=[]
 monkeypatch.setattr(time,'monotonic',lambda:clock[0])
 flow=Sequence.__new__(Sequence);flow.report={};flow.guard=lambda:None;flow.emit=lambda *x:events.append(x)
 flow.cancel=SimpleNamespace(is_set=lambda:False,wait=lambda dt:clock.__setitem__(0,clock[0]+.02))
 def command(names,q,**kwargs):position[:]=q[0]
 def observe():
  # A late bounce after 0.8 seconds of apparent stillness must restart the timer.
  moving=clock[0]>=12 and (always_moving or 12.8<=clock[0]<13.)
  return {'base':position.tolist(),'base_velocity':[.02 if moving else 0,0,0]}
 flow.robot=SimpleNamespace(bot=SimpleNamespace(chassis_name='chassis',set_joints_position=command),observe=observe)
 if always_moving:
  with pytest.raises(RuntimeError,match='超时'):flow.restore_observation_base()
  assert 'base_reset' not in flow.report
 else:
  flow.restore_observation_base()
  assert clock[0]>=14. and flow.report['base_reset']['continuous_still_s']>=1.
 assert sum(stage=='settling_base' for stage,_ in events)==1
