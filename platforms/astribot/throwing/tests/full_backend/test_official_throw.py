import json,threading
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from src.touhu.official_throw import CartesianArc,configuration_errors
from src.touhu.hardware import Robot
from src.touhu.controller import PickController
ROOT=Path(__file__).parents[2]

def test_official_arc_fixed_y_and_no_mujoco_dependency():
 p=json.loads((ROOT/'config/official_throw.json').read_text());p['ready_orientation_xyzw']=[-.5,-.5,.5,.5]
 arc=CartesianArc([.27,-.18,1.57,*p['ready_orientation_xyzw']],p)
 poses=[arc.target('swing',t) for t in np.linspace(0,.3,101)]
 assert all(q[1]==pytest.approx(-.18) for q in poses)
 assert all(np.linalg.norm(q[3:])==pytest.approx(1) for q in poses)
 assert poses[-1][0]>poses[0][0]+.4
 assert arc.target('windup',0)==pytest.approx(arc.origin)

def test_calibration_locks_do_not_transfer_from_simulation_to_hardware():
 p=json.loads((ROOT/'config/official_throw.json').read_text())
 p.update(simulation_calibrated=True,calibration_id='fixture',ready_orientation_xyzw=[0,0,0,1],start_min_m=[0,-1,0],start_max_m=[1,0,2])
 assert not configuration_errors(p,'sdk_simulation')
 assert any('hardware_calibrated' in e for e in configuration_errors(p,'real'))
 p['release_delay_s']=.4
 assert configuration_errors(p,'sdk_simulation')

def test_official_stream_uses_wbc_and_public_gripper_api():
 calls=[]
 r=Robot.__new__(Robot);r.owner_thread=threading.get_ident();r.identity=None;r.parts=['torso','left','right']
 r.bot=SimpleNamespace(effector_right_name='gripper',set_cartesian_pose=lambda *a,**k:calls.append(('pose',a,k)),set_joints_position=lambda *a,**k:calls.append(('grip',a,k)))
 pose=[.3,-.2,1.5,0,0,0,1];held=[pose,pose,pose]
 r.stream_throw(pose,held,100.,.01)
 assert calls[0][2]==dict(control_way='direct',use_wbc=True,add_default_torso=False,dt=.01)
 assert calls[0][1][1]==held
 assert calls[1][1]==(['gripper'],[[100.]])
 assert calls[1][2]['use_wbc'] is False
 r.stream_throw(pose,held,100.,.01)
 assert len([x for x in calls if x[0]=='grip'])==1
 r.stream_throw(pose,held,0.,.01)
 assert len([x for x in calls if x[0]=='grip'])==2
 r.owner_thread=-1
 with pytest.raises(RuntimeError):r.stream_throw(pose,held,100.,.01)

def test_locked_round_does_not_start_sdk_or_reset_scene():
 c=PickController(mode='sdk_simulation')
 with pytest.raises(ValueError,match='尚未就绪'):c.action('sdk_round',{'confirmed':True,'session':'pytest-official'})
 assert c.robot_thread is None and c.sim is None
 assert c.snapshot()['official_blockers']
 c.shutdown()

def test_official_round_requires_same_payload_and_stops_after_failed_pick(monkeypatch):
 c=PickController(mode='sdk_simulation');c.target={'xyz':[0,0,0],'stamp':0,'ready':False}
 robot=SimpleNamespace(observe=lambda:{})
 def guard(*a,**k):
  import time
  c.target={'xyz':[0,0,0],'stamp':time.time(),'ready':True}
 monkeypatch.setattr(c,'_guard',guard)
 def fail(*a):raise RuntimeError('空夹')
 monkeypatch.setattr(c,'_pick',fail)
 with pytest.raises(RuntimeError,match='空夹'):c._official_round(robot,{})
 assert not c.state['holding'] and 'planar_throw' not in c.state
 c.shutdown()

@pytest.mark.parametrize('feedback_paced',[False,True])
def test_official_run_releases_only_after_wbc_tracking_and_delay(monkeypatch,feedback_paced):
 import src.touhu.official_throw as module
 clock=SimpleNamespace(t=0.)
 monkeypatch.setattr(module.time,'monotonic',lambda:clock.t)
 p=json.loads((ROOT/'config/official_throw.json').read_text())
 p.update(simulation_calibrated=True,calibration_id='test-only',ready_orientation_xyzw=[0,0,0,1],start_min_m=[0,-1,0],start_max_m=[1,0,2],swing_s=1.,release_delay_s=.5)
 p['feedback_paced']=feedback_paced
 origin=[.3,-.2,1.3,0,0,0,1];calls=[];state={}
 r=SimpleNamespace(pose=origin)
 r.observe=lambda:{'right_pose':r.pose,'right_joints':[0]*7,'right_velocity':[0]*7,'poses':[origin,origin,r.pose]}
 r.throw_limits=lambda:(np.full(7,-3),np.full(7,3),np.full(7,5))
 r.feedback=lambda:(20.,.3)
 def stream(pose,held,grip,dt):r.pose=pose;calls.append((clock.t,grip))
 r.stream_throw=stream;r.halt=lambda:None
 c=SimpleNamespace(mode='sdk_simulation',sim=None,config={'gripper_open_q':100.},
  cancel=SimpleNamespace(wait=lambda dt:setattr(clock,'t',clock.t+max(dt,.000001))),
  _guard=lambda robot,*a,**kw:robot.observe(),_bounded_pose=lambda p:p,
  update=lambda **kw:state.update(kw),phase=lambda *a:None)
 module.run(c,r,p)
 first_open=next(t for t,g in calls if g==100.)
 assert first_open>=p['windup_s']+p['settle_s']+p['release_delay_s']
 assert state['throw_state']['status']=='done' and not state['holding']
 assert state['planar_throw_result']['physical_release_verified'] is False
 # A stopped or lost-feedback run must never issue a release.
 calls.clear();clock.t=0.;r.pose=origin
 c._guard=lambda *a,**k:(_ for _ in ()).throw(RuntimeError('停止'))
 with pytest.raises(RuntimeError,match='停止'):module.run(c,r,p)
 assert not calls
