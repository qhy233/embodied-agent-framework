import math
import numpy as np
import pytest
from src.touhu.official_fast_throw import elbow_target,PARAMETERS,motion_metrics
from .test_official_pick_action import controller

def test_elbow_only_75_degree_300ms_path_and_270ms_release():
 q=np.array([1.460139,0,math.pi/2,2.4668517,0,0,0])
 np.testing.assert_array_equal(elbow_target(q,0),q)
 end=elbow_target(q,.3)
 assert end[3]==pytest.approx(q[3]-math.radians(75))
 np.testing.assert_array_equal(end[[0,1,2,4,5,6]],q[[0,1,2,4,5,6]])
 np.testing.assert_array_equal(elbow_target(q,2),end)
 assert PARAMETERS['release_delay_s']==.27 and PARAMETERS['swing_s']==.3
 peak=math.radians(75)/(.3*.9)
 assert peak<5.

@pytest.mark.parametrize('mode',['real','mujoco','mock'])
def test_throw_trial_rejects_hardware_and_local_sim(monkeypatch,mode):
 c=controller(monkeypatch);c.mode=mode
 with pytest.raises(ValueError,match='官方仿真'):c.action('sdk_throw_trial',{'confirmed':True,'session':'test-session'})
 assert c.job is None

def test_throw_trial_requires_confirmation_and_exclusive_worker(monkeypatch):
 c=controller(monkeypatch)
 with pytest.raises(ValueError,match='确认'):c.action('sdk_throw_trial',{'session':'test-session'})
 assert c.action('sdk_throw_trial',{'confirmed':True,'session':'test-session'})['accepted']
 assert c.job['kind']=='sdk_throw_trial' and c.state['busy']
 with pytest.raises(ValueError,match='完成'):c.action('sdk_throw_trial',{'confirmed':True,'session':'second-session'})

def test_command_completion_does_not_prove_physical_timing():
 def row(t,deg):return {'wall_t':t,'q':[0,0,0,math.radians(deg),0,0,0]}
 lagging=motion_metrics([row(0,140),row(.305,90),row(.5,65)])
 assert not lagging['motion_timing_met']
 assert lagging['actual_delta_at_300ms_deg']==pytest.approx(-50)
 assert lagging['actual_target_reached_s']==.5
 assert motion_metrics([row(0,140),row(.305,65)])['motion_timing_met']
 assert not motion_metrics([row(0,140),row(.04,139)])['motion_timing_met']


@pytest.mark.parametrize('overspeed',[False,True])
def test_record_only_tracking_completes_release_but_keeps_sdk_limits(monkeypatch,tmp_path,overspeed):
 import threading
 from types import SimpleNamespace
 from src.touhu import official_fast_throw as mod
 clock=[0.];opened=[];phases=[]
 monkeypatch.setattr(mod.time,'monotonic',lambda:clock[0])
 monkeypatch.setattr(mod,'ROOT',tmp_path);(tmp_path/'docs').mkdir()
 monkeypatch.setattr(mod,'arm_geometry',lambda *a:{'upper_elevation_deg':0,'elbow_interior_deg':45})
 obs={'right_joints':[0,0,0,2.4,0,0,0],'right_velocity':[6 if overspeed else 0]*7,
      'right_pose':[.1,.02,1,0,0,0,1],'poses':[[0]*7]*3,'base':[0]*3,'base_velocity':[.02,0,0]}
 monkeypatch.setattr(mod,'Sequence',lambda *a:SimpleNamespace(acquire=lambda:None,check=lambda:obs))
 bot=SimpleNamespace(arm_right_name='right',get_current_joints_position=lambda n:[[0]*4,[0]*7,obs['right_joints']],
  get_forward_kinematics=lambda *a:{'right':[0,0,1,0,0,0,1]},get_self_closest_point=lambda *a:[.1],
  set_wbc_tracking_weights=lambda *a:'success',reset_wbc_first_loop=lambda:None,set_joints_position=lambda *a,**k:None)
 scene=SimpleNamespace(payload_relative=lambda:np.array([.2 if opened else 0,0,0]),
  object_pose=lambda:{'pose':[clock[0] if opened else 0,0,1,0,0,0,1]})
 c=SimpleNamespace(mode='sdk_simulation',state={'holding':True},teleop_origin=[0]*7,heartbeat=0,
  quit=threading.Event(),cancel=SimpleNamespace(is_set=lambda:False,wait=lambda dt:clock.__setitem__(0,clock[0]+dt)),
  official_scene=scene,official_vision=None,phase=lambda *a:phases.append(a))
 c.update=lambda **k:c.state.update(k)
 robot=SimpleNamespace(identity=object(),parts=['torso','left','right'],bot=bot,observe=lambda:obs,
  throw_limits=lambda:(np.full(7,-5.),np.full(7,5.),np.full(7,5.)),feedback=lambda:[20],grip=lambda q:opened.append(q),halt=lambda:None)
 if overspeed:
  with pytest.raises(RuntimeError,match='官方限值'):mod.run(c,robot)
  assert not opened
 else:
  mod.run(c,robot);r=c.state['official_throw_trial']
  assert opened==[0] and .270<=r['release_command_s']<=.290
  assert r['execution_complete'] and r['tracking_exceedances']
  assert r['base_motion_warnings']['count']>0
  assert r['max_tracking_error_m']>.04 and not r['passed']
  assert phases[-1][0]=='throw_done'
