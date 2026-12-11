import json
import hashlib
from types import SimpleNamespace
import time
import threading
import pytest
from src.touhu.controller import PickController, ROOT
from src.touhu.official_sequence import Sequence

def controller(monkeypatch):
    c=PickController(mode='mock')
    c.mode='sdk_simulation'
    c.fixture_profile=json.loads((ROOT/'config/official_fixture.json').read_text())
    # Unit tests use a synthetic validated fixture, independent of unfinished
    # live scene calibration; production continues to reject stale hashes.
    c.fixture_profile['scene_sha256']=hashlib.sha256((ROOT/'sim/official/scene_kinematic.xml').read_bytes()).hexdigest()
    c.official_scene=SimpleNamespace(error=None)
    c.official_vision=SimpleNamespace(snapshot=lambda:({'ready':True},''))
    monkeypatch.setattr(c,'_ensure_workers',lambda:None)
    return c

def test_pick_independent_of_throw_lock(monkeypatch):
    c=controller(monkeypatch)
    c.fixture_profile.update(pick_validated=True,validated=False,workflow_pending=['投掷未验证'])
    assert c._official_errors()
    assert c.action('sdk_pick',{'session':'test-pick-session','confirmed':True})['accepted']
    assert c.job['kind']=='sdk_pick'

@pytest.mark.parametrize('mode',['real','mock'])
def test_simulation_pick_never_opens_hardware(monkeypatch,mode):
    c=controller(monkeypatch);c.mode=mode
    with pytest.raises(ValueError):c.action('sdk_pick',{'session':'test-pick-session','confirmed':True})
    assert c.job is None

def test_stale_vision_and_hold_refuse_pick_but_explicit_reset_allowed(monkeypatch):
    c=controller(monkeypatch)
    c.official_vision=SimpleNamespace(snapshot=lambda:({'ready':False,'message':'过期'},''))
    with pytest.raises(ValueError,match='过期'):c.action('sdk_pick',{'session':'test-pick-session','confirmed':True})
    c.state['holding']=True
    with pytest.raises(ValueError,match='已持箭'):c.action('sdk_pick',{'session':'test-pick-session','confirmed':True})
    assert c.action('sdk_pick_reset',{'session':'test-reset-session','confirmed':True})['accepted']
    assert c.job['kind']=='sdk_pick_reset'

def test_unvalidated_pick_and_changed_scene_rejected(monkeypatch):
    c=controller(monkeypatch);c.fixture_profile['pick_validated']=False
    with pytest.raises(ValueError,match='尚未验证'):c.action('sdk_pick',{'session':'test-pick-session','confirmed':True})
    c.fixture_profile.update(pick_validated=True,scene_sha256='wrong')
    with pytest.raises(ValueError,match='场景'):c.action('sdk_pick',{'session':'test-pick-session','confirmed':True})

def test_closed_gripper_is_never_automatically_opened():
    flow=Sequence.__new__(Sequence)
    flow.robot=SimpleNamespace(feedback=lambda:(99.,7.))
    with pytest.raises(RuntimeError,match='不能自动张爪'):flow.pick()

def test_observation_uses_fresh_vision_without_moving():
    flow=Sequence.__new__(Sequence);flow.report={};flow.emit=lambda *_:None
    flow.check=lambda:{'right_joints':[0.]*7}
    flow.robot=SimpleNamespace(bot=SimpleNamespace(arm_right_name='right',get_joints_position_limit=lambda _ :([[-3.]*7],[[3.]*7])))
    v={'ready':True,'target':{'stamp':time.time(),'xyz':[.5,-.2,1.1]}}
    flow.vision=lambda:v
    assert flow.find_target() is v
    assert flow.report['observation_search']['offset_rad']==0

def test_observation_cannot_scan_with_closed_gripper(monkeypatch):
    flow=Sequence.__new__(Sequence);flow.report={};flow.emit=lambda *_:None
    flow.check=lambda:{'right_joints':[0.]*7};flow.cancel=threading.Event()
    flow.robot=SimpleNamespace(feedback=lambda:(99.,7.),bot=SimpleNamespace(arm_right_name='right',get_joints_position_limit=lambda _ :([[-3.]*7],[[3.]*7])))
    flow.vision=lambda:{'ready':False}
    ticks=iter(range(0,100,5));monkeypatch.setattr(time,'monotonic',lambda:next(ticks))
    with pytest.raises(RuntimeError,match='禁止观察扫描'):flow.find_target()

def test_ready_requires_separate_validation(monkeypatch):
    c=controller(monkeypatch);c.fixture_profile['ready_validated']=False
    with pytest.raises(ValueError,match='准备位尚未验证'):
        c.action('sdk_pick_ready',{'session':'test-ready-session','confirmed':True})
    c.fixture_profile['ready_validated']=True
    assert c.action('sdk_pick_ready',{'session':'test-ready-session','confirmed':True})['accepted']
    assert c.job['kind']=='sdk_pick_ready'


def test_t1_anatomical_angle_is_not_joint_readout():
    from src.touhu.official_sequence import arm_geometry
    import math
    alpha=math.atan2(.03,.27)
    q=[math.pi/2-alpha,0,math.pi/2,3*math.pi/4+alpha,0,0,0]
    g=arm_geometry(q,[0,0,1,0,0,0,1])
    assert abs(g['upper_elevation_deg'])<.01
    assert abs(g['elbow_interior_deg']-45)<.01
