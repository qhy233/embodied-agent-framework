import time
import pytest
from src.touhu.throw_gate import ThrowGate
from .test_official_pick_action import controller

OBS={'base_velocity':[0,0,0],'right_velocity':[0]*7,'right_joints':[0]*7,'right_pose':[0,0,1,0,0,0,1]}

def settle(g,start=0):
    for i in range(12):g.observe(OBS,start+i*.05,True)

def test_still_window_fresh_feedback_and_motion_restart():
    g=ThrowGate();settle(g)
    assert g.status(.55)['ready']
    assert not g.status(.8)['ready']
    g.observe(OBS,.8,True)
    assert not g.status(.8)['ready']
    settle(g,1)
    g.observe({**OBS,'right_joints':[.007]*7},1.56,True)
    assert not g.status(1.56)['ready']
    settle(g,2)
    g.observe({**OBS,'base_velocity':[.01,0,0]},2.56,True)
    assert not g.status(2.56)['ready']
    settle(g,3)
    assert not g.status(3.55,locked=True)['ready']
    g.observe(OBS,3.56,False)
    assert not g.status(3.56)['ready']

def prepared(monkeypatch):
    c=controller(monkeypatch);c.state.update(holding=True,phase='ready45')
    c.teleop_origin=[0,0,1,0,0,0,1]
    settle(c.throw_gate,time.monotonic()-.55)
    return c

def test_commit_is_atomic_and_rejects_duplicate_and_late_movement(monkeypatch):
    c=prepared(monkeypatch)
    p={'session':'throw-session','confirmed':True}
    assert c.action('sdk_throw_commit',p)['accepted']
    assert c.throw_locked and c.job['kind']=='sdk_throw_trial'
    assert c.teleop_input is None and not c.throw_gate.status(time.monotonic())['ready']
    with pytest.raises(ValueError):c.action('sdk_throw_commit',p)
    with pytest.raises(ValueError,match='锁定'):c.action('sdk_teleop_begin',{'session':'late-session'})
    with pytest.raises(ValueError,match='锁定'):c.action('sdk_teleop_input',{'session':'old-session'})
    c.state.update(busy=False,phase='failed')
    with pytest.raises(ValueError,match='锁定'):c.action('sdk_teleop_begin',{'session':'late-session'})
    c.action('pick_stop',{})
    assert c.throw_locked
    c.action('sdk_pick_reset',{'session':'reset-session','confirmed':True})
    assert not c.throw_locked and not c.throw_gate.status(time.monotonic())['ready']

def test_input_wins_race_then_throw_is_rejected(monkeypatch):
    c=prepared(monkeypatch)
    c.action('sdk_teleop_begin',{'session':'move-session'})
    with pytest.raises(ValueError):c.action('sdk_throw_commit',{'session':'throw-session','confirmed':True})
    assert not c.throw_locked and c.job['kind']=='sdk_teleop'

@pytest.mark.parametrize('missing',['holding','origin','still'])
def test_commit_never_auto_picks_or_throws_without_ready(monkeypatch,missing):
    c=prepared(monkeypatch)
    if missing=='holding':c.state['holding']=False
    if missing=='origin':c.teleop_origin=None
    if missing=='still':c.throw_gate.invalidate()
    with pytest.raises(ValueError):c.action('sdk_throw_commit',{'session':'throw-session','confirmed':True})
    assert c.job is None


def test_pick_ready_automatically_settles_without_keyboard(monkeypatch):
    from types import SimpleNamespace
    import src.touhu.controller as module
    clock=[10.];monkeypatch.setattr(module.time,'monotonic',lambda:clock[0])
    c=prepared(monkeypatch);c.state['busy']=True
    c.cancel=SimpleNamespace(wait=lambda dt:clock.__setitem__(0,clock[0]+dt))
    c._settle_ready_for_throw(SimpleNamespace(observe=lambda:OBS),lambda:None)
    assert c.state['phase']=='ready45'
    assert c.throw_gate.status(clock[0])['ready']
    assert c.teleop_input is None and c.teleop_seq==-1


def test_velocity_noise_does_not_require_a_keyboard_nudge():
    g=ThrowGate()
    for i in range(12):
        obs={**OBS,'right_velocity':[.14]*7,'right_joints':[.001*(i%2)]*7}
        g.observe(obs,i*.05,True)
    assert g.status(.55)['ready']
    g.observe({**OBS,'right_pose':[.003,0,1,0,0,0,1]},.56,True)
    assert not g.status(.56)['ready']
