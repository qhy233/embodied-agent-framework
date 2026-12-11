import threading
from types import SimpleNamespace
import numpy as np
import pytest
from src.touhu import official_teleop as teleop
from .test_official_pick_action import controller


def payload(**changes):
    return dict(session='keyboard-session',seq=1,input_source='keyboard',forward=0,turn=0,lateral=0,**changes)

@pytest.mark.parametrize('value',[True,float('nan'),float('inf'),1.01,'1'])
def test_invalid_axis_rejected(value):
    p=payload();p['forward']=value
    with pytest.raises(ValueError):teleop.packet(p)

def test_fixed_origin_and_plane_limit():
    origin=[.4,-.3,.9,0,0,0,1];offset=0
    for _ in range(1000):target,offset=teleop.target_pose(origin,offset,1,.02)
    assert offset==.15
    assert target[[0,2,3,4,5,6]].tolist()==np.array(origin)[[0,2,3,4,5,6]].tolist()
    assert origin==[.4,-.3,.9,0,0,0,1]
    for _ in range(2000):target,offset=teleop.target_pose(origin,offset,-1,.02)
    assert offset==-.15


def test_owner_sequence_and_arm_ready_guards(monkeypatch):
    c=controller(monkeypatch)
    c.action('sdk_teleop_begin',{'session':'keyboard-session'})
    p=payload();c.action('sdk_teleop_input',p)
    with pytest.raises(ValueError,match='重复'):c.action('sdk_teleop_input',p)
    p.update(seq=2,session='wrong-session')
    with pytest.raises(ValueError,match='不匹配'):c.action('sdk_teleop_input',p)
    p.update(session='keyboard-session',lateral=1)
    with pytest.raises(ValueError,match='准备位'):c.action('sdk_teleop_input',p)
    with pytest.raises(ValueError,match='执行'):c.action('sdk_teleop_begin',{'session':'second-session'})
    c.state['holding']=True;c.teleop_origin=[0,0,0,0,0,0,1]
    assert c.action('sdk_teleop_input',p)['success']

@pytest.mark.parametrize('mode',['real','mock','mujoco'])
def test_no_hardware_or_local_ik(monkeypatch,mode):
    c=controller(monkeypatch);c.mode=mode
    with pytest.raises(ValueError,match='官方仿真'):c.action('sdk_teleop_begin',{'session':'keyboard-session'})


def test_watchdog_zeroes_and_halts_on_lost_input(monkeypatch):
    clock=[0.];commands=[];halted=[]
    monkeypatch.setattr(teleop.time,'monotonic',lambda:clock[0])
    quit=SimpleNamespace(is_set=lambda:False,wait=lambda dt:clock.__setitem__(0,clock[0]+max(dt,.02)))
    c=SimpleNamespace(mode='sdk_simulation',teleop_origin=None,teleop_offset=0.,teleop_payload=None,state={'holding':False},
        quit=quit,cancel=threading.Event(),lock=threading.RLock(),
        teleop_input={'received_at':0.,'values':[1,0,0]},phase=lambda *a:None)
    c.update=lambda **kw:c.state.update(kw)
    bot=SimpleNamespace(chassis_name='chassis',set_head_follow_effector=lambda x:None,
        set_wbc_tracking_weights=lambda *a:'success',set_joints_velocity=lambda n,v:commands.append((clock[0],v[0])))
    obs={'right_pose':[.4,-.3,.9,0,0,0,1],'base':[0,0,0],'base_velocity':[0,0,0]}
    robot=SimpleNamespace(identity=object(),acquire=lambda:None,bot=bot,observe=lambda:obs,halt=lambda:halted.append(True))
    teleop.run(c,robot)
    assert any(v[0]>0 for _,v in commands)
    assert all(v==[0,0,0] for t,v in commands if t>=.36)
    assert commands[-1][1]==[0,0,0] and halted and not c.state['official_teleop']['active']


def test_screen_vertical_input_and_combined_radius():
    p=payload();p.update(input_source='screen',vertical=1,lateral=1)
    assert teleop.packet(p)[1]==[0.,0.,1.,1.]
    origin=[.4,-.3,.9,0,0,0,1];offset=[0.,0.]
    for _ in range(1000):target,offset=teleop.target_pose_2d(origin,offset,[1,1],.02)
    assert np.linalg.norm(offset)==pytest.approx(.15)
    assert target[1]>origin[1] and target[2]>origin[2]
    assert target[[0,3,4,5,6]].tolist()==np.array(origin)[[0,3,4,5,6]].tolist()


def test_vertical_requires_grasp_ready(monkeypatch):
    c=controller(monkeypatch);c.action('sdk_teleop_begin',{'session':'keyboard-session'})
    p=payload();p.update(input_source='screen',vertical=1)
    with pytest.raises(ValueError,match='准备位'):c.action('sdk_teleop_input',p)
