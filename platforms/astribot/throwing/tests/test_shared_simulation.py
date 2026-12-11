import time
import pytest
from src.shared_simulation import SharedSimulationRuntime

class Upstream:
    def __init__(self):
        self.calls=[];self.state=dict(mode='mujoco',phase='success',busy=False,holding=True,
            overview='jpeg',preview='wrist',simulation=dict(time_s=20,overview_stamp=time.time(),frame_id=42),target={'ready':True})
    def __call__(self,path,payload=None):
        self.calls.append((path,payload))
        if path=='/api/state/snapshot':return {'touhu':self.state}
        if path=='/api/actions':return {'actions':[{'id':n} for n in ['throw_begin','throw_input','pick_heartbeat','pick_stop','pick_scan','pick_start','pick_reset','sim_drive_begin','sim_drive_input','sim_restart']]}
        if path.endswith('/throw_begin'):self.state.update(busy=True,phase='throw_aiming',control_session=payload['session'])
        if path.endswith('/sim_drive_begin'):self.state.update(busy=True,phase='drive_active',control_session=payload['session'])
        if path.endswith('/sim_restart'):self.state.update(busy=True,phase='scene_restarting',control_session=payload['session'])
        if path.endswith('/pick_start'):self.state.update(busy=True,phase='opening',control_session=payload['session'])
        if path.endswith('/pick_stop'):self.state.update(busy=False,phase='stopped')
        return {'success':True}

def setup():
    u=Upstream();r=SharedSimulationRuntime(u,start_poll=False);r.refresh();return r,u

def packet(token,seq=1,**extra):
    return dict(session=token,seq=seq,x=.5,y=-.5,enable=True,trigger=False,connected=True,**extra)

def test_preview_is_read_only_from_same_simulator():
    r,u=setup();s=r.snapshot()
    assert s['shared_overview']=='' and s['shared_frame_id']==42
    assert s['shared_time_s']==20 and s['shared_frame_age_s']<1
    assert all(payload is None for _,payload in u.calls)
    assert not s['hardware_calibrated']

def test_only_mujoco_mode_can_receive_writes():
    r,u=setup();u.state['mode']='real'
    with pytest.raises(ValueError,match='MuJoCo'):r.start({'confirmed':True,'arrow_present':True})
    assert not any(payload for _,payload in u.calls)

def test_same_session_axis_enable_mapping_and_no_packet_reuse():
    r,u=setup();token=r.start({'confirmed':True,'arrow_present':True})['session']
    r.input(packet(token))
    command=next(p for path,p in u.calls if path.endswith('/throw_input'))
    assert command==dict(session=token,seq=1,x=.5,y=-.5,enabled=True,trigger=False,connected=True)
    assert any(path.endswith('/pick_heartbeat') for path,_ in u.calls)
    with pytest.raises(ValueError,match='序号'):r.input(packet(token))
    with pytest.raises(ValueError,match='会话'):r.input(packet('other-token',2))
    r.stop();assert u.state['phase']=='stopped'
    assert r.input(packet(token,2))['ended']

def test_checkbox_cannot_replace_actual_grasp():
    r,u=setup();u.state['holding']=False
    with pytest.raises(ValueError,match='实际持箭'):r.start({'confirmed':True,'arrow_present':True})
    assert not any(path.endswith('/throw_begin') for path,_ in u.calls)

def test_unowned_page_cannot_stop_other_page():
    r,u=setup();u.state.update(busy=True,phase='throw_aiming')
    assert not r.stop()['requested']
    assert not any(path.endswith('/pick_stop') for path,_ in u.calls)

def test_end_race_does_not_forward_input_after_host_completion():
    r,u=setup();token=r.start({'confirmed':True,'arrow_present':True})['session']
    u.state.update(busy=False,phase='throw_done');r.entered_at-=1
    assert r.input(packet(token))['ended']
    assert not any(path.endswith('/throw_input') for path,_ in u.calls)

def test_pick_heartbeat_without_throw_command():
    r,u=setup();u.state['holding']=False
    token=r.pick_action({'operation':'start','confirmed':True})['session']
    r.input(packet(token))
    assert any(path.endswith('/pick_heartbeat') for path,_ in u.calls)
    assert not any(path.endswith('/throw_input') for path,_ in u.calls)


def test_lost_upstream_ownership_never_stops_or_controls_new_owner():
    r,u=setup();token=r.start({'confirmed':True,'arrow_present':True})['session']
    u.state['control_session']='another-page'
    assert not r.stop({'session':token})['requested']
    assert not any(path.endswith('/pick_stop') for path,_ in u.calls)

def test_other_browser_tab_cannot_stop_current_session():
    r,u=setup();token=r.start({'confirmed':True,'arrow_present':True})['session']
    assert not r.stop({})['requested']
    assert r.session==token
    assert not any(path.endswith('/pick_stop') for path,_ in u.calls)


def test_drive_routes_wasd_without_throw_or_release():
    r,u=setup();token=r.pick_action({'operation':'drive','confirmed':True})['session']
    r.input({**packet(token),'enable':False});r.refresh()
    assert r.snapshot()['status']=='driving'
    commands=[(path,p) for path,p in u.calls if path.endswith('/sim_drive_input')]
    assert commands[-1][1]==dict(session=token,seq=1,forward=-.5,turn=-.5)
    assert not any(path.endswith('/throw_input') for path,_ in u.calls)

def test_restart_routes_same_scene_and_clears_previous_owner():
    r,u=setup();u.state.update(phase='throw_done',holding=False)
    token=r.pick_action({'operation':'restart','confirmed':True})['session']
    assert any(path.endswith('/sim_restart') for path,_ in u.calls)
    u.state.update(busy=False,phase='scanning');r.entered_at-=2;r.refresh()
    assert r.input(packet(token))['ended']
    assert r.snapshot()['status']=='idle'


def test_manual_keyboard_uses_actual_grasp_and_requests_combined_control():
    r,u=setup();r.pick_action({'operation':'manual','arm':True,'confirmed':True})
    command=next(p for path,p in u.calls if path.endswith('/throw_begin'))
    assert command['keyboard_teleop'] is True

def test_shift_never_drives_without_arrow():
    r,u=setup();u.state['holding']=False
    with pytest.raises(ValueError,match='先完成取箭'):
        r.pick_action({'operation':'manual','arm':True,'confirmed':True})
    token=r.pick_action({'operation':'manual','arm':False,'confirmed':True})['session']
    r.input(packet(token))
    command=next(p for path,p in u.calls if path.endswith('/sim_drive_input'))
    assert command['forward']==0 and command['turn']==0


def test_auto_round_owns_one_session_and_fires_once_after_real_pick():
    r,u=setup();token=r.pick_action({'operation':'auto','confirmed':True})['session']
    assert r.auto and r.snapshot()['busy']
    with pytest.raises(ValueError,match='正在执行'):r.pick_action({'operation':'auto','confirmed':True})
    with pytest.raises(ValueError,match='手动输入'):r.input(packet(token))
    u.state.update(phase='scanning',busy=False,holding=False,target={'ready':False})
    r.refresh();assert r.session==token and r.snapshot()['busy']
    assert not any(path.endswith('/pick_start') for path,_ in u.calls)
    u.state['target']['ready']=True;r.refresh()
    assert r.auto_stage=='pick'
    u.state.update(phase='success',holding=True,busy=False);r.refresh()
    assert r.auto_stage=='throw'
    u.state['throw_state']={'aim_ready':True}
    r.refresh();r.refresh();r.refresh()
    commands=[p for path,p in u.calls if path.endswith('/throw_input')]
    assert [p['trigger'] for p in commands]==[False,True,False]
    assert all(p['session']==token and p['x']==p['y']==0 and p['enabled'] for p in commands)
    u.state.update(phase='throw_done',busy=False);r.refresh()
    assert not r.auto and not r.session and not r.snapshot()['busy']
    r.pick_action({'operation':'auto','confirmed':True})
    assert r.auto

@pytest.mark.parametrize('phase',['failed','stopped'])
def test_auto_pick_failure_never_throws(phase):
    r,u=setup();r.pick_action({'operation':'auto','confirmed':True})
    u.state.update(phase=phase,busy=False);r.refresh()
    assert not r.auto
    assert not any(path.endswith('/throw_begin') for path,_ in u.calls)

def test_stop_auto_during_scan_prevents_later_actions():
    r,u=setup();token=r.pick_action({'operation':'auto','confirmed':True})['session']
    u.state.update(phase='scanning',busy=False)
    assert r.stop({'session':token})['requested']
    before=len(u.calls);r.refresh()
    assert not r.auto and not any(p for _,p in u.calls[before:])

def test_auto_deadline_stops_and_ownership_loss_does_not_touch_new_owner():
    r,u=setup();r.pick_action({'operation':'auto','confirmed':True});r.auto_started-=91
    with pytest.raises(ValueError,match='90秒'):r.refresh()
    assert not r.auto and u.state['phase']=='stopped'
    r,u=setup();r.pick_action({'operation':'auto','confirmed':True})
    u.state['control_session']='other-owner';before=len(u.calls);r.refresh()
    assert not r.auto and not any(p for _,p in u.calls[before:])
