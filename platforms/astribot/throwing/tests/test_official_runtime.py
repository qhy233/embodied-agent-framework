import pytest
from src.official_runtime import OfficialRuntime
from tests.test_shared_simulation import Upstream

class OfficialUpstream(Upstream):
 def __init__(self):
  super().__init__();self.state.update(mode='sdk_simulation',motion_backend='official_sdk_wbc',phase='idle',holding=False,official_blockers=[])
 def __call__(self,path,payload=None):
  if path=='/api/actions':return {'actions':[{'id':n} for n in ('sdk_round','sdk_check','sdk_pick','sdk_pick_reset','pick_heartbeat','pick_stop')]}
  if path.endswith(('/sdk_round','/sdk_check','/sdk_pick','/sdk_pick_reset')):self.state.update(busy=True,phase='sdk_scanning',control_session=payload['session'])
  return super().__call__(path,payload)

def test_official_round_no_reset_or_synthetic_keyboard():
 u=OfficialUpstream();r=OfficialRuntime(transport=u,start_poll=False);r.refresh()
 token=r.pick_action({'operation':'auto','confirmed':True})['session'];r.refresh()
 assert any(path.endswith('/sdk_round') for path,_ in u.calls)
 assert any(path.endswith('/pick_heartbeat') for path,_ in u.calls)
 assert not any(path.endswith(('/sim_restart','/throw_input','/sim_drive_input')) for path,_ in u.calls)
 assert r.stop({'session':token})['requested']

def test_wrong_backend_and_calibration_block_writes():
 u=Upstream();r=OfficialRuntime(transport=u,start_poll=False)
 with pytest.raises(ValueError,match='拒绝回退'):r.refresh()
 assert not any(p for _,p in u.calls)
 u=OfficialUpstream();u.state['official_blockers']=['待标定'];r=OfficialRuntime(transport=u,start_poll=False)
 with pytest.raises(ValueError,match='待标定'):r.pick_action({'operation':'auto','confirmed':True})
 assert not any(p for _,p in u.calls)

def test_check_can_run_when_calibration_locked_but_never_round():
 u=OfficialUpstream();u.state['official_blockers']=['待标定'];r=OfficialRuntime(transport=u,start_poll=False)
 r.pick_action({'operation':'check'});r.refresh()
 assert any(path.endswith('/sdk_check') for path,_ in u.calls)
 assert not any(path.endswith('/sdk_round') for path,_ in u.calls)
 u.state.update(busy=False,phase='sdk_ready',sdk_connection={'readable':True});r.refresh()
 assert not r.auto and r.snapshot()['official_readable']
 assert not r.snapshot()['shared_auto_available']

def test_independent_official_pick_with_throw_locked():
 u=OfficialUpstream();u.state.update(official_blockers=['投掷未验证'],official_pick_blockers=[],official_vision={'ready':True})
 r=OfficialRuntime(transport=u,start_poll=False);r.refresh()
 assert r.snapshot()['official_pick_available'] and not r.snapshot()['shared_auto_available']
 r.pick_action({'operation':'pick','confirmed':True});r.refresh()
 assert any(path.endswith('/sdk_pick') for path,_ in u.calls)
 assert any(path.endswith('/pick_heartbeat') for path,_ in u.calls)
 assert not any(path.endswith('/sdk_round') for path,_ in u.calls)

def test_pick_rejects_stale_vision_and_reset_is_explicit():
 u=OfficialUpstream();u.state.update(official_pick_blockers=[],official_vision={'ready':False})
 r=OfficialRuntime(transport=u,start_poll=False)
 with pytest.raises(ValueError,match='YOLO'):r.pick_action({'operation':'pick','confirmed':True})
 with pytest.raises(ValueError,match='确认'):r.pick_action({'operation':'pick_reset'})
 r.pick_action({'operation':'pick_reset','confirmed':True})
 assert any(path.endswith('/sdk_pick_reset') for path,_ in u.calls)

def test_ready_bridge_is_independent_of_full_throw_lock():
 u=OfficialUpstream();base=u.__call__
 def transport(path,payload=None):
  if path=='/api/actions':return {'actions':[{'id':n} for n in ('sdk_pick_ready','pick_heartbeat','pick_stop')]}
  if path.endswith('/sdk_pick_ready'):u.state.update(busy=True,phase='raising_ready',control_session=payload['session'])
  return base(path,payload)
 u.state.update(official_blockers=['投掷未验证'],official_pick_blockers=[],official_ready_blockers=[],official_vision={'ready':True})
 r=OfficialRuntime(transport=transport,start_poll=False);r.refresh()
 assert r.snapshot()['official_ready_available']
 r.pick_action({'operation':'pick_ready','confirmed':True});r.refresh()
 assert any(path.endswith('/sdk_pick_ready') for path,_ in u.calls)
 assert any(path.endswith('/pick_heartbeat') for path,_ in u.calls)
 u.state.update(busy=False,phase='ready45',official_pick_result={'ready_passed':True,'pick_passed':True})
 assert r.refresh()['phase']=='ready45'
 assert r.snapshot()['status']=='ready45'

def test_official_keyboard_session_routes_only_to_sdk():
 u=OfficialUpstream();base=u.__call__
 def transport(path,payload=None):
  if path=='/api/actions':return {'actions':[{'id':n} for n in ('sdk_teleop_begin','sdk_teleop_input','pick_stop')]}
  if path.endswith('/sdk_teleop_begin'):u.state.update(busy=True,phase='sdk_teleop',control_session=payload['session'])
  return base(path,payload)
 u.state.update(official_teleop_available=True)
 r=OfficialRuntime(transport=transport,start_poll=False)
 token=r.pick_action({'operation':'teleop'})['session'];r.refresh()
 assert r.snapshot()['status']=='interactive'
 with pytest.raises(ValueError,match='会话'):r.input({'session':'wrong'})
 p={'session':token,'seq':1,'forward':1,'turn':0,'lateral':0,'input_source':'keyboard'}
 assert r.input(p)['success']
 assert any(path.endswith('/sdk_teleop_input') and data==p for path,data in u.calls)
 u.state.update(busy=False,phase='ready45')
 assert r.input(p)['ended']
 assert r.input(p)['ended']
 assert not any(path.endswith(('/sim_drive_input','/throw_input')) for path,_ in u.calls)


def test_keyboard_never_enables_real_robot():
 u=OfficialUpstream();u.state.update(mode='real',official_teleop_available=True)
 r=OfficialRuntime(target='real',transport=u,start_poll=False)
 with pytest.raises(ValueError,match='仿真'):r.pick_action({'operation':'teleop'})
 assert not any(p for _,p in u.calls)


def test_throw_handoff_ends_old_keyboard_and_keeps_new_heartbeat():
 u=OfficialUpstream();base=u.__call__
 def transport(path,payload=None):
  if path=='/api/actions':return {'actions':[{'id':n} for n in ('sdk_throw_commit','pick_heartbeat','pick_stop')]}
  if path.endswith('/sdk_throw_commit'):u.state.update(busy=True,phase='throw_test',control_session=payload['session'],official_throw_gate={'ready':False,'locked':True})
  return base(path,payload)
 u.state.update(phase='ready45',holding=True,official_throw_gate={'ready':True,'locked':False})
 r=OfficialRuntime(transport=transport,start_poll=False);r.session='old-keyboard';r.kind='teleop'
 token=r.pick_action({'operation':'throw','confirmed':True})['session'];r.refresh()
 assert r.auto and r.auto_stage=='throw' and r.snapshot()['status']=='swing'
 assert r.input({'session':'old-keyboard','forward':1})['ended']
 assert r.session==token
 assert any(path.endswith('/pick_heartbeat') and p['session']==token for path,p in u.calls)
 assert not any(path.endswith('/sdk_teleop_input') for path,p in u.calls)
 with pytest.raises(ValueError):r.pick_action({'operation':'throw','confirmed':True})
 assert r.stop({'session':token})['requested']


def test_throw_button_requires_still_feedback():
 u=OfficialUpstream();r=OfficialRuntime(transport=u,start_poll=False)
 with pytest.raises(ValueError,match='停稳'):r.pick_action({'operation':'throw','confirmed':True})
 assert not any(p for _,p in u.calls)
