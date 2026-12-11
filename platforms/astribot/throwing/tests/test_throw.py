import builtins
import json
import math
import threading
import time
from dataclasses import replace
from pathlib import Path
import pytest
from src.throw_core import ThrowController,ThrowProfile,swing_peak_factor,swing_progress
from src.throw_runtime import ThrowRuntime
from src.capabilities import MockRobot


def core(p=None):
    p=p or ThrowProfile()
    r=MockRobot();q,g,lo,hi,v=r.connect(p)
    return ThrowController(p,q,g,lo,hi,v,0)


def frame(c,t,x=0,y=0,trigger=False,enable=True,connected=True):
    c.feed(x,y,enable,trigger,connected,t)
    return c.tick(t)


def test_relative_shoulder_aim_survives_throw_and_other_joints_hold():
    c=core();original=c.q[:]
    for i in range(1,31):frame(c,i*.01,x=.8,y=.7)
    aimed=c.q[:];assert aimed[0]>original[0] and aimed[1]>original[1]
    frame(c,.31,trigger=True)
    for i in range(32,120):frame(c,i*.01,trigger=True)
    assert c.status=='done'
    assert c.q[0:3]==aimed[0:3]
    assert c.q[4:]==aimed[4:]
    assert c.q[3]==pytest.approx(aimed[3]-1.0)
    assert .220-1e-9<=c.release_elapsed_s<.231
    assert c.gripper==100


def test_release_clock_is_from_swing_not_windup():
    c=core(replace(ThrowProfile(),windup_delta=.1,windup_s=.5,settle_s=.1,swing_s=.4))
    frame(c,.01);frame(c,.02,trigger=True)
    assert c.status=='windup'
    for i in range(3,63):
        frame(c,i*.01);assert not c.released
    for i in range(63,151):frame(c,i*.01)
    assert c.status=='done' and .220-1e-9<=c.release_elapsed_s<.231


@pytest.mark.parametrize('reason',['stop','no_arrow','timeout','disconnect','stall','disable'])
def test_abort_before_release_never_opens_gripper(reason):
    c=core();frame(c,.01);frame(c,.02,trigger=True)
    for i in range(3,5):frame(c,i*.01)
    if reason=='stop':c.abort('operator_stop')
    elif reason=='no_arrow':c.set_arrow(False,.05)
    elif reason=='timeout':c.last_input=-1
    elif reason=='disconnect':c.feed(0,0,True,False,False,.05)
    elif reason=='disable':c.feed(0,0,False,False,True,.05)
    c.tick(.3 if reason=='stall' else .05)
    assert c.status=='aborted'
    expected={'stop':'operator_stop','no_arrow':'no_arrow','timeout':'input_timeout','disconnect':'controller_disconnected','stall':'control_deadline_missed','disable':'enable_released'}
    assert c.reason==expected[reason]
    assert not c.released and c.gripper==20
    assert c.tick(10) is None


def test_held_fire_on_entry_requires_release_then_new_edge():
    c=core();frame(c,.01,trigger=True);frame(c,.02,trigger=True)
    assert c.status=='aiming'
    frame(c,.03,trigger=False);frame(c,.04,trigger=True)
    assert c.status=='swing'


def test_fire_without_enable_does_not_latch_for_later():
    c=core();frame(c,.01);frame(c,.02,trigger=True,enable=False)
    frame(c,.03,trigger=True,enable=True)
    assert c.status=='aiming'


def test_deadzone_and_clamp():
    c=core();original=c.q[:]
    for i in range(1,101):frame(c,i*.01,x=.1,y=.1)
    assert c.q==original
    for i in range(101,401):frame(c,i*.01,x=1,y=1)
    assert c.q[0]==pytest.approx(original[0]+.25)
    assert c.q[1]==pytest.approx(original[1]+.25)


def test_invalid_trajectory_rejected_before_release():
    c=core(replace(ThrowProfile(),elbow_delta=1.5))
    frame(c,.01)
    with pytest.raises(ValueError,match='limits'):frame(c,.02,trigger=True)
    assert not c.released
    c=core(replace(ThrowProfile(),elbow_delta=-1.0,swing_s=.2,release_delay_s=.1))
    frame(c,.01)
    with pytest.raises(ValueError,match='velocity'):frame(c,.02,trigger=True)


@pytest.mark.parametrize('kwargs',[{'release_delay_s':.5},{'release_delay_s':-1},{'elbow_delta':math.nan},{'yaw_joint':0},{'pitch_joint':True},{'swing_s':math.inf},{'rate_hz':0}])
def test_invalid_profile(kwargs):
    with pytest.raises(ValueError):ThrowProfile(**kwargs)


def test_arrow_confirmation_expires_and_expected_release_is_not_drop():
    c=core(replace(ThrowProfile(),arrow_ttl_s=.2))
    for i in range(1,23):frame(c,i*.01)
    assert c.status=='aborted' and not c.released
    c=core();frame(c,.01);frame(c,.02,trigger=True)
    for i in range(3,32):frame(c,i*.01)
    c.set_arrow(False,.32)
    assert c.released and c.status in {'swing','final_hold','done'}


def wait_for(f,timeout=2):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if f():return
        time.sleep(.005)
    raise AssertionError('wait timed out')


def packet(session,seq=0,**extra):
    return dict(session=session,seq=seq,x=0,y=0,enable=True,trigger=False,connected=True,**extra)


def test_runtime_mock_no_sdk_and_single_worker(monkeypatch):
    original=builtins.__import__
    def guarded(name,*a,**k):
        assert not name.startswith('astribot_sdk'),'mock imported real SDK'
        return original(name,*a,**k)
    monkeypatch.setattr(builtins,'__import__',guarded)
    ids=[]
    class Traced(MockRobot):
        def __init__(self):super().__init__();ids.append(threading.get_ident())
        def write(self,*a,**kw):ids.append(threading.get_ident());super().write(*a,**kw)
        def close(self):ids.append(threading.get_ident());super().close()
    r=ThrowRuntime('mock',robot_factory=Traced)
    try:
        token=r.start(dict(arrow_present=True,confirmed=True))['session']
        r.input(packet(token))
        with pytest.raises(ValueError):r.start(dict(arrow_present=True,confirmed=True))
        with pytest.raises(ValueError):r.input(packet(token))
        with pytest.raises(ValueError):r.input(packet('wrong',seq=1))
        wait_for(lambda: r.snapshot()['status']=='aiming')
        r.arrow_status(dict(session=token,present=False))
        wait_for(lambda:not r.snapshot()['busy'])
        assert r.snapshot()['status']=='aborted'
        assert not r.snapshot()['release_command_issued']
        assert len(set(ids))==1 and ids[0]!=threading.get_ident()
        assert r.input(packet(token,seq=2))['ended'] is True
        assert r.snapshot()['status']=='aborted'
    finally:r.close()


def test_real_uncalibrated_rejected_without_sdk():
    r=ThrowRuntime('real')
    with pytest.raises(ValueError,match='标定'):r.start(dict(arrow_present=True,confirmed=True))
    assert r.worker is None
    r.close()


def test_start_missing_arrow_and_strict_payload():
    r=ThrowRuntime('mock')
    for payload in [dict(arrow_present=False,confirmed=True),dict(arrow_present='true',confirmed=True),dict(arrow_present=True,confirmed=False)]:
        with pytest.raises(ValueError):r.start(payload)
    r.close()


def test_pick_evidence_missing_stops_even_with_fresh_controller():
    r=ThrowRuntime('mock')
    try:
        token=r.start(dict(arrow_present=True,confirmed=True,arrow_source='pick_module'))['session']
        for i in range(15):
            if not r.snapshot()['busy']:break
            r.input(packet(token,seq=i));time.sleep(.05)
        wait_for(lambda:not r.snapshot()['busy'])
        assert r.snapshot()['reason']=='arrow_evidence_timeout'
        assert not r.snapshot()['release_command_issued']
    finally:r.close()


def test_write_failure_reports_error_and_cleans_up():
    flags=[]
    class Failing(MockRobot):
        def write(self,*args,**kwargs):raise RuntimeError('lease lost')
        def write_cartesian(self,*args,**kwargs):raise RuntimeError('lease lost')
        def hold(self):flags.append('hold')
        def close(self):flags.append('close')
    r=ThrowRuntime('mock',robot_factory=Failing)
    try:
        r.start(dict(arrow_present=True,confirmed=True))
        wait_for(lambda:not r.snapshot()['busy'])
        assert r.snapshot()['error']=='lease lost'
        assert flags==['hold','close']
    finally:r.close()


def test_real_adapter_scopes_constructor_lease_and_all_commands(monkeypatch):
    import sys
    import types
    from src.capabilities import RealRobot,PARTS
    calls=[]
    class SDK:
        def __init__(self,**kwargs):self.acquire_control()
        def acquire_control(self,**kwargs):calls.append(('acquire',kwargs));return {'granted':True,'lease_id':'test'}
        def get_current_joints_position(self,names):return [[.5,-.5,.5,1.4,0,0,0],[20]]
        def get_joints_position_limit(self,names):return ([[-3]*7,[0]],[[3]*7,[100]])
        def get_joints_velocity_limit(self,names):return [[5]*7]
        def set_joints_position(self,names,positions,**kwargs):calls.append(('write',(names,positions,kwargs)))
        def release_control(self,objects):calls.append(('release',objects));return True
        def shutdown(self):calls.append(('shutdown',None))
    monkeypatch.setitem(sys.modules,'astribot_sdk',types.SimpleNamespace(Astribot=SDK))
    monkeypatch.setenv('ROBOT_TYPE','T1')
    r=RealRobot({'start_envelope_rad':[[-2,2]]*7})
    q,g,*_=r.connect(ThrowProfile())
    r.write(q,100,.01);r.hold();r.close()
    assert len([c for c in calls if c[0]=='acquire'])==2
    for kind,value in calls:
        if kind=='acquire':assert value['objects']==PARTS and value['priority']==2
        if kind=='write':
            assert value[0]==PARTS
            assert value[2]['use_wbc'] is False and value[2]['add_default_torso'] is False


def test_calibrated_flag_alone_is_insufficient(tmp_path):
    d=json.loads((Path(__file__).parents[1]/'config/throw.json').read_text())
    d['hardware_calibrated']=True
    p=tmp_path/'throw.json';p.write_text(json.dumps(d))
    r=ThrowRuntime('real',p)
    with pytest.raises(ValueError,match='起投姿态范围'):r.start(dict(arrow_present=True,confirmed=True))
    assert r.worker is None
    r.close()


@pytest.mark.parametrize('base_time',[0.,.1,12.5,10000.3])
def test_220_ms_release_deadline_with_float_roundoff(base_time):
    c=core()
    c.last_tick=c.last_input=c.arrow_at=base_time
    frame(c,base_time)
    fire=base_time+.01
    frame(c,fire,trigger=True)
    for k in range(1,22):
        frame(c,fire+k*.01)
        assert not c.released
    frame(c,fire+.220)
    assert c.released
    assert c.release_elapsed_s==pytest.approx(.220,abs=1e-9)


def test_selected_faster_profile_respects_t1_velocity_and_preserves_lock():
    root=Path(__file__).parents[1]
    for name in ['throw.json','simulation.json','pick_scene_test.json']:
        config=json.loads((root/'config'/name).read_text())
        p=ThrowProfile(**config['profile'])
        assert p.elbow_delta==pytest.approx(-math.radians(75))
        assert (p.swing_s,p.release_delay_s,p.swing_curve)==(.3,.220,'trapezoid')
        assert swing_peak_factor(p.swing_curve)*abs(p.elbow_delta)/p.swing_s<=5.
        assert config['hardware_calibrated'] is False


def test_folded_ready_pose_matches_simulation_and_keeps_elbow_travel():
    root=Path(__file__).parents[1]
    local=json.loads((root/'config/pick_scene_test.json').read_text())
    pose=json.loads((root/local['prepare_pose']).read_text())
    sdk=json.loads((root/'config/simulation.json').read_text())
    q=pose['joint_positions_rad']
    assert sdk['ready_joints_rad']==q
    assert pose['target_internal_angle_deg']==45
    assert q[3]==pytest.approx(2.4668517113662407)
    lo,hi=sdk['start_envelope_rad'][3]
    assert -.052 <= lo+sdk['profile']['elbow_delta'] < lo < q[3] < hi <= 2.574
    assert local['physics']['arrow_fixture_frame']=='tool'
    assert pose['hardware_calibrated'] is False


def test_75_degree_swing_endpoints_release_and_sampled_velocity():
    p=ThrowProfile(**json.loads((Path(__file__).parents[1]/'config/simulation.json').read_text())['profile'])
    c=core(p);frame(c,.01);start=c.q[:];frame(c,.02,trigger=True)
    last=c.q[3]
    for k in range(1,32):
        frame(c,.02+k*.01)
        assert abs(c.q[3]-last)/.01<=5.+1e-9
        assert c.q[3]<=last+1e-9
        assert c.released == (k>=22)
        last=c.q[3]
    assert start[3]-c.q[3]==pytest.approx(math.radians(75))
    assert c.q[:3]==start[:3] and c.q[4:]==start[4:]
    assert c.release_elapsed_s==pytest.approx(.22)
    # The old curve genuinely exceeds the same limit; guard must remain active.
    c=core(replace(p,swing_curve='smoothstep'));frame(c,.01)
    with pytest.raises(ValueError,match='velocity'):frame(c,.02,trigger=True)


def test_trapezoid_position_and_velocity_continuity():
    h=1e-7
    assert swing_progress(-1,'trapezoid')==0
    assert swing_progress(2,'trapezoid')==1
    for t in [0.,.1,.9,1.]:
        left=(swing_progress(t,'trapezoid')-swing_progress(t-h,'trapezoid'))/h
        right=(swing_progress(t+h,'trapezoid')-swing_progress(t,'trapezoid'))/h
        assert left==pytest.approx(right,abs=2e-6)
    with pytest.raises(ValueError,match='curve'):ThrowProfile(swing_curve='unknown')
