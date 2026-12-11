import math
import threading
import time
import types
import sys
import pytest
from src.cartesian_aim import CartesianAim
from src.capabilities import MockRobot,RealRobot,PARTS
from src.throw_core import ThrowProfile
from src.throw_runtime import ThrowRuntime
from tests.test_throw import wait_for,packet

POSE=[.4,-.2,1.2,0,0,0,1]
Q=[.5,-.5,.5,1.4,0,0,0]

@pytest.mark.parametrize('x,y',[(1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1)])
def test_all_directions_and_diagonal_radius(x,y):
    a=CartesianAim(POSE,Q,0);pose=POSE[:];prev=pose[:]
    for i in range(1,701):
        pose=a.update(pose,Q,x,y,True,i*.01,.12)
        assert math.dist(pose[:3],POSE[:3])<=.15+1e-12
        assert math.dist(pose[:3],prev[:3])<=.04*.01+1e-12
        assert pose[0]==POSE[0] and pose[3:]==POSE[3:]
        prev=pose[:]
    assert math.dist(pose[:3],POSE[:3])==pytest.approx(.15)
    assert a.at_limit
    assert (pose[1]-POSE[1])*(-x)>=0 and (pose[2]-POSE[2])*y>=0
    pose=a.update(pose,Q,-x,-y,True,7.01,.12)
    assert math.dist(pose[:3],POSE[:3])<.15
    assert not a.ready


def test_disabled_stops_queued_motion_and_origin_never_moves():
    a=CartesianAim(POSE,Q,0)
    a.update(POSE,Q,1,1,True,.01,.12)
    target=a.update(POSE,Q,1,1,False,.02,.12)
    assert target==POSE and a.origin==POSE
    for i in range(3,25):a.update(POSE,Q,0,0,True,i*.01,.12)
    assert a.ready
    a.update(POSE,Q,0,1,True,.25,.12)
    assert not a.ready


@pytest.mark.parametrize('mutation,error',[
    (lambda p:p.__setitem__(1,p[1]+.151),'15cm'),
    (lambda p:p.__setitem__(0,p[0]+.011),'前后'),
    (lambda p:p.__setitem__(2,p[2]+.03),'跟随'),
    (lambda p:p.__setitem__(0,float('nan')),'finite'),
    (lambda p:p.__setitem__(6,0),'四元数'),
])
def test_bad_or_out_of_bounds_feedback_rejects(mutation,error):
    a=CartesianAim(POSE,Q,0);pose=POSE[:];mutation(pose)
    with pytest.raises(ValueError,match=error):a.update(pose,Q,0,0,True,.01,.12)


def test_moving_joints_and_slow_reads_prevent_handoff():
    a=CartesianAim(POSE,Q,0)
    for i in range(1,30):
        q=Q[:];q[3]+=.001*i
        a.update(POSE,q,0,0,True,i*.01,.12)
        assert not a.ready
    with pytest.raises(ValueError,match='周期超时'):a.update(POSE,Q,0,0,True,.4,.12)


def test_sdk_wbc_right_arm_only_and_fixed_chassis_frame():
    calls=[]
    class SDK:
        def get_current_joints_position(self,names):calls.append(('read_q',names));return [Q,[20]]
        def get_current_cartesian_pose(self,names,**kw):calls.append(('read_pose',names,kw));return [POSE]
        def set_cartesian_pose(self,*args,**kw):calls.append(('cartesian',args,kw))
        def set_joints_position(self,*args,**kw):calls.append(('joint',args,kw))
    r=RealRobot({});r.robot=SDK()
    assert r.aim_feedback()==(Q,20,POSE)
    r.write_cartesian(POSE,20,.01)
    cart=next(c for c in calls if c[0]=='cartesian')
    assert cart[1]==([PARTS[0]],[POSE])
    assert cart[2]==dict(control_way='direct',use_wbc=True,add_default_torso=False,dt=.01)
    joint=next(c for c in calls if c[0]=='joint')
    assert joint[1]==([PARTS[1]],[[20]]) and joint[2]['use_wbc'] is False
    assert next(c for c in calls if c[0]=='read_pose')[2]=={'frame':'chassis'}


def test_runtime_aim_to_throw_uses_actual_joints_and_no_mixed_writes():
    events=[]
    class Recorded(MockRobot):
        def aim_feedback(self):
            events.append(('feedback',threading.get_ident(),self.joints[:]));return super().aim_feedback()
        def write_cartesian(self,pose,grip,dt):
            events.append(('cart',threading.get_ident(),pose[:]));super().write_cartesian(pose,grip,dt)
        def write(self,q,g,dt):
            events.append(('joint',threading.get_ident(),q[:]));super().write(q,g,dt)
    r=ThrowRuntime('mock',robot_factory=Recorded)
    token=r.start(dict(arrow_present=True,confirmed=True))['session'];seq=0
    def send(x=0,y=0,trigger=False):
        nonlocal seq
        seq+=1;r.input(dict(session=token,seq=seq,x=x,y=y,enable=True,trigger=trigger,connected=True));time.sleep(.025)
    try:
        wait_for(lambda:r.snapshot()['status']=='aiming')
        origin=r.snapshot()['aim_origin_pose'][:]
        for _ in range(8):send(y=1)
        send(y=1,trigger=True)  # Moving: ignore this press, do not schedule later.
        assert r.snapshot()['status']=='aiming'
        for _ in range(9):send()
        assert r.snapshot()['aim_ready']
        actual=r.snapshot()['measured_joints'][:]
        assert actual[0]>Q[0] and r.snapshot()['aim_origin_pose']==origin
        send(trigger=True)
        while r.snapshot()['busy']:send()
        assert r.snapshot()['status']=='done'
        joints=[e for e in events if e[0]=='joint']
        assert joints[0][2]==pytest.approx(actual)
        assert joints[-1][2][0]==pytest.approx(actual[0])
        assert joints[-1][2][3]==pytest.approx(actual[3]-math.radians(75))
        first=next(i for i,e in enumerate(events) if e[0]=='joint')
        assert not any(e[0]=='cart' for e in events[first:])
        assert len({e[1] for e in events})==1
    finally:r.close()


def test_real_rejects_keyboard_even_with_valid_input_shape():
    r=ThrowRuntime('real')
    with pytest.raises(ValueError,match='遥控器'):r.input(dict(input_source='keyboard',x=0,y=0))
    r.close()


def test_runtime_outside_radius_never_fires_and_holds():
    flags=[]
    class Bad(MockRobot):
        n=0
        def aim_feedback(self):
            q,g,p=super().aim_feedback();self.n+=1
            if self.n>1:p[2]+=.151
            return q,g,p
        def write_cartesian(self,*args):raise AssertionError('out-of-bounds must not write')
        def hold(self):flags.append('hold')
    r=ThrowRuntime('mock',robot_factory=Bad)
    try:
        r.start(dict(arrow_present=True,confirmed=True));wait_for(lambda:not r.snapshot()['busy'])
        assert '15cm' in r.snapshot()['error'] and not r.snapshot()['release_command_issued']
        assert flags==['hold']
    finally:r.close()


def test_embedded_same_feedback_handoff_and_post_release_arrow_loss():
    from src.embedded_throw import EmbeddedThrowSession
    p=ThrowProfile(aim_mode='cartesian',elbow_delta=-math.radians(75),swing_curve='trapezoid',release_position=0)
    q=Q[:];q[3]=1.6814535479687922  # Pickup's 90-degree ready, not the 45-degree fixture.
    s=EmbeddedThrowSession(p,q,100,[-3]*7,[3]*7,[5]*7,0,pose=POSE)
    for i in range(1,31):
        now=i*.01;s.feed(0,0,True,False,True,now);s.set_arrow(True,now)
        c=s.step(now,joints=q,pose=POSE)
        assert c['kind']=='cartesian' and c['gripper']==100
    assert s.snapshot()['aim_ready']
    s.feed(0,0,True,True,True,.31);c=s.step(.31,joints=q,pose=POSE)
    assert c['kind']=='joint' and c['joints']==q
    for i in range(32,96):
        now=i*.01;s.feed(0,0,True,False,True,now);s.set_arrow(not s.core.released,now)
        c=s.step(now,joints=q,pose=POSE)
    assert s.core.status=='done' and s.core.gripper==0
    assert s.core.q[3]==pytest.approx(q[3]-math.radians(75))


def test_embedded_missing_arrow_and_expired_evidence_stop_before_release():
    from src.embedded_throw import EmbeddedThrowSession
    for loss in [True,False]:
        s=EmbeddedThrowSession(ThrowProfile(aim_mode='cartesian'),Q,100,[-3]*7,[3]*7,[5]*7,0,pose=POSE)
        for i in range(1,55):
            now=i*.01;s.feed(0,0,True,False,True,now)
            if loss:s.set_arrow(False,now)
            result=s.step(now,joints=Q,pose=POSE)
        assert result is None and s.core.status=='aborted'
        assert s.core.gripper==100 and not s.core.released


def test_embedded_files_import_as_vendored_package(tmp_path):
    import shutil,subprocess
    from pathlib import Path
    target=tmp_path/'vendored_throw';target.mkdir();(target/'__init__.py').touch()
    for name in ['embedded_throw.py','cartesian_aim.py','throw_core.py']:
        shutil.copy(Path(__file__).parents[1]/'src'/name,target/name)
    subprocess.run([sys.executable,'-c','from vendored_throw.embedded_throw import EmbeddedThrowSession'],cwd=tmp_path,check=True)
