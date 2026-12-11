import json
from pathlib import Path
import sys
import types
import pytest
from src.simulation import validate_local_driver,SimulationGuard
from src.throw_runtime import ThrowRuntime
from src.capabilities import SimulationRobot
from src.throw_core import ThrowProfile
from tests.test_throw import wait_for


def driver(tmp_path,**changes):
    root=tmp_path/'123';root.mkdir()
    (root/'cmdline').write_bytes(b'python3\0astribot_simulation.py\0astribot_t1\0')
    (root/'environ').write_bytes(b'ASTRIBOT_COMMU_BACKEND=link\0ASTRIBOT_ON_SIMULATION_MODE=1\0')
    (root/'stat').write_text('123 (python3) '+' '.join(['S']+['0']*18+['456']))
    return dict(host='test-pc',pid=123,instance_id='one',**changes)


def test_only_local_t1_link_driver_accepted(tmp_path):
    m=driver(tmp_path)
    result=validate_local_driver(m,tmp_path,'test-pc')
    assert result['start_tick']=='456'
    for change in [dict(host='robot'),dict(pid=0),dict(instance_id='')]:
        with pytest.raises(ValueError):validate_local_driver({**m,**change},tmp_path,'test-pc')
    (tmp_path/'123/environ').write_bytes(b'ASTRIBOT_COMMU_BACKEND=ros\0ASTRIBOT_ON_SIMULATION_MODE=1\0')
    with pytest.raises(ValueError,match='Link'):validate_local_driver(m,tmp_path,'test-pc')
    (tmp_path/'123/cmdline').write_bytes(b'python3\0hardware_driver.py\0astribot_t1\0')
    with pytest.raises(ValueError,match='官方'):validate_local_driver(m,tmp_path,'test-pc')


def test_simulation_never_changes_hardware_calibration():
    r=ThrowRuntime('simulation');real=ThrowRuntime('real')
    assert r.config_path.name=='simulation.json'
    assert real.config_path.name=='throw.json'
    assert not real.snapshot()['hardware_calibrated']
    assert not r.snapshot()['hardware_calibrated']
    assert r.profile.yaw_sign==-1
    for runtime in [real,ThrowRuntime('mock')]:
        with pytest.raises(ValueError,match='仅仿真'):runtime.simulation_action({},prepare=False)
    with pytest.raises(ValueError):r.simulation_action({'confirmed':False},prepare=True)


def test_simulation_read_denied_prevents_sdk_construction(monkeypatch):
    calls=[]
    def denied(*args,**kwargs):raise RuntimeError('No SDK access. Please purchase SDK.')
    monkeypatch.setattr(SimulationGuard,'verify',denied)
    monkeypatch.setitem(sys.modules,'astribot_sdk',types.SimpleNamespace(Astribot=lambda **k:calls.append(k)))
    monkeypatch.delenv('ASTRIBOT_ON_SIMULATION_MODE',raising=False)
    r=ThrowRuntime('simulation')
    for prepare,payload in [(False,{}),(True,{'confirmed':True})]:
        r.simulation_action(payload,prepare)
        wait_for(lambda:not r.snapshot()['busy'])
        assert 'SDK访问被拒绝' in r.snapshot()['error']
        assert not r.snapshot()['release_command_issued']
    assert calls==[]


def test_simulation_environment_cannot_select_local_sdk(monkeypatch):
    monkeypatch.setenv('ASTRIBOT_ON_SIMULATION_MODE','1')
    r=SimulationRobot({})
    with pytest.raises(ValueError,match='env.sh'):r.connect(ThrowProfile())
    assert r.robot is None


def test_connection_check_does_not_move_and_can_be_retried(monkeypatch):
    evidence={'drivers':{},'sdk_readable':True,'measured_joints':[[1]*7,[20]]}
    monkeypatch.setattr(SimulationGuard,'verify',lambda *a,**k:evidence)
    r=ThrowRuntime('simulation')
    for _ in range(2):
        r.simulation_action({})
        wait_for(lambda:not r.snapshot()['busy'])
        assert r.snapshot()['simulation_check']=='passed'
        assert r.snapshot()['measured_joints']==[1]*7
        assert r.snapshot()['status']=='idle'
    r.close()


def test_simulation_prepare_uses_one_thread_and_measured_arrival(monkeypatch):
    import src.throw_runtime as runtime
    import threading
    owners=[]
    class Fake:
        def __init__(self,config,preparing=False):
            assert preparing
            self.config=config;self.evidence={'fake':True};self.q=config['ready_joints_rad'];self.g=20
            owners.append(threading.get_ident())
        def connect(self,p):return self.q[:],20,[-3]*7,[3]*7,[5]*7
        def write(self,q,g,dt):owners.append(threading.get_ident());self.q=q;self.g=g
        def feedback(self):return [self.q,[self.g]]
        def hold(self):pass
        def close(self):owners.append(threading.get_ident())
    monkeypatch.setattr(runtime,'SimulationRobot',Fake)
    r=ThrowRuntime('simulation');r.simulation_action({'confirmed':True},prepare=True)
    wait_for(lambda:r.snapshot()['simulation_check']=='passed')
    r.stop();wait_for(lambda:not r.snapshot()['busy'])
    assert r.snapshot()['status']=='aborted'
    assert len(set(owners))==1 and owners[0]!=threading.get_ident()
    r.close()


def test_pid_restart_invalidates_motion_guard(tmp_path,monkeypatch):
    import src.simulation as sim
    m=driver(tmp_path);proof=validate_local_driver(m,tmp_path,'test-pc')
    original=sim.validate_local_driver
    monkeypatch.setattr(sim,'validate_local_driver',lambda m:original(m,tmp_path,'test-pc'))
    g=SimulationGuard();g.identities={name:proof for name in sim.PARTS}
    import time
    g.checked_at=time.monotonic();g.check_live()
    (tmp_path/'123/stat').write_text('123 (python3) '+' '.join(['S']+['0']*18+['789']))
    with pytest.raises(ValueError,match='重启'):g.check_live()


def test_guard_rejects_mixed_drivers_and_changed_sdk(monkeypatch):
    import src.simulation as sim
    import astribot_link
    closed=[]
    meta={name:{'host':'pc','pid':123,'instance_id':'sim'} for name in sim.PARTS}
    meta['astribot_sdk_server']={'host':'rk','pid':10,'instance_id':'sdk-1'}
    class Client:
        def __init__(self,name):self.name=name;self._transport=types.SimpleNamespace(_meta=meta[name])
        def close(self):closed.append(self.name)
        def get_current_joints_position(self,names):return [[1]*7,[20]]
    monkeypatch.setattr(astribot_link,'connect',lambda name,**kw:Client(name))
    monkeypatch.setattr(sim,'validate_local_driver',lambda m:{**m,'start_tick':'1'})
    monkeypatch.setattr(sim,'read_official_state',lambda:[[1]*7,[20]])
    guard=SimulationGuard();assert guard.verify(True)['sdk_readable']
    meta['astribot_sdk_server']={**meta['astribot_sdk_server'],'instance_id':'sdk-2'}
    with pytest.raises(ValueError,match='更换'):guard.verify()
    assert closed.count('astribot_sdk_server')==2
    meta[sim.PARTS[1]]={**meta[sim.PARTS[1]],'pid':124}
    with pytest.raises(ValueError,match='同一个'):SimulationGuard().verify()


def test_simulation_preparation_completion_requires_feedback(monkeypatch):
    import src.throw_runtime as runtime
    class Fake:
        def __init__(self,config,preparing=False):self.config=config;self.evidence={};self.q=config['ready_joints_rad'];self.g=20
        def connect(self,p):return self.q[:],20,[-3]*7,[3]*7,[5]*7
        def write(self,q,g,dt):self.q=q;self.g=g
        def feedback(self):return [self.q,[self.g]]
        def hold(self):pass
        def close(self):pass
    monkeypatch.setattr(runtime,'SimulationRobot',Fake)
    r=ThrowRuntime('simulation');r.simulation_action({'confirmed':True},True)
    wait_for(lambda:not r.snapshot()['busy'],timeout=6)
    assert r.snapshot()['status']=='prepared'
    assert r.snapshot()['measured_joints']==r.config['ready_joints_rad']
    assert not r.snapshot()['release_command_issued']
    r.close()


def test_official_read_probe_does_not_acquire_or_move(monkeypatch):
    from src.simulation import read_official_state
    calls=[]
    class SDK:
        def __init__(self,**kw):
            calls.append('init')
            assert self.acquire_control()=={'granted':False}
        def acquire_control(self,*a,**kw):raise AssertionError('must not acquire control')
        def get_current_joints_position(self,names):calls.append('read');return [[0]*7,[0]]
        def shutdown(self):calls.append('shutdown')
    monkeypatch.setenv('ROBOT_TYPE','T1')
    monkeypatch.delenv('ASTRIBOT_ON_SIMULATION_MODE',raising=False)
    monkeypatch.setitem(sys.modules,'astribot_sdk',types.SimpleNamespace(Astribot=SDK))
    assert read_official_state()==[[0]*7,[0]]
    assert calls==['init','read','shutdown']


def test_official_read_probe_always_closes_on_read_failure(monkeypatch):
    from src.simulation import read_official_state
    closed=[]
    class SDK:
        def __init__(self,**kw):self.acquire_control()
        def get_current_joints_position(self,names):raise RuntimeError('read failed')
        def shutdown(self):closed.append(True)
    monkeypatch.setenv('ROBOT_TYPE','T1')
    monkeypatch.delenv('ASTRIBOT_ON_SIMULATION_MODE',raising=False)
    monkeypatch.setitem(sys.modules,'astribot_sdk',types.SimpleNamespace(Astribot=SDK))
    with pytest.raises(RuntimeError,match='read failed'):read_official_state()
    assert closed==[True]
