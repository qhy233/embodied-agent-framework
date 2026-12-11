import pytest
from src.touhu.sdk_identity import compare_joint_feedback, validate_local_driver


def test_stale_sdk_snapshot_cannot_authorize_simulation_motion():
    with pytest.raises(ValueError, match='状态不一致'):
        compare_joint_feedback([-.32,-.48,1.50,1.69,.50,-.11,-.15], [0]*7)
    assert compare_joint_feedback([.001]*7, [0]*7) == pytest.approx(.001)


@pytest.mark.parametrize('bad', [[0]*6, [float('nan')]*7, [float('inf')]*7])
def test_invalid_driver_feedback_fails_closed(bad):
    with pytest.raises(ValueError, match='无效'):
        compare_joint_feedback([0]*7, bad)


def test_missing_discovery_is_not_reported_as_remote_hardware():
    with pytest.raises(ValueError, match='未发现官方仿真驱动'):
        validate_local_driver({'methods': [], 'topics': []})


def test_repeated_identity_reads_do_not_disconnect_active_sdk(monkeypatch):
    import sys
    from types import SimpleNamespace
    from src.touhu.sdk_identity import SimulationGuard
    closed=[];connected=[];refreshed=[]
    transport=SimpleNamespace(_meta={'host':'rk','pid':42,'instance_id':'first'})
    transport._fetch_meta=lambda:refreshed.append(True)
    client=SimpleNamespace(_transport=transport,close=lambda:closed.append(True))
    def connect(name,**kwargs):connected.append(name);return client
    monkeypatch.setitem(sys.modules,'astribot_link',SimpleNamespace(connect=connect))
    guard=SimulationGuard()
    assert guard.service_metadata('astribot_sdk_server')['instance_id']=='first'
    transport._meta={'host':'rk','pid':43,'instance_id':'restarted'}
    assert guard.service_metadata('astribot_sdk_server')['instance_id']=='restarted'
    assert len(connected)==1 and len(refreshed)==1 and not closed
    guard.close()
    assert closed==[True]
