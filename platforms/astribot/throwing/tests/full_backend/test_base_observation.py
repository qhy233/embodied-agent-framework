import threading
from types import SimpleNamespace
import pytest
from src.touhu.base_observation import check_base_motion
from src.touhu.official_sequence import Sequence

OBS={'base':[-.16162,0,0],'base_velocity':[-.00874,-.0002,.0083]}

def test_reported_reset_spike_only_records_in_simulation():
    report={}
    check_base_motion(report,OBS,[-.1615,0,0],27.1,simulation=True)
    assert report['base_motion_warnings']['count']==1
    assert report['base_motion_policy']=='record_only_simulation'
    check_base_motion(report,{**OBS,'base':[.2,0,0]},[-.1615,0,0],28,simulation=True)
    assert report['base_motion_warnings']['count']==2


def test_hardware_check_and_invalid_feedback_are_not_disabled():
    with pytest.raises(RuntimeError,match='移动或未停稳'):
        check_base_motion({},OBS,[-.1615,0,0],0,simulation=False)
    with pytest.raises(RuntimeError,match='无效'):
        check_base_motion({}, {**OBS,'base':[float('nan'),0,0]},[0]*3,0,simulation=True)


def test_sequence_reset_and_pick_check_continue_but_cancel_still_works():
    robot=SimpleNamespace(identity=object(),observe=lambda:OBS)
    stop=threading.Event();flow=Sequence(robot,None,None,stop)
    assert flow.check() is OBS
    assert flow.report['base_motion_warnings']['count']==1
    stop.set()
    with pytest.raises(RuntimeError,match='停止'):flow.check()
