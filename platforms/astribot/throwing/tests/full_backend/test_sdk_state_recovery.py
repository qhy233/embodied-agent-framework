import threading
import pytest
from src.touhu.hardware import Robot


def robot():
    r=object.__new__(Robot)
    r.owner_thread=threading.get_ident()
    r.identity=None
    return r


def test_incomplete_frame_retries_and_returns_new_complete_observation():
    r=robot();calls=[]
    def read():
        calls.append(True)
        if len(calls)==1:raise KeyError('cur_cart')
        return {'right_pose':[1,2,3,0,0,0,1]}
    r._observe_once=read
    assert r.observe()['right_pose'][:3]==[1,2,3]
    assert len(calls)==2 and r.state_read_retries==1


def test_persistent_missing_state_stops_with_readable_error(monkeypatch):
    r=robot();clock=[0.]
    monkeypatch.setattr('src.touhu.hardware.time.monotonic',lambda:clock[0])
    monkeypatch.setattr('src.touhu.hardware.time.sleep',lambda dt:clock.__setitem__(0,clock[0]+dt))
    def read():raise KeyError('cur_cart')
    r._observe_once=read
    with pytest.raises(RuntimeError,match='150毫秒缺少 cur_cart'):r.observe()
    assert .15<=clock[0]<.16


def test_unrelated_errors_are_not_hidden_or_retried():
    r=robot()
    def read():raise KeyError('programming_error')
    r._observe_once=read
    with pytest.raises(KeyError,match='programming_error'):r.observe()
    assert not hasattr(r,'state_read_retries')
