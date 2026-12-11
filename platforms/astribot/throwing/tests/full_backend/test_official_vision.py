import threading,time
import numpy as np
import pytest
from src.touhu.official_vision import OfficialYoloVision


def scanner(state):
    v=OfficialYoloVision.__new__(OfficialYoloVision)
    v.lock=threading.Lock();v.state=state;v.preview='overlay'
    return v

def test_no_detection_or_stale_result_never_provides_a_grasp_point():
    v=scanner({'ready':False,'message':'YOLO未识别到箭羽','frame_stamp':time.time(),'target':None})
    with pytest.raises(RuntimeError,match='YOLO未识别'):v.grasp_target()
    v.state.update(ready=True,target={'xyz':[.4,-.2,1.1]},frame_stamp=time.time()-2)
    state,preview=v.snapshot()
    assert not state['ready'] and state['target'] is None and not preview
    with pytest.raises(RuntimeError,match='过期'):v.grasp_target()

def test_only_current_detected_point_is_consumed():
    v=scanner({'ready':True,'message':'YOLO抓点已稳定','frame_stamp':time.time(),'target':{'xyz':[.42,-.21,1.11]}})
    assert np.allclose(v.grasp_target(),[.42,-.21,1.11])
    v.state['target']['xyz']=[.43,-.20,1.12]
    assert np.allclose(v.grasp_target(),[.43,-.20,1.12])


def test_latched_simulation_target_does_not_expire_but_reset_invalidates_it():
    target={'xyz':[.42,-.21,1.11],'stamp':time.time()-60,'ready':True}
    v=scanner({'ready':True,'latched':True,'message':'抓点已锁定，可以取箭',
               'frame_stamp':time.time()-60,'target':target})
    v.target=target;v.generation=0
    assert np.allclose(v.grasp_target(),target['xyz'])
    assert v.snapshot()[1]=='overlay'
    v.invalidate()
    state,preview=v.snapshot()
    assert not state['ready'] and state['target'] is None and not preview
    assert v.generation==1  # An already-running inference must not relatch this epoch.
    with pytest.raises(RuntimeError):v.grasp_target()
