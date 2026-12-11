import json
import hashlib
from pathlib import Path
from types import SimpleNamespace
import pytest
from src.touhu.official_fixture import run,errors,release_evidence

ROOT=Path(__file__).parents[2]

@pytest.mark.parametrize('mode,local,identity',[('real',None,True),('mock',None,False),('sdk_simulation',object(),True),('sdk_simulation',None,None)])
def test_reference_flow_never_controls_hardware_or_local_ik(mode,local,identity):
    with pytest.raises(ValueError,match='仅允许'):
        run(SimpleNamespace(mode=mode,sim=local),SimpleNamespace(identity=identity),{})


def test_unchanged_arrow_or_sideways_drop_is_not_success():
    release=[.4,-.2,1.6,0,0,0,1]
    for final in [release,[.4,-.2,1.0,0,0,0,1],[.4,-.1,1.0,0,0,0,1]]:
        with pytest.raises(RuntimeError,match='前向离手'):
            release_evidence(release,final,final[:3],[.3,-.2,1.6,0,0,0,1])
    result=release_evidence(release,[.5,-.2,1.0,0,0,0,1],[.5,-.2,1.0],[.3,-.2,1.6,0,0,0,1])
    assert result['forward_displacement_m']==pytest.approx(.1)
    assert result['fall_m']==pytest.approx(.6)


def test_scene_or_hardware_scope_change_invalidates_fixture():
    p=json.loads((ROOT/'config/official_fixture.json').read_text())
    p['scene_sha256']=hashlib.sha256((ROOT/'sim/official/scene_kinematic.xml').read_bytes()).hexdigest()
    assert not errors(p,require_validated=False)
    p['scene_sha256']='different'
    assert any('场景已改变' in x for x in errors(p,require_validated=False))
    p['hardware_calibrated']=True
    assert any('不能用于真机' in x for x in errors(p,require_validated=False))


def test_simulation_reference_head_motion_does_not_relax_hardware_guard():
    import time
    import numpy as np
    from src.touhu.controller import PickController
    base={'base':[0,0,0],'head':[0,0],'base_velocity':[0,0,0]}
    obs={**base,'head':[0,.03]}
    robot=SimpleNamespace(observe=lambda:obs)
    for mode in ('real','sdk_simulation'):
        c=PickController(mode=mode);c.heartbeat=time.monotonic();c.fixture_profile={'localization':'official_scene_tf'}
        if mode=='real':
            with pytest.raises(RuntimeError,match='头部'):c._guard(robot,base,vision=False)
        else:assert c._guard(robot,base,vision=False)==obs
        c.shutdown()


@pytest.mark.parametrize('limit',[float('nan'),float('inf'),-.1,.02,True])
def test_invalid_simulation_slip_tolerance_is_rejected(limit):
    p=json.loads((ROOT/'config/official_fixture.json').read_text())
    p['max_payload_drift_m']=limit
    assert any('滑移容差' in x for x in errors(p,require_validated=False))
