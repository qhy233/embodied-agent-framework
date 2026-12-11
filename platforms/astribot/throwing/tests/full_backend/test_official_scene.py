import threading,time
import numpy as np
import pytest
from src.touhu.official_scene import OfficialScene


def test_grasp_measurement_follows_shortened_tail_site():
    # Total tail85mm, not the previous85mm vanes plus20mm nock.
    assert np.allclose(OfficialScene.model_grasp_site(),[0,0,.55/2-.085-.06,1])


def test_grip_measurements_require_same_physics_instant():
    scene=OfficialScene.__new__(OfficialScene)
    scene.grasp_local=np.array([0,0,.13,1])
    scene.lock=threading.Lock();scene.error=None;scene.payload_pair=None
    now=time.time()
    scene.arrow={'pose':[1,0,1,0,0,0,1],'sim_stamp':10.,'received_at':now}
    scene.tool={'pose':[1,0,1.1,0,0,0,1],'sim_stamp':9.9,'received_at':now}
    scene._pair_payload()
    with pytest.raises(RuntimeError,match='同一物理时刻'):scene.payload_relative()
    scene.tool['sim_stamp']=10.;scene._pair_payload()
    assert np.allclose(scene.payload_relative(),[0,0,.03])
    # A newer arrow and an old hand must not refresh the valid pair's age.
    scene.payload_pair['received_at']=now-1
    scene.arrow['sim_stamp']=10.1;scene._pair_payload()
    with pytest.raises(RuntimeError,match='同一物理时刻'):scene.payload_relative()


def test_moved_chassis_transforms_world_point_and_rejects_stale_feedback():
    scene=OfficialScene.__new__(OfficialScene)
    scene.lock=threading.Lock()
    scene.chassis={'position':[-.1,.2,0],'sim_stamp':10.,'received_at':time.time()}
    actual=scene.world_to_chassis() @ np.array([-.1,.5,1.035,1])
    assert np.allclose(actual,[0,.3,1,1])
    scene.chassis['received_at']-=1
    with pytest.raises(RuntimeError,match='底盘位姿未更新'):scene.world_to_chassis()


def test_body_odometry_after_a_turn_is_not_treated_as_world_xy():
    scene=OfficialScene.__new__(OfficialScene);scene.lock=threading.Lock()
    scene.chassis={'position':[-.1,0,0],'received_at':time.time()}
    scene.chassis_max_yaw=.2  # A previous turn matters even after returning to zero yaw.
    with pytest.raises(RuntimeError,match='世界底盘TF'):scene.world_to_chassis()
