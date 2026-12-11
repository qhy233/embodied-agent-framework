import numpy as np
import pytest
from src.touhu.official_sequence import grasp_target_pose
from src.touhu.perception import pose_matrix


def test_outward_shift_retracts_tool_without_moving_detected_point():
    point=np.array([.45,-.22,1.18]);quat=[0,0,np.sqrt(.5),np.sqrt(.5)]
    old,_=grasp_target_pose(point,quat,0)
    new,local=grasp_target_pose(point,quat,.010)
    np.testing.assert_allclose(new[:3]-old[:3],[-.010,0,0],atol=1e-12)
    np.testing.assert_allclose(pose_matrix(new)@np.r_[local,1],np.r_[point,1])
    np.testing.assert_array_equal(new[3:],quat)


@pytest.mark.parametrize('shift',[-.001,.016,float('nan'),float('inf')])
def test_shift_rejects_unsupported_pad_positions(shift):
    with pytest.raises(ValueError,match='0到15毫米'):
        grasp_target_pose([.45,-.22,1.18],[0,0,0,1],shift)
