import time
import numpy as np
import pytest
from src.touhu.perception import Frame,confirm_shaft
from src.touhu.yolo_refinement import refine_yolo_axis


def scene():
    image=np.full((360,640,3),220,np.uint8)
    depth=np.full((360,640),3.,np.float32)
    image[95:270,318:323]=20;depth[95:270,318:323]=.5
    frame=Frame(image,depth,time.time(),1)
    cfg={'K':[[400,0,320],[0,400,180],[0,0,1]],'distortion':[0]*5,
         'image_size':[640,360],'depth_scale_m':1.,'shaft_dark_threshold':100,
         'grasp_offset_m':.06,'shaft_depth_tolerance_m':.012}
    candidate={'root':[320.,120.],'mid':[307.,180.],'bbox':[310.,80.,330.,122.],'confidence':.8}
    return frame,candidate,cfg


def test_off_shaft_yolo_point_is_refined_to_observed_shaft():
    frame,c,cfg=scene();root,mid,e=refine_yolo_axis(frame,c,cfg)
    assert abs(root[0]-320)<1 and abs(mid[0]-320)<1
    assert 10<e['mid_shift_px']<15 and e['support_rows']>=21
    xyz,uv,evidence=confirm_shaft(frame,root,mid,cfg)
    assert abs(xyz[0])<.002 and abs(xyz[2]-.5)<.001
    assert abs(evidence['offset_mm']-60)<1

def test_small_detector_boundary_disagreement_still_requires_shaft_depth():
    f,c,cfg=scene();c['bbox'][3]=110. # root is 10px outside feather box
    root,mid,_=refine_yolo_axis(f,c,cfg)
    confirm_shaft(f,root,mid,cfg)
    f.depth[:]=3.
    with pytest.raises(ValueError):refine_yolo_axis(f,c,cfg)

def test_unrelated_feather_box_cannot_seed_refinement():
    f,c,cfg=scene();c['bbox'][3]=100. # root is 20px outside box
    with pytest.raises(ValueError,match='箭羽框'):refine_yolo_axis(f,c,cfg)


@pytest.mark.parametrize('fault',['depth_missing','second_shaft','occlusion','low_score','far_keypoint','broad_surface'])
def test_invalid_or_ambiguous_evidence_is_rejected(fault):
    f,c,cfg=scene()
    if fault=='depth_missing':f.depth[150:190,318:323]=np.nan
    elif fault=='second_shaft':f.bgr[125:230,327:332]=20;f.depth[125:230,327:332]=.5
    elif fault=='occlusion':f.bgr[145:165]=220
    elif fault=='low_score':c['confidence']=.1
    elif fault=='far_keypoint':c['mid'][0]=280.
    elif fault=='broad_surface':f.bgr[130:230,308:330]=20;f.depth[130:230,308:330]=.5
    with pytest.raises(ValueError):refine_yolo_axis(f,c,cfg)
