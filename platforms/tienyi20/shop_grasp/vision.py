"""Live product observation with stationary-bracket TF; never sends robot motion."""
from datetime import datetime
import json
from pathlib import Path
import uuid

import cv2

from capture_cup_rgbd import capture_pair, save_pair
from product_detector import ProductDetector
from water_vision import calibration_for, read_aligned_depth, read_rgb

from .camera_geometry import camera_result_to_base, check_capture_stationary


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def capture_product_input(robot, settings):
    """Reuse water's stationary TF bracket; camera and TF clocks differ on this robot."""
    detector_config = json.loads(Path(settings['product_detector_config']).read_text(encoding='utf-8'))
    camera = robot.arm
    calibration = calibration_for(camera)
    topics = detector_config['capture'][camera]
    before = robot.matrix_sample(settings['base_frame'],calibration['mount_frame'])
    rgb, depth = capture_pair(**topics)
    if rgb.header.frame_id != calibration['camera_frame']:
        raise ValueError('采集图像 frame 与所选腕部标定不一致')
    after = robot.matrix_sample(settings['base_frame'],calibration['mount_frame'],newer_than=before['stamp_ns'])
    stationary = check_capture_stationary(before['matrix'],after['matrix'],settings)
    run = Path(settings['observations_directory'])/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid.uuid4().hex[:8])
    run.mkdir(parents=True)
    metadata = save_pair(rgb, depth, run/'input', topics['rgb_topic'], topics['depth_topic'])
    sample = {'task':'capture', 'arm':camera, 'base_frame':settings['base_frame'],
              'sample_dir':str(run), 'capture':metadata, 'calibration':calibration,
              'base_mount_at_capture':after['matrix'],
              'tf_pairing_mode':'stationary_bracket', 'tf_before':before,'tf_after':after,
              'capture_stationary':stationary,
              'rgb_minus_tf_stamp_seconds':metadata['rgb_stamp_ns']/1e9-after['stamp_ns']/1e9,
              'robot_motion_sent':False, 'gripper_command_sent':False}
    write_json(run/'capture.json',sample)
    return sample


def observe_product(robot, settings, product_id, *, target_side=None):
    """Capture once and call the existing detector, retaining its statuses/errors."""
    with ProductDetector(settings['product_detector_config']) as detector:
        if type(product_id) is not int or product_id not in [p['product_id'] for p in detector.list_products()]:
            raise ValueError('未知商品序号；请使用 ProductDetector.list_products() 中的整数 ID')
        sample = capture_product_input(robot,settings)
        run = Path(sample['sample_dir'])
        image = read_rgb(run/'input/rgb.png')
        depth = read_aligned_depth(run/'input/depth.png','mm')
        try:
            selection = {'target_side': target_side} if target_side is not None else {}
            result = detector.detect(product_id,image,depth_m=depth,camera=robot.arm,**selection)
        except Exception as error:
            write_json(run/'failure.json',{'stage':'product_detection','error_type':type(error).__name__,
                                          'error':str(error),'robot_motion_sent':False,
                                          'gripper_command_sent':False})
            if isinstance(error,json.JSONDecodeError):
                write_json(run/'model_parse_error.json',{'raw_text':error.doc,'position':error.pos,
                                                         'line':error.lineno,'column':error.colno})
            raise
        finally:
            write_json(run/'model_replies.json',detector.last_model_replies)
            write_json(run/'model_responses.json',detector.last_model_responses)
    result = {**result, 'capture':sample['capture'], 'sample_dir':str(run),
              'tf_pairing_mode':sample['tf_pairing_mode'], 'capture_stationary':sample['capture_stationary'],
              'rgb_minus_tf_stamp_seconds':sample['rgb_minus_tf_stamp_seconds'],
              'robot_motion_sent':False, 'gripper_command_sent':False}
    write_json(run/'detector_result.json',result)
    if result['status']=='ok':
        result = camera_result_to_base(result, base_mount_at_capture=sample['base_mount_at_capture'],
                                       calibration=sample['calibration'],base_frame=sample['base_frame'])
    marked = image.copy()
    if 'grasp_corridor_x_px' in result:
        left,right=[int(v) for v in result['grasp_corridor_x_px']]
        cv2.line(marked,(left,0),(left,marked.shape[0]-1),(255,200,0),1)
        cv2.line(marked,(right,0),(right,marked.shape[0]-1),(255,200,0),1)
    for candidate in result.get('candidates',[]):
        x0,y0,x1,y1=candidate['box_xyxy']
        cv2.rectangle(marked,(x0,y0),(x1,y1),(170,170,170),1)
        label=str(candidate['candidate_id'])
        if candidate.get('in_grasp_corridor') is False:
            label+=' OUT'
        if candidate.get('surface_depth_m') is not None:
            label+=f" {candidate['surface_depth_m']:.3f}m"
        cv2.putText(marked,label,(x0,max(15,y0+15)),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
    for field,color in (('box_xyxy',(0,165,255)),('safe_xyxy',(0,220,0))):
        if result.get(field):
            x0,y0,x1,y1 = result[field]
            cv2.rectangle(marked,(x0,y0),(x1,y1),color,2)
    if result.get('pixel_uv'):
        cv2.drawMarker(marked,tuple(result['pixel_uv']),(0,0,255),cv2.MARKER_CROSS,21,2)
        cv2.putText(marked,'SELECTED '+str(result.get('selected_candidate_id','')),
                    (10,marked.shape[0]-15),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,0),2)
    if not cv2.imwrite(str(run/'preview.png'),marked):
        raise OSError('保存商品识别预览失败')
    result.update(task='observe',observation_file=str(run/'observation.json'),preview=str(run/'preview.png'))
    write_json(run/'observation.json',result)
    return result
