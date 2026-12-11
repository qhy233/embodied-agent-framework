"""Offline readiness report. Never creates an SDK client or Meta connection."""
import hashlib
from pathlib import Path
from .controller import motion_errors
from .perception import Detector
import numpy as np


def check(root:Path,config:dict,model_probe=True):
    errors=motion_errors(config)
    files=[]
    for name in ('touhu_box_opening_best','touhu_pose_v2_axis_best'):
        for ext in ('pt','onnx'):
            path=root/'models'/f'{name}.{ext}'
            if path.is_file():files.append({'file':str(path.relative_to(root)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size})
            else:errors.append('缺少模型 '+str(path))
    probe={'performed':False}
    if model_probe:
        try:
            boxes,candidates=Detector(root).infer(np.zeros((480,640,3),np.uint8),config['confidence'])
            probe={'performed':True,'success':True,'blank_feathers':len(boxes),'blank_axes':len(candidates)}
        except Exception as e:
            probe={'performed':True,'success':False,'error':str(e)};errors.append('YOLO离线推理未通过')
    return {'offline_only':True,'hardware_contacted':False,'sdk_instantiated':False,
      'camera':config['camera_name'],'offset_mm':config['grasp_offset_m']*1000,
      'camera_timestamp_contract':'by_camera[camera_name]; legacy right_timestamp; never assembly _timestamp',
      'models':files,'model_probe':probe,'configuration_errors':errors,
      'configuration_complete':not errors,'hardware_validated':False,'integrated_real_throw_enabled':False,
      'remaining_hardware_checks':['导出右腕实际分辨率的K、畸变、depth scale与T_ee_camera并登记版本',
      '对齐RGB-D采集时间与右末端反馈时间，确认chassis坐标系和tool/TCP偏移',
      '低速核对WBC、准备位、识别位与工作空间；实测空夹/夹箭位置和力矩区间',
      '用真实右腕录制帧验证原YOLO箭羽/箭轴输出，再检查60mm抓点深度；仿真识别不替代此项',
      '最后单独验证取投交接、关节限速、松爪延迟与急停；目前禁止真机投掷']}
