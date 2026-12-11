"""Installed ROS image types and real image IO; capture/model transport mocked."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import cv2
import numpy as np
from sensor_msgs.msg import CompressedImage, Image

from shop_grasp.geometry import transform
from shop_grasp.vision import capture_product_input, observe_product


class VisionContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        config = root/'detector.json'
        config.write_text(json.dumps({'capture':{'right':{'rgb_topic':'/rgb','depth_topic':'/depth'}}}))
        self.settings = {'base_frame':'base_footprint','product_detector_config':str(config),
                         'observations_directory':str(root/'runs'),
                         'capture_translation_change_m':0.002,'capture_rotation_change_deg':0.5}
        self.calibration = {'camera_frame':'web_camera_b_color_optical_frame','mount_frame':'right_tcp_link',
                            'T_mount_camera':np.eye(4).tolist()}
        matrix = transform([0.3,-0.2,0.9],[0,0,0,1]).tolist()
        self.before = {'matrix':matrix,'stamp_ns':123000000100,'age_seconds':0.1}
        self.after = {'matrix':transform([0.3,-0.2,0.9],[0,0,0,1]).tolist(),
                      'stamp_ns':123000000789,'age_seconds':0.01}
        self.robot = SimpleNamespace(arm='right',matrix_sample=Mock(side_effect=[self.before,self.after]))
        rgb,depth = CompressedImage(),Image()
        for msg in (rgb,depth):
            msg.header.frame_id = self.calibration['camera_frame']
            msg.header.stamp.sec = 123
            msg.header.stamp.nanosec = 456
        rgb.format = 'jpeg'
        ok,encoded = cv2.imencode('.jpg',np.zeros((480,640,3),dtype=np.uint8))
        self.assertTrue(ok)
        rgb.data = encoded.tobytes()
        depth.height,depth.width,depth.encoding,depth.step = 480,640,'16UC1',1280
        depth.data = np.full((480,640),400,dtype=np.uint16).tobytes()
        self.pair = rgb,depth
        self.result = {'status':'ok','product_id':13,'name':'黄瓜味薯片',
                       'camera_xyz_m':[0.02,0.01,0.4],
                       'camera_frame':self.calibration['camera_frame'],'pixel_uv':[320,240]}

    def test_capture_preserves_stationary_tf_bracket_and_does_not_call_model(self):
        with patch('shop_grasp.vision.capture_pair',return_value=self.pair), \
             patch('shop_grasp.vision.calibration_for',return_value=self.calibration), \
             patch('shop_grasp.vision.ProductDetector') as detector:
            report = capture_product_input(self.robot,self.settings)
        detector.assert_not_called()
        self.robot.matrix_sample.assert_has_calls([
            call('base_footprint','right_tcp_link'),
            call('base_footprint','right_tcp_link',newer_than=123000000100)])
        self.assertEqual(report['capture']['rgb_stamp_ns'],123000000456)
        self.assertEqual(report['tf_pairing_mode'],'stationary_bracket')
        self.assertTrue((Path(report['sample_dir'])/'input/depth.png').is_file())
        self.assertFalse(report['robot_motion_sent'])

    def recognize(self,result):
        with patch('shop_grasp.vision.capture_pair',return_value=self.pair), \
             patch('shop_grasp.vision.calibration_for',return_value=self.calibration), \
             patch('shop_grasp.vision.ProductDetector') as factory:
            detector = factory.return_value.__enter__.return_value
            detector.list_products.return_value = [{'product_id':13}]
            detector.detect.return_value = result
            detector.last_model_replies={'localization':{'state':'found'}}
            detector.last_model_responses={'localization':{'status':'completed','output':[]}}
            report = observe_product(self.robot,self.settings,13)
        detector.detect.assert_called_once()
        self.assertEqual(detector.detect.call_args.kwargs['camera'],'right')
        np.testing.assert_allclose(detector.detect.call_args.kwargs['depth_m'],0.4)
        return report

    def test_actual_detector_shape_becomes_motion_ready_observation(self):
        report = self.recognize(self.result)
        np.testing.assert_allclose(report['wall_base_xyz_m'],[0.32,-0.19,1.3])
        self.assertEqual(report['base_frame'],'base_footprint')
        self.assertTrue(Path(report['observation_file']).is_file())
        self.assertTrue(Path(report['preview']).is_file())
        original = json.loads((Path(report['sample_dir'])/'detector_result.json').read_text())
        self.assertNotIn('wall_base_xyz_m',original)
        self.assertFalse(report['gripper_command_sent'])

    def test_failed_surface_never_becomes_three_dimensional_success(self):
        report = self.recognize({**self.result,'status':'surface_rejected','camera_xyz_m':None,'pixel_uv':None})
        self.assertEqual(report['status'],'surface_rejected')
        self.assertNotIn('wall_base_xyz_m',report)

    def test_unknown_id_fails_before_capture_or_inference(self):
        with patch('shop_grasp.vision.capture_pair') as capture,patch('shop_grasp.vision.ProductDetector') as factory:
            detector = factory.return_value.__enter__.return_value
            detector.list_products.return_value = [{'product_id':13}]
            with self.assertRaises(ValueError):
                observe_product(self.robot,self.settings,99)
            capture.assert_not_called()
            detector.detect.assert_not_called()

    def test_motion_during_capture_stops_before_recognition(self):
        self.after['matrix'][0][3] += 0.01
        with patch('shop_grasp.vision.capture_pair',return_value=self.pair), \
             patch('shop_grasp.vision.calibration_for',return_value=self.calibration), \
             patch('shop_grasp.vision.ProductDetector') as factory:
            detector = factory.return_value.__enter__.return_value
            detector.list_products.return_value = [{'product_id':13}]
            with self.assertRaisesRegex(RuntimeError,'采图期间'):
                observe_product(self.robot,self.settings,13)
            detector.detect.assert_not_called()

    def test_model_protocol_failure_saves_raw_reply_and_failure_record(self):
        with patch('shop_grasp.vision.capture_pair',return_value=self.pair), \
             patch('shop_grasp.vision.calibration_for',return_value=self.calibration), \
             patch('shop_grasp.vision.ProductDetector') as factory:
            detector=factory.return_value.__enter__.return_value
            detector.list_products.return_value=[{'product_id':13}]
            detector.last_model_replies={'localization':{'state':'found'}}
            detector.last_model_responses={'localization':{'status':'completed','output':[]}}
            detector.detect.side_effect=ValueError('coordinate_space missing')
            with self.assertRaisesRegex(ValueError,'coordinate_space'):
                observe_product(self.robot,self.settings,13)
        runs=list(Path(self.settings['observations_directory']).iterdir())
        raw=json.loads((runs[0]/'model_replies.json').read_text())
        failure=json.loads((runs[0]/'failure.json').read_text())
        self.assertEqual(raw,{'localization':{'state':'found'}})
        self.assertEqual(json.loads((runs[0]/'model_responses.json').read_text()),
                         {'localization':{'status':'completed','output':[]}})
        self.assertFalse(failure['robot_motion_sent'])
        self.assertFalse((runs[0]/'observation.json').exists())

    def test_json_parse_failure_retains_text_and_response_envelope(self):
        text='{},"candidates":[]}'
        with patch('shop_grasp.vision.capture_pair',return_value=self.pair), \
             patch('shop_grasp.vision.calibration_for',return_value=self.calibration), \
             patch('shop_grasp.vision.ProductDetector') as factory:
            detector=factory.return_value.__enter__.return_value
            detector.list_products.return_value=[{'product_id':13}]
            detector.last_model_replies={}
            detector.last_model_responses={'localization':{'status':'completed','output':[
                {'type':'message','content':[{'type':'output_text','text':text}]}]}}
            detector.detect.side_effect=json.JSONDecodeError('Extra data',text,2)
            with self.assertRaises(json.JSONDecodeError):
                observe_product(self.robot,self.settings,13)
        run=next(Path(self.settings['observations_directory']).iterdir())
        raw=json.loads((run/'model_parse_error.json').read_text())
        self.assertEqual(raw['raw_text'],text)
        self.assertEqual(raw['position'],2)
        envelope=json.loads((run/'model_responses.json').read_text())
        self.assertEqual(envelope['localization']['output'][0]['content'][0]['text'],text)
        self.assertFalse((run/'observation.json').exists())


if __name__ == '__main__':
    unittest.main()
