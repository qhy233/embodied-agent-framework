"""Actual product-detector output shape, independent of API calls and ROS."""
import copy
import unittest

import numpy as np

from shop_grasp.geometry import observation, transform
from shop_grasp.camera_geometry import camera_result_to_base


class CameraResultTests(unittest.TestCase):
    def setUp(self):
        self.result = {'status':'ok', 'product_id':13, 'name':'商品13',
                       'camera_xyz_m':[0.02,-0.01,0.4],
                       'camera_frame':'web_camera_b_color_optical_frame', 'camera':'right'}
        self.calibration = {'mount_frame':'right_tcp_link',
                            'camera_frame':self.result['camera_frame'],
                            'T_mount_camera':transform([0.01,0.02,-0.03],[0,0,0,1]).tolist()}
        self.base_mount = transform([0.3,-0.25,0.9],[0,0,0,1])

    def test_product_camera_point_becomes_body_point_once(self):
        result = camera_result_to_base(self.result, base_mount_at_capture=self.base_mount,
                                       calibration=self.calibration)
        np.testing.assert_allclose(result['wall_base_xyz_m'],[0.33,-0.24,1.27])
        self.assertEqual(result['product_id'],13)
        self.assertEqual(observation(result)['frame_id'],'base_footprint')
        np.testing.assert_allclose(observation(result)['point_xyz_m'],[0.33,-0.24,1.27])
        self.assertNotIn('wall_base_xyz_m',self.result)

    def test_capture_rotation_is_used(self):
        base = transform([0.3,-0.25,0.9],[0,0,np.sqrt(0.5),np.sqrt(0.5)])
        result = camera_result_to_base(self.result,base_mount_at_capture=base,calibration=self.calibration)
        np.testing.assert_allclose(result['wall_base_xyz_m'],[0.29,-0.22,1.27])

    def test_wrong_camera_cannot_use_other_wrist_calibration(self):
        result = {**self.result,'camera_frame':'web_camera_a_color_optical_frame'}
        with self.assertRaisesRegex(ValueError,'camera_frame'):
            camera_result_to_base(result,base_mount_at_capture=self.base_mount,calibration=self.calibration)

    def test_non_success_status_is_propagated(self):
        for status in ('pixel_only','no_target','surface_rejected'):
            with self.subTest(status=status),self.assertRaisesRegex(ValueError,'感知'):
                camera_result_to_base({**self.result,'status':status},base_mount_at_capture=self.base_mount,
                                      calibration=self.calibration)

    def test_invalid_capture_or_calibration_matrix(self):
        with self.assertRaisesRegex(ValueError,'4×4'):
            camera_result_to_base(self.result,base_mount_at_capture=np.eye(3),calibration=self.calibration)
        calibration = copy.deepcopy(self.calibration)
        calibration['T_mount_camera'][0][0] = float('nan')
        with self.assertRaisesRegex(ValueError,'4×4'):
            camera_result_to_base(self.result,base_mount_at_capture=self.base_mount,calibration=calibration)


if __name__ == '__main__':
    unittest.main()
