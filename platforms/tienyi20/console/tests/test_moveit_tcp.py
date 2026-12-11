"""Official SDK types and fake MoveIt calls only; no station or ROS node."""
import json
import math
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np
from xrocs.common.data_type import PoseArray

from core import GROUPS
from posture_session import PostureSession
from server import ROOT, Service
from tcp_motion import tcp_request


class FakePose:
    def __init__(self):
        self.matrix = np.eye(4)
        self.matrix[:3,:3] = [[0,-1,0],[1,0,0],[0,0,1]]
        self.matrix[:3,3] = [.3,.2,.4]

    def get_affine_matrix_m_ndarray(self):
        return self.matrix.copy()

    def get_xyz_m_xyzw_ndarray(self):
        return np.array([.3,.2,.4,0,0,math.sqrt(.5),math.sqrt(.5)])


class MoveitTcpTests(unittest.TestCase):
    def setUp(self):
        activation = patch('posture_session.activate_controllers')
        self.activation = activation.start();self.addCleanup(activation.stop)
        output = patch('posture_session.hardware_output');output.start();self.addCleanup(output.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.settings = json.loads((ROOT/'postures.json').read_text())
        self.settings['aliases'] = {}
        self.path = self.root/'postures.json'
        self.path.write_text(json.dumps(self.settings))
        self.session = PostureSession(self.path, self.root)
        self.addCleanup(self.session.close)
        self.station = Mock()
        self.moveit = Mock()
        self.moveit.get_left_tcp_pose.return_value = FakePose()
        self.moveit.get_right_tcp_pose.return_value = FakePose()
        self.moveit.reach_cartesian_and_wait.return_value = (True,(True,None))
        self.moveit.reach_joints_and_wait.return_value = True
        self.station.config = {'max_state_age_seconds':1.}
        self.station.snapshot.return_value = {'groups':{g:{'values_rad':[0.]*len(spec['joints']),
            'valid':True,'age_seconds':0.} for g,spec in GROUPS.items()}}
        self.session.runtime = self.station
        self.session.moveit = self.moveit
        self.session.planner_status = Mock(return_value={'planning_scene_service':True})

    def test_body_delta_uses_metres_and_preserves_orientation(self):
        pose = FakePose()
        before = pose.matrix.copy()
        request = tcp_request('left',[1,2,3],'waist',self.settings,pose)
        np.testing.assert_allclose(request['target_xyzw_m'][:3],[.301,.202,.403])
        np.testing.assert_allclose(request['target_xyzw_m'][3:],pose.get_xyz_m_xyzw_ndarray()[3:])
        np.testing.assert_array_equal(pose.matrix,before)

    def test_tool_delta_rotates_by_current_tcp_orientation(self):
        request = tcp_request('right',[1,0,0],'tcp',self.settings,FakePose())
        np.testing.assert_allclose(request['target_xyzw_m'][:3],[.3,.201,.4])

    def test_sdk_types_and_single_arm_are_preserved(self):
        self.session.submit_tcp('left',[1,0,0],'waist')
        self.session.thread.join(2)
        self.assertEqual(self.session.job['state'],'completed')
        kw = self.moveit.reach_cartesian_and_wait.call_args.kwargs
        self.assertEqual(kw['group'],'left_arm')
        self.assertEqual(kw['mode'],'plan_and_execute')
        self.assertTrue(kw['use_cartesian_path'])
        self.assertIsNone(kw['right_waypoints'])
        self.assertIsInstance(kw['left_waypoints'],PoseArray)
        np.testing.assert_allclose(kw['left_waypoints'].get_xyz_m_xyzw_ndarray()[0],
                                   [.301,.2,.4,0,0,math.sqrt(.5),math.sqrt(.5)])
        self.station.send_body_frame.assert_not_called()
        self.moveit.reach_joints_and_wait.assert_not_called()

    def test_only_planning_never_uses_execute_mode(self):
        self.session.submit_tcp('left',[1,0,0],'waist',planning_only=True)
        self.session.thread.join(2)
        self.assertEqual(self.session.job['state'],'planned')
        self.activation.assert_not_called()
        self.assertEqual(self.moveit.reach_cartesian_and_wait.call_args.kwargs['mode'],'plan')
        self.station.send_body_frame.assert_not_called()

    def test_nonempty_failure_tuple_never_means_success(self):
        for result in [(False,(False,None)),(True,(False,None)),(True,(None,None))]:
            with self.subTest(result=result), patch('posture_session.traceback.print_exc'):
                self.moveit.reach_cartesian_and_wait.return_value = result
                self.session.submit_tcp('left',[1,0,0],'waist')
                self.session.thread.join(2)
                self.assertEqual(self.session.job['state'],'failed')
                self.station.send_body_frame.assert_not_called()

    def test_right_result_is_checked_separately(self):
        self.moveit.reach_cartesian_and_wait.return_value=(True,(None,True))
        self.session.submit_tcp('right',[1,0,0],'waist')
        self.session.thread.join(2)
        self.assertEqual(self.session.job['state'],'completed')
        kw=self.moveit.reach_cartesian_and_wait.call_args.kwargs
        self.assertIsNone(kw['left_waypoints'])
        self.assertIsInstance(kw['right_waypoints'],PoseArray)

    def test_installed_sdk_integer_success_code_is_supported(self):
        self.moveit.reach_cartesian_and_wait.return_value=(True,(1,None))
        self.session.submit_tcp('left',[1,0,0],'waist')
        self.session.thread.join(2)
        self.assertEqual(self.session.job['state'],'completed')
        self.assertIsInstance(self.moveit.reach_cartesian_and_wait.call_args.kwargs['left_motion_id'],int)

    def test_no_formal_moveit_never_falls_back_to_lite_or_raw_joint(self):
        self.session.planner_status.return_value={'planning_scene_service':False}
        with patch('posture_session.traceback.print_exc'):
            self.session.submit_tcp('left',[1,0,0],'waist')
            self.session.thread.join(2)
        self.assertEqual(self.session.job['state'],'failed')
        self.moveit.reach_cartesian_and_wait.assert_not_called()
        self.station.send_body_frame.assert_not_called()

    def test_missing_official_tf_fails_before_any_request(self):
        self.moveit.get_left_tcp_pose.return_value = None
        with self.assertRaisesRegex(RuntimeError,'TF'):
            self.session.submit_tcp('left',[1,0,0],'waist')
        self.moveit.reach_cartesian_and_wait.assert_not_called()

    def test_no_connection_preview_is_request_only(self):
        self.session.moveit=None
        request=self.session.preview_tcp('left',[1,0,0],'waist')
        self.assertIsNone(request['target_xyzw_m'])
        self.assertFalse(request['planning_checked'])
        with self.assertRaisesRegex(RuntimeError,'连接'):
            self.session.submit_tcp('left',[1,0,0],'waist')

    def test_shared_worker_rejects_pose_and_tcp_while_busy(self):
        entered,release=threading.Event(),threading.Event()
        def wait(**kw):
            entered.set();release.wait(2);return True,(True,None)
        self.moveit.reach_cartesian_and_wait.side_effect=wait
        try:
            self.session.submit_tcp('left',[1,0,0],'waist')
            self.assertTrue(entered.wait(1))
            with self.assertRaisesRegex(RuntimeError,'正在运行'):
                self.session.submit_tcp('right',[1,0,0],'waist')
            with self.assertRaisesRegex(RuntimeError,'正在运行'):
                self.session.submit(file='unused.json')
        finally:
            release.set();self.session.thread.join(2)

    def test_http_routes_have_no_direct_joint_fallback(self):
        cfg=json.loads((ROOT/'config.json').read_text())
        cfg['postures_file']=str(self.path)
        service=Service(cfg)
        service.postures=self.session
        service.runtime.send=Mock(side_effect=AssertionError('direct joint fallback'))
        payload={'side':'left','dx_mm':1,'dy_mm':0,'dz_mm':0,'coordinate_frame':'waist'}
        preview=service.post('/api/motion/tcp',payload)
        self.assertFalse(preview['accepted'])
        self.moveit.reach_cartesian_and_wait.assert_not_called()
        service.dry_run=False
        with patch('posture_session.traceback.print_exc'):
            self.moveit.reach_cartesian_and_wait.return_value=(False,(False,None))
            response=service.post('/api/motion/tcp',payload)
            self.session.thread.join(2)
        self.assertTrue(response['accepted'])
        self.assertEqual(self.session.job['state'],'failed')
        service.runtime.send.assert_not_called()

    def test_explicit_plan_route_is_readonly_even_in_real_mode(self):
        cfg=json.loads((ROOT/'config.json').read_text());cfg['postures_file']=str(self.path)
        service=Service(cfg);service.postures=self.session;service.dry_run=False
        service.runtime.send=Mock(side_effect=AssertionError('direct send'))
        service.post('/api/tcp/plan',{'side':'left','dx_mm':1,'dy_mm':0,'dz_mm':0})
        self.session.thread.join(2)
        self.assertEqual(self.session.job['state'],'planned')
        self.activation.assert_not_called()
        self.assertEqual(self.moveit.reach_cartesian_and_wait.call_args.kwargs['mode'],'plan')
        service.runtime.send.assert_not_called()

    def test_cancel_reports_only_remaining_steps_until_sdk_returns(self):
        entered,release=threading.Event(),threading.Event()
        def wait(**kw):
            entered.set();release.wait(2);return True,(True,None)
        self.moveit.reach_cartesian_and_wait.side_effect=wait
        cfg=json.loads((ROOT/'config.json').read_text());cfg['postures_file']=str(self.path)
        service=Service(cfg);service.postures=self.session
        try:
            job=self.session.submit_tcp('left',[1,0,0],'waist')
            self.assertTrue(entered.wait(1))
            response=service.post('/api/postures/cancel',{'id':job['id']})
            self.assertFalse(response['active_motion_stop_supported'])
            self.assertEqual(self.session.job['state'],'running')
        finally:
            release.set();self.session.thread.join(2)
        self.assertEqual(self.session.job['state'],'cancelled')

    def test_tcp_scale_is_moveit_ratio_not_manual_rad_per_second(self):
        request=self.session.preview_tcp('left',[1,0,0],'waist')
        self.assertEqual(request['vel_scale'],self.settings['speed_scale'])
        self.assertEqual(request['reference_frame'],'waist_pitch_link')


if __name__=='__main__':
    unittest.main()
