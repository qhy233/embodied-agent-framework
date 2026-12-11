import copy
import json
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from shop_grasp.geometry import approach_geometry, check_arrival, observation, transform, withdrawal_geometry
from shop_grasp.motion import ShopGraspMotion


ROOT = Path(__file__).resolve().parents[1]


class FakeRobot:
    """A motion-level offline fixture, not a replacement SDK/ROS message."""
    arm = 'left'

    def __init__(self):
        self.current = np.eye(4)
        self.current[:3, :3] = Rotation.from_euler('y', -90, degrees=True).as_matrix()
        self.current[:3, 3] = [0.3, 0.2, 0.8]
        self.plan_base = np.eye(4)
        self.plan_base[:3, :3] = Rotation.from_euler('y', 40, degrees=True).as_matrix()
        self.base_input = np.eye(4)
        self.calls = []
        self.prepared = 0
        self.fail_at = None
        self.frozen = False
        self.drift_after_move = False
        self.lift_extra_m = 0.
        self.executed_calls = 0

    def snapshot(self, frame):
        return {'base_tcp':self.current.tolist(), 'plan_base':self.plan_base.tolist(),
                'base_input':self.base_input.tolist()}

    def prepare(self):
        self.prepared += 1

    def cartesian(self, waypoints, *, mode):
        self.calls.append({'waypoints':copy.deepcopy(waypoints), 'mode':mode})
        if len(self.calls) == self.fail_at:
            raise RuntimeError('MoveIt failure')
        if mode != 'plan' and not self.frozen:
            self.executed_calls += 1
            value = waypoints[-1]
            self.current = np.linalg.inv(self.plan_base) @ transform(value[:3], value[3:])
            if self.executed_calls == 1:
                self.current[2, 3] += self.lift_extra_m
        if self.drift_after_move and mode != 'plan':
            self.plan_base[0, 3] += 0.1
        return {'mode':mode, 'overall_ok':True, 'arm_result':1}


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((ROOT/'config.json').read_text())
        self.robot = FakeRobot()
        self.motion = ShopGraspMotion(self.robot, self.cfg)
        self.target = {'status':'ok','base_frame':'base_footprint','wall_base_xyz_m':[0.55,0.25,0.8]}

    def test_water_converted_format(self):
        value = observation(self.target)
        self.assertEqual(value['frame_id'], 'base_footprint')
        self.assertEqual(value['point_kind'], 'object_surface')

    def test_arrival_threshold_accepts_15_point_5_mm_but_rejects_above_20(self):
        expected=np.eye(4)
        actual=np.eye(4)
        actual[2,3]=.0155
        result=check_arrival(expected,actual,self.cfg)
        self.assertAlmostEqual(result['position_error_m'],.0155)
        actual[2,3]=.0199
        check_arrival(expected,actual,self.cfg)
        actual[2,3]=.0201
        with self.assertRaisesRegex(RuntimeError,'到位'):
            check_arrival(expected,actual,self.cfg)

    def test_water_plan_without_status(self):
        self.assertEqual(observation({'mode':'geometry_preview_only','wall_base_xyz_m':[1,2,3]})['point_xyz_m'],[1.,2.,3.])

    def test_old_summer_raw_point_is_waist_frame(self):
        value = observation({'raw_target_waist_xyz':[.4,.2,-.1]})
        self.assertEqual(value['frame_id'],'waist_yaw_link')

    def test_raw_camera_is_not_mistaken_for_base(self):
        with self.assertRaisesRegex(ValueError,'相机点'):
            observation({'status':'ok','camera_xyz_m':[.1,.2,.3]})

    def test_camera_capture_transform_applied_once(self):
        matrix = np.eye(4);matrix[0,3] = .5
        value = observation({'camera_xyz_m':[.1,.2,.3],'T_base_camera_at_capture':matrix.tolist()})
        np.testing.assert_allclose(value['point_xyz_m'], [.6,.2,.3])

    def test_no_target_or_invalid_point_stops_before_hardware(self):
        for data in [{'status':'no_target','wall_base_xyz_m':[1,2,3]},
                     {'wall_base_xyz_m':[float('nan'),0,0]}, {'wall_base_xyz_m':[1,2]}]:
            with self.assertRaises(ValueError):self.motion.approach(data,execute=True)
        self.assertEqual(self.robot.prepared,0)

    def test_already_compensated_old_goal_not_accepted_as_raw_point(self):
        with self.assertRaises(ValueError):observation({'target_waist_xyz':[1,2,3]})

    def test_pure_preview_never_prepares_or_sends(self):
        result = self.motion.approach(self.target)
        self.assertFalse(result['executed'])
        self.assertEqual(self.robot.calls,[])
        self.assertEqual(self.robot.prepared,0)

    def test_alignment_and_advance_preserve_orientation(self):
        result = self.motion.approach(self.target,execute=True)
        self.assertTrue(result['executed'])
        np.testing.assert_allclose(self.robot.current[:3,3], [.45,.25,.8],atol=1e-12)
        np.testing.assert_allclose(result['stages'][0]['target_base'][:3],[.3,.25,.8],atol=1e-12)
        np.testing.assert_allclose(self.robot.current[:3,:3],Rotation.from_euler('y',-90,degrees=True).as_matrix(),atol=1e-12)
        self.assertEqual([c['mode'] for c in self.robot.calls],['plan','plan_and_execute','plan_and_execute'])

    def test_target_transform_with_translation_and_rotation(self):
        self.robot.base_input = transform([.1,0,0],Rotation.from_euler('z',90,degrees=True).as_quat())
        data = {'point_xyz_m':[.25,-.45,.8],'frame_id':'waist_yaw_link'}
        report = self.motion.approach(data)
        np.testing.assert_allclose(report['object_base_xyz_m'],[.55,.25,.8])

    def test_tcp_target_does_not_receive_contact_offset_twice(self):
        data = {**self.target,'point_kind':'tcp_target'}
        report = self.motion.approach(data)
        np.testing.assert_allclose(report['stages'][1]['target_base'][:3],[.55,.25,.8])

    def test_target_behind_tcp_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'前方'):
            self.motion.approach({**self.target,'wall_base_xyz_m':[.1,.2,.8]})

    def test_moveit_failure_does_not_advance(self):
        self.robot.fail_at=2
        with self.assertRaises(RuntimeError):self.motion.approach(self.target,execute=True)
        self.assertEqual(len(self.robot.calls),2)

    def test_bad_arrival_does_not_advance(self):
        self.robot.frozen=True
        with self.assertRaisesRegex(RuntimeError,'到位'):
            self.motion.approach(self.target,execute=True)
        self.assertEqual(len(self.robot.calls),2)

    def test_body_change_stops_subsequent_stage(self):
        self.robot.drift_after_move=True
        with self.assertRaisesRegex(RuntimeError,'基准'):
            self.motion.approach(self.target,execute=True)
        self.assertEqual(len(self.robot.calls),2)

    def test_plan_only_uses_one_combined_path_without_execution(self):
        result=self.motion.approach(self.target,plan_only=True)
        self.assertFalse(result['executed'])
        self.assertEqual(self.robot.prepared,0)
        self.assertEqual([c['mode'] for c in self.robot.calls],['plan'])
        self.assertEqual(len(self.robot.calls[0]['waypoints']),2)

    def test_unplannable_whole_task_never_activates_or_moves(self):
        for task in ('approach','withdraw'):
            with self.subTest(task=task):
                robot=FakeRobot()
                robot.fail_at=1
                motion=ShopGraspMotion(robot,self.cfg)
                with self.assertRaises(RuntimeError):
                    if task=='approach':motion.approach(self.target,execute=True)
                    else:motion.withdraw(execute=True)
                self.assertEqual(robot.prepared,0)
                self.assertEqual(robot.executed_calls,0)
                self.assertEqual([c['mode'] for c in robot.calls],['plan'])

    def test_api_cannot_mix_execute_and_plan_only(self):
        with self.assertRaises(ValueError):self.motion.approach(self.target,execute=True,plan_only=True)
        with self.assertRaises(ValueError):self.motion.withdraw(execute=True,plan_only=True)
        self.assertEqual(self.robot.calls,[])

    def test_lift_before_retreat_and_no_diagonal_shortcut(self):
        start=self.robot.current.copy()
        report=self.motion.withdraw(execute=True)
        np.testing.assert_allclose(report['stages'][0]['target_base'][:3],[.3,.2,.845],atol=1e-12)
        np.testing.assert_allclose(report['stages'][1]['target_base'][:3],[.14,.2,.845],atol=1e-12)
        self.assertEqual([c['mode'] for c in self.robot.calls],['plan','plan_and_execute','plan_and_execute'])
        np.testing.assert_allclose(self.robot.current[:3,:3],start[:3,:3],atol=1e-12)
        self.assertFalse(report['gripper_command_sent'])

    def test_withdraw_keeps_actual_lift_height(self):
        self.robot.lift_extra_m=.002
        report=self.motion.withdraw(execute=True)
        self.assertAlmostEqual(report['stages'][1]['target_base'][2],.847)

    def test_increased_standoff_shortens_forward_travel_without_lateral_shift(self):
        target=observation(self.target)
        snapshot=self.robot.snapshot('base_footprint')
        old=approach_geometry(target,snapshot,{**self.cfg,'surface_to_tcp_offset_m':.08})
        new=approach_geometry(target,snapshot,self.cfg)
        self.assertAlmostEqual(old['forward_distance_m']-new['forward_distance_m'],.02)
        np.testing.assert_allclose(old['align'],new['align'],atol=1e-12)

    def test_failed_lift_does_not_retreat(self):
        self.robot.fail_at=2
        with self.assertRaises(RuntimeError):self.motion.withdraw(execute=True)
        self.assertEqual(len(self.robot.calls),2)

    def test_unachieved_lift_does_not_retreat(self):
        self.robot.frozen=True
        with self.assertRaisesRegex(RuntimeError,'到位'):self.motion.withdraw(execute=True)
        self.assertEqual(len(self.robot.calls),2)

    def test_retreat_is_horizontal_when_tool_is_tilted(self):
        start=self.robot.current.copy()
        start[:3,:3]=Rotation.from_euler('y',-60,degrees=True).as_matrix()
        g=withdrawal_geometry(start,self.cfg)
        self.assertAlmostEqual(g['lift'][2,3],g['retreat'][2,3])

    def test_vertical_tool_rejects_undefined_horizontal_retreat(self):
        with self.assertRaisesRegex(ValueError,'水平退出'):
            withdrawal_geometry(np.eye(4),self.cfg)

    def test_two_arms_have_identical_geometry_contract(self):
        self.robot.arm='right'
        self.assertEqual(self.motion.withdraw()['arm'],'right')

    def test_invalid_config_direction_or_distances(self):
        for change in [{'lift_m':-.1},{'retreat_m':float('inf')},{'up_axis_base':[0,0,0]}]:
            with self.assertRaises(ValueError):withdrawal_geometry(self.robot.current,{**self.cfg,**change})


if __name__=='__main__':unittest.main()
