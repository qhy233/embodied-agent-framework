import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import GROUPS, build_pose, build_joint_target, pose_path, battery_motion_percent
from server import Service, ROOT
from runtime import Runtime
from unittest.mock import Mock

class SafetyTests(unittest.TestCase):
    def test_low_charge_and_charging_pass_motion_gate(self):
        runtime = Runtime(self.config)
        runtime.node = Mock()
        runtime.node.get_publishers_info_by_topic.return_value = []
        state = copy.deepcopy(self.state)
        state['power'] = {'age_seconds': .1, 'is_estop': False,
                          'is_remote_estop': False, 'is_power_on': True}
        state['grippers'] = {}
        runtime.snapshot = lambda: copy.deepcopy(state)
        plan = build_joint_target('head', 0, .01, state, self.config)
        # No ROS node or publisher is created; exercise the production send gate.
        for working in (0, 1, 16):
            for percent in (0, 1, 19, 20, 100):
                for current in (-3.4, 0, 5.5):
                    with self.subTest(working=working, percent=percent, current=current):
                        state['battery'] = {'working': working, 'age_seconds': .2,
                                            'master_voltage': 45.7, 'master_current': current,
                                            'master_percent': percent, 'little_percent': percent}
                        self.assertEqual(battery_motion_percent(state['battery']), percent)
                        runtime.check_motion(plan)
        runtime.node.create_publisher.assert_not_called()
        state['power']['is_estop'] = True
        with self.assertRaisesRegex(ValueError, '急停'):
            runtime.check_motion(plan)
        state['power']['is_estop'] = False
        runtime.node.get_publishers_info_by_topic.return_value = [Mock(node_name='other_controller')]
        runtime.check_motion(plan)
        runtime.node.get_publishers_info_by_topic.assert_not_called()

    def test_battery_source_and_invalid_feedback_still_rejected(self):
        battery = {'working': 0, 'age_seconds': .2, 'master_voltage': 52.8,
                   'master_current': 5.5, 'master_percent': 19}
        self.assertEqual(battery_motion_percent(battery), 19)
        for patch in ({'age_seconds': 4}, {'master_voltage': 0},
                      {'master_current': float('nan')}, {'master_percent': -1},
                      {'master_percent': 101}, {'master_percent': float('nan')},
                      {'working': 2}, {'age_seconds': float('nan')}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                battery_motion_percent({**battery, **patch})

    def setUp(self):
        self.config = json.loads((ROOT/'config.json').read_text())
        self.state = {'groups': {g: {'values_rad': [0.] * len(s['joints']), 'age_seconds': .01, 'valid': True} for g, s in GROUPS.items()}}

    def test_head_order(self):
        plan = build_pose({'head': [math.radians(1), 0., 0.]}, self.state, self.config)
        self.assertEqual(plan['topics']['/head/cmd_pos'][0]['name'], 1)
        self.assertIn('Roll', GROUPS['head']['joints'][0][0])

    def test_head_single_axis_does_not_send_out_of_range_other_axis(self):
        self.state['groups']['head']['values_rad'] = [0., math.radians(25.53), 0.]
        plan = build_joint_target('head', 2, math.radians(.5), self.state, self.config)
        self.assertEqual([c['name'] for c in plan['topics']['/head/cmd_pos']], [3])
        inward = build_joint_target('head', 1, math.radians(24.53), self.state, self.config)
        self.assertEqual(inward['topics']['/head/cmd_pos'][0]['name'], 2)
        for index, target in [(1, math.radians(26)), (2, math.radians(91)), (True, 0.), (-1, 0.)]:
            with self.subTest(index=index), self.assertRaises(ValueError):
                build_joint_target('head', index, target, self.state, self.config)

    def test_step_uses_current_feedback_not_stale_ui_targets(self):
        service = Service(self.config, demo=True)
        service.post('/api/connect', {})
        self.state['groups']['head']['values_rad'][1] = math.radians(2.6)
        service.runtime.snapshot = lambda: copy.deepcopy(self.state)
        result = service.post('/api/motion/joint/step', {'group': 'head', 'index': 1, 'delta_deg': .5})
        self.assertFalse(result['sent'])
        cmds = result['plan']['topics']['/head/cmd_pos']
        self.assertEqual(len(cmds), 1)
        self.assertAlmostEqual(math.degrees(cmds[0]['pos']), 3.1)

    def test_all_unlocked_joint_steps_can_cross_zero_to_negative(self):
        # Reproduce the reported 0 -> -0.5 degree case at the API boundary.
        service = Service(self.config, demo=True)
        service.post('/api/connect', {})
        service.runtime.snapshot = lambda: copy.deepcopy(self.state)
        for group, spec in GROUPS.items():
            if spec.get('blocked_reason'):
                continue
            for index, (_, motor, low, _) in enumerate(spec['joints']):
                with self.subTest(group=group, motor=motor):
                    self.assertLessEqual(low, -.5)
                    result = service.post('/api/motion/joint/step', {'group': group, 'index': index, 'delta_deg': -.5})
                    commands = result['plan']['topics']['/' + spec['topic'] + '/cmd_pos']
                    self.assertEqual(len(commands), 1)
                    self.assertEqual(commands[0]['name'], motor)
                    self.assertAlmostEqual(math.degrees(commands[0]['pos']), -.5)
                    self.assertFalse(result['sent'])

    def test_single_arm_preserves_other(self):
        self.state['groups']['right_arm']['values_rad'] = [.02] * 7
        plan = build_pose({'left_arm': [.01] * 7}, self.state, self.config)
        commands = plan['topics']['/arm/cmd_pos']
        self.assertEqual([c['name'] for c in commands], list(range(11,18))+list(range(21,28)))
        self.assertEqual([c['pos'] for c in commands[7:]], [.02]*7)

    def test_stale_other_arm_rejected(self):
        self.state['groups']['right_arm']['age_seconds'] = 2
        with self.assertRaises(ValueError):
            build_pose({'left_arm': [0.]*7}, self.state, self.config)

    def test_nan_bool_and_joint_limits_rejected(self):
        for value in (float('nan'), float('inf'), True, math.radians(30)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                build_pose({'head': [value, 0., 0.]}, self.state, self.config)

    def test_large_joint_targets_reach_send_gate_and_json_preview(self):
        service = Service(self.config, demo=True)
        service.post('/api/connect', {})
        state = copy.deepcopy(self.state)
        state['power'] = {'age_seconds': .1, 'is_power_on': True,
                          'is_estop': False, 'is_remote_estop': False}
        state['battery'] = {'working': 1, 'master_percent': 50, 'age_seconds': .1}
        state['grippers'] = {}
        service.runtime.snapshot = lambda: copy.deepcopy(state)
        service.runtime.node = Mock()
        service.runtime.node.get_publishers_info_by_topic.return_value = []
        service.runtime.node.get_service_names_and_types.return_value = []
        service.runtime.send = Mock(side_effect=service.runtime.check_motion)
        service.allow_motion = True
        service.dry_run = False
        requests = [
            ('/api/motion/joint/step', {'group': 'head', 'index': 2, 'delta_deg': 30}),
            ('/api/motion/joint/step', {'group': 'head', 'index': 2, 'delta_deg': -30}),
            ('/api/motion/joint', {'group': 'head', 'values_deg': [0, 0, 30]}),
        ]
        for path, payload in requests:
            with self.subTest(path=path, payload=payload):
                result = service.post(path, payload)
                self.assertTrue(result['sent'])
                command = next(c for c in result['plan']['topics']['/head/cmd_pos'] if c['name'] == 3)
                self.assertAlmostEqual(abs(command['pos']), math.radians(30))
        with tempfile.TemporaryDirectory() as directory:
            service.pose_dir = Path(directory)
            service.postures.pose_dir = service.pose_dir
            service.postures.planner.pose_dir = service.pose_dir
            (service.pose_dir/'large.json').write_text(json.dumps({'head': [0, 0, math.radians(60)]}))
            count = service.runtime.send.call_count
            preview = service.post('/api/poses/preview', {'file': 'large.json'})
            self.assertFalse(preview['sent'])
            self.assertEqual(service.runtime.send.call_count, count)
            self.assertAlmostEqual(preview['plan']['target']['head'][2], math.radians(60))
        service.runtime.node.create_publisher.assert_not_called()

    def test_joint_motion_gate_keeps_feedback_without_publisher_gate(self):
        runtime = Runtime(self.config)
        runtime.node = Mock()
        runtime.node.get_publishers_info_by_topic.return_value = []
        state = copy.deepcopy(self.state)
        state['power'] = {'age_seconds': .1, 'is_power_on': True}
        state['battery'] = {'working': 1, 'master_percent': 50, 'age_seconds': .1}
        state['grippers'] = {}
        runtime.snapshot = lambda: copy.deepcopy(state)
        plan = build_joint_target('head', 2, math.radians(60), state, self.config)
        state['groups']['head']['values_rad'][2] = math.radians(-30)
        runtime.check_motion(plan)
        state['groups']['head']['age_seconds'] = 2
        with self.assertRaisesRegex(ValueError, '实时反馈'):
            runtime.check_motion(plan)
        state['groups']['head']['age_seconds'] = .1
        runtime.node.get_publishers_info_by_topic.return_value = [Mock(node_name='other')]
        runtime.check_motion(plan)
        runtime.node.get_publishers_info_by_topic.assert_not_called()

    def test_model_specific_limits(self):
        for group, values in [('left_arm', [0.]*6+[math.radians(80)]), ('right_arm', [0.]*6+[math.radians(-80)]), ('leg', [math.radians(-30), 0.]), ('waist', [0., math.radians(121)])]:
            with self.subTest(group=group), self.assertRaises(ValueError):
                build_pose({group: values}, self.state, self.config)

    def test_leg_is_locked_even_inside_document_limits(self):
        with self.assertRaisesRegex(ValueError, '实机反馈'):
            build_pose({'leg': [0.,0.]}, self.state, self.config)

    def test_speed_is_explicit_and_bounded(self):
        plan = build_pose({'head': [0.]*3, 'speed': {'head': [.01,.02,.03]}}, self.state, self.config)
        self.assertEqual([c['spd'] for c in plan['topics']['/head/cmd_pos']], [.01,.02,.03])
        with self.assertRaises(ValueError):
            build_pose({'head': [0.]*3, 'speed': {'head': self.config['max_speed_rad_s'] + .1}}, self.state, self.config)

    def test_unsupported_body_and_unknown_fields_rejected(self):
        for pose in ({'height': .5}, {'pitch': 0.}, {'typo': []}, {'speed': {}}):
            with self.assertRaises(ValueError):
                build_pose(pose, self.state, self.config)

    def test_gripper_mapping(self):
        self.assertEqual(self.config['grippers']['left']['set_port'], 4242)
        self.assertEqual(self.config['grippers']['right']['set_port'], 4244)
        plan = build_pose({'left_hand': [.5]}, self.state, self.config)
        self.assertEqual(set(plan['grippers']), {'left'})
        self.assertEqual(plan['topics'], {})

    def test_path_traversal(self):
        for name in ('../a.json', '/tmp/a.json', 'a/b.json', '..\\a.json', 'a.json/../b.json'):
            with self.assertRaises(ValueError):
                pose_path(ROOT/'poses', name)

    def test_dry_run_never_calls_send_and_cannot_unlock(self):
        service = Service(self.config, demo=True)
        service.post('/api/connect', {})
        def fail(plan):
            raise AssertionError('Hardware send was called')
        service.runtime.send = fail
        result = service.post('/api/motion/joint', {'group':'head', 'values_deg':[1.,0.,0.]})
        self.assertFalse(result['sent'])
        with self.assertRaises(ValueError):
            service.post('/api/settings', {'dry_run': False})

    def test_save_no_overwrite_and_excludes_missing_grippers(self):
        service = Service(self.config, demo=True)
        service.post('/api/connect', {})
        with tempfile.TemporaryDirectory() as temp:
            service.pose_dir = Path(temp)
            service.postures.pose_dir = service.pose_dir
            service.postures.planner.pose_dir = service.pose_dir
            result = service.post('/api/poses/save', {'filename':'test'})
            pose = json.loads((Path(temp)/result['file']).read_text())
            self.assertNotIn('left_hand', pose)
            with self.assertRaises(FileExistsError):
                service.post('/api/poses/save', {'filename':'test'})

    def test_capture_arms_ignores_out_of_range_head_and_reuses_file(self):
        service = Service(self.config, demo=True)
        service.post('/api/connect', {})
        self.state['groups']['head']['values_rad'][1] = math.radians(25.5)
        service.runtime.snapshot = lambda: copy.deepcopy(self.state)
        with tempfile.TemporaryDirectory() as directory:
            service.pose_dir = Path(directory)
            service.postures.pose_dir = service.pose_dir
            service.postures.planner.pose_dir = service.pose_dir
            result = service.post('/api/poses/save', {'filename': 'arms', 'groups': ['left_arm', 'right_arm'], 'include_grippers': False})
            saved = json.loads((service.pose_dir/result['file']).read_text())
            self.assertEqual(set(saved), {'left_arm', 'right_arm'})
            self.state['groups']['left_arm']['values_rad'][0] = math.radians(.5)
            preview = service.post('/api/poses/preview', {'file': result['file']})
            replay = service.post('/api/motion/pose', {'file': result['file']})
            self.assertFalse(preview['sent'])
            self.assertEqual(preview['plan'], replay['plan'])
            self.assertEqual(preview['plan']['target']['left_arm'][0], 0.)

    def test_invalid_capture_cannot_create_an_unusable_file(self):
        service = Service(self.config, demo=True)
        service.post('/api/connect', {})
        self.state['groups']['head']['values_rad'][1] = math.radians(25.5)
        service.runtime.snapshot = lambda: copy.deepcopy(self.state)
        with tempfile.TemporaryDirectory() as directory:
            service.pose_dir = Path(directory)
            service.postures.pose_dir = service.pose_dir
            service.postures.planner.pose_dir = service.pose_dir
            for groups in [[], ['missing'], ['left_arm', 'left_arm'], [True], [['head']]]:
                with self.subTest(groups=groups), self.assertRaises(ValueError):
                    service.post('/api/poses/save', {'filename': 'invalid', 'groups': groups, 'include_grippers': False})
            self.assertEqual(list(service.pose_dir.iterdir()), [])

    def test_preview_never_sends_even_when_real_mode_is_on(self):
        service = Service(self.config, demo=True)
        service.post('/api/connect', {})
        service.allow_motion, service.dry_run = True, False
        service.runtime.send = lambda _: self.fail('Preview sent a hardware command')
        with tempfile.TemporaryDirectory() as directory:
            service.pose_dir = Path(directory)
            service.postures.pose_dir = service.pose_dir
            service.postures.planner.pose_dir = service.pose_dir
            (service.pose_dir/'head.json').write_text(json.dumps({'head':[0.,0.,0.]}))
            result = service.post('/api/poses/preview', {'file':'head.json'})
            self.assertFalse(result['sent'])
            self.assertFalse(service.dry_run)

if __name__ == '__main__':
    unittest.main()
