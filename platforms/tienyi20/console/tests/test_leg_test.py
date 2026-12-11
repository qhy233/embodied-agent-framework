import copy
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server import Service, ROOT
from leg_test import LegTestSession, validate_plan
from runtime import Runtime
from core import GROUPS


class LegTestTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT/'config.json').read_text())
        self.config['allow_leg_test'] = True
        self.state = {'groups': {g: {'values_rad': [0.]*len(s['joints']), 'age_seconds': .01, 'valid': True} for g,s in GROUPS.items()},
                      'power': {'age_seconds': .1, 'is_estop': False, 'is_remote_estop': False, 'is_power_on': True},
                      'battery': {'working': 1, 'master_percent': 80., 'age_seconds': .1}, 'grippers': {}}
        self.state['groups']['leg']['values_rad'] = list(map(math.radians, [-39.,39.]))
        self.state['groups']['waist']['values_rad'] = list(map(math.radians, [0.,39.]))
        self.session = LegTestSession(True)

    def test_unknown_profile_cannot_enable_leg_control(self):
        with self.assertRaisesRegex(ValueError, '配置不匹配'):
            Service({**self.config, 'leg_profile': 'similar_robot'}, demo=True, allow_leg_test=True)

    def test_schema_and_status_share_the_saved_leg_profile(self):
        service = Service(self.config, demo=True, allow_leg_test=True)
        service.post('/api/connect', {})
        schema = service.schema()['groups']['leg']
        self.assertTrue(schema['control_enabled'])
        self.assertEqual(schema['profile']['id'], 'tianyi2_coupled_v1')
        self.assertNotIn('allowed_steps_deg',schema)
        self.assertEqual(schema['profile']['model_limits_deg']['first_leg_pitch_joint'],(-24.,52.))
        self.assertTrue(all(j[2:] == [None,None] for j in schema['joints']))
        status = service.status()
        self.assertEqual(status['state']['leg_model']['profile_id'], schema['profile']['id'])
        self.assertEqual(status['state']['leg_model']['model_limits_deg'], schema['profile']['model_limits_deg'])
        self.assertEqual(status['leg_control'], status['leg_test'])

    def test_disabled_session_rejects_steps(self):
        with self.assertRaisesRegex(ValueError, '未开放'):
            LegTestSession(False).plan(0, 1, self.state, self.config)

    def test_control_and_model_targets_use_coupled_ranges(self):
        plan = self.session.plan(1, 1, self.state, self.config)
        commands = plan['topics']['/leg/cmd_pos']
        self.assertEqual([c['name'] for c in commands], [51,52])
        self.assertAlmostEqual(math.degrees(commands[0]['pos']), -39.)
        self.assertAlmostEqual(math.degrees(commands[1]['pos']), 39.1)
        self.assertTrue(all(c['spd'] == .02 for c in commands))
        self.assertEqual(set(plan['topics']), {'/leg/cmd_pos'})
        validate_plan(plan, self.state, self.config)

    def test_model_boundary_is_enforced(self):
        self.state['groups']['leg']['values_rad'] = list(map(math.radians, [-39.,52.]))
        with self.assertRaisesRegex(ValueError, 'first_leg'):
            self.session.plan(1, 1, self.state, self.config)

    def test_three_degree_targets_are_signed_and_bounded(self):
        for index in (0,1):
            for direction in (-1,1):
                with self.subTest(index=index, direction=direction):
                    p = self.session.plan(index, direction, self.state, self.config, step_deg=3.)
                    before = self.state['groups']['leg']['values_rad']
                    after = [c['pos'] for c in p['topics']['/leg/cmd_pos']]
                    self.assertAlmostEqual(math.degrees(after[index]-before[index]), direction*3.)
                    self.assertEqual(after[1-index], before[1-index])
                    self.assertEqual(p['leg_test']['step_deg'], 3.)
                    validate_plan(p, self.state, self.config)

    def test_finite_positive_step_sizes_follow_documented_limits(self):
        for step in (0., -1., True, float('nan')):
            with self.subTest(step=step), self.assertRaises(ValueError):
                self.session.plan(0,1,self.state,self.config,step_deg=step)
        for step in (.5,5.,10.):
            with self.subTest(step=step):
                plan=self.session.plan(0,1,self.state,self.config,step_deg=step)
                self.assertAlmostEqual(math.degrees(plan['topics']['/leg/cmd_pos'][0]['pos']),-39.+step)
        self.state['groups']['waist']['values_rad'][1]=math.radians(70.)
        self.session.plan(0,1,self.state,self.config,step_deg=10.)

    def test_repeated_targets_can_exceed_old_five_degree_baseline(self):
        self.session.plan(1,1,self.state,self.config)
        self.state['groups']['leg']['values_rad'][1]+=math.radians(6.)
        p=self.session.plan(1,1,self.state,self.config,step_deg=3.)
        self.assertAlmostEqual(math.degrees(p['topics']['/leg/cmd_pos'][1]['pos']),48.)
        self.assertNotIn('cumulative_limit_deg',self.session.update(self.state))

    def test_larger_documented_motion_is_not_locked_after_eight_seconds(self):
        p=self.session.plan(0,1,self.state,self.config,now=10,step_deg=10.)
        self.session.record_sent(p,now=10)
        self.assertTrue(self.session.update(self.state,now=19)['pending'])
        self.assertIsNone(self.session.error)
        reached=copy.deepcopy(self.state)
        reached['groups']['leg']['values_rad']=[c['pos'] for c in p['topics']['/leg/cmd_pos']]
        self.assertFalse(self.session.update(reached,now=20)['pending'])

    def test_pending_and_cooldown_prevent_repeated_sends(self):
        p = self.session.plan(0, 1, self.state, self.config, now=10)
        self.session.record_sent(p, now=10)
        with self.assertRaisesRegex(ValueError, '等待'):
            self.session.plan(0, 1, self.state, self.config, now=10.2)
        reached = copy.deepcopy(self.state)
        reached['groups']['leg']['values_rad'] = [c['pos'] for c in p['topics']['/leg/cmd_pos']]
        self.assertFalse(self.session.update(reached, now=10.3)['pending'])
        with self.assertRaisesRegex(ValueError, '间隔'):
            self.session.plan(0, 1, reached, self.config, now=10.4)
        self.session.plan(0, 1, reached, self.config, now=11.1)

    def test_timeout_or_lost_feedback_locks_subsequent_leg_commands(self):
        p = self.session.plan(0, 1, self.state, self.config, now=10)
        self.session.record_sent(p, now=10)
        lost = copy.deepcopy(self.state)
        lost['groups']['leg']['valid'] = False
        result = self.session.update(lost, now=30.)
        self.assertIn('未到位', result['error'])
        with self.assertRaisesRegex(ValueError, '未到位'):
            self.session.plan(0, 1, self.state, self.config, now=19)

    def test_transport_rejects_drift_speed_and_missing_gate(self):
        p = self.session.plan(0, 1, self.state, self.config)
        rt = Runtime(self.config)
        rt.node = Mock()
        rt.node.get_publishers_info_by_topic.return_value = [Mock(node_name='teleop_dispatcher')]
        rt.snapshot = lambda: copy.deepcopy(self.state)
        rt.check_motion(p)
        rt.node.get_publishers_info_by_topic.assert_not_called()
        rt.config = {**self.config, 'allow_leg_test': False}
        with self.assertRaisesRegex(ValueError, '未启用'):
            rt.check_motion(p)
        rt.config = self.config
        self.state['groups']['leg']['values_rad'][0] += math.radians(.02)
        rt.check_motion(p)  # Small measurement drift is not a separate angle boundary.
        self.state['groups']['leg']['values_rad'][0] -= math.radians(.02)
        p['topics']['/leg/cmd_pos'][0]['spd'] = .1
        with self.assertRaisesRegex(ValueError, '速度'):
            rt.check_motion(p)

    def test_waist_is_not_an_extra_leg_angle_gate(self):
        self.state['groups']['waist']['values_rad'][1]=math.radians(70.)
        self.state['groups']['waist']['valid']=False
        self.session.plan(0,1,self.state,self.config,step_deg=10.)

    def test_preview_never_sends_even_in_real_mode(self):
        s = Service(self.config, demo=True, allow_leg_test=True)
        s.post('/api/connect', {})
        s.runtime.snapshot = lambda: copy.deepcopy(self.state)
        s.runtime.send = Mock()
        s.allow_motion = True
        s.dry_run = False
        result = s.post('/api/leg/preview', {'index': 1, 'direction': 1})
        self.assertFalse(result['sent'])
        self.assertFalse(s.leg_test.pending)
        s.runtime.send.assert_not_called()

    def test_real_dedicated_step_sends_once_and_other_paths_stay_locked(self):
        s = Service(self.config, demo=True, allow_leg_test=True)
        s.post('/api/connect', {})
        s.runtime.snapshot = lambda: copy.deepcopy(self.state)
        s.runtime.send = Mock()
        s.allow_motion = True
        s.dry_run = False
        # Generic leg commands remain blocked even with the dedicated flag.
        for path, body in [('/api/motion/joint/step', {'group':'leg','index':0,'delta_deg':.1}),
                           ('/api/motion/joint', {'group':'leg','values_deg':[-39.,39.]})]:
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, '实机反馈'):
                s.post(path, body)
        result = s.post('/api/motion/leg/step', {'index': 1, 'direction': 1})
        self.assertTrue(result['sent'])
        s.runtime.send.assert_called_once()
        self.assertTrue(s.leg_test.pending)
        with self.assertRaisesRegex(ValueError, '尚未到位'):
            s.post('/api/motion/joint/step', {'group':'head','index':0,'delta_deg':.1})
        self.assertTrue(s.schema()['groups']['leg']['test_step_enabled'])


if __name__ == '__main__':
    unittest.main()
