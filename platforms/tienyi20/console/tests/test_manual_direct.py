"""Manual teaching retains direct motor semantics beside fake MoveIt; no hardware."""
import copy
from concurrent.futures import Future
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from body_trajectory import activate_controllers, hardware_output
from core import GROUPS
from server import ROOT, Service


def resolved(value):
    result=Future();result.set_result(value);return result


class ManualControlTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        settings=json.loads((ROOT/'postures.json').read_text());settings['aliases']={}
        path=self.root/'postures.json';path.write_text(json.dumps(settings))
        cfg=json.loads((ROOT/'config.json').read_text());cfg['postures_file']=str(path)
        self.service=Service(cfg);self.service.dry_run=False;self.service.pose_dir=self.root
        self.session=self.service.postures;self.addCleanup(self.session.close)
        self.current={g:[0.]*len(s['joints']) for g,s in GROUPS.items()}
        self.current['left_arm'][0]=-.1
        self.state={'groups':{g:{'values_rad':list(q),'valid':True,'age_seconds':.01}
                              for g,q in self.current.items()},'grippers':{}}
        self.runtime=Mock(connected=True,config=self.service.config)
        self.runtime.snapshot.side_effect=lambda:copy.deepcopy(self.state)
        self.service.runtime=self.session.runtime=self.runtime
        self.session.moveit=Mock();self.session.prepare_manual=Mock()

    def test_single_axis_only_selected_id_original_speed_and_no_leg_coupling(self):
        self.state['groups']['leg']['valid']=False
        self.service.config['default_speed_rad_s']=.07
        result=self.service.post('/api/motion/joint/step',{'group':'left_arm','index':0,'delta_deg':-.5})
        self.assertTrue(result['sent'])
        commands=self.runtime.send.call_args.args[0]['topics']['/arm/cmd_pos']
        self.assertEqual(len(commands),1);self.assertEqual(commands[0]['name'],11)
        self.assertAlmostEqual(commands[0]['pos'],-.1-math.radians(.5))
        self.assertEqual(commands[0]['spd'],.07)
        self.session.prepare_manual.assert_called_once_with({'/arm/cmd_pos'})
        self.session.moveit.reach_joints_and_wait.assert_not_called()
        self.assertIsNone(self.session.thread)

    def test_whole_arm_keeps_other_arm_feedback_as_before(self):
        self.service.post('/api/motion/joint',{'group':'right_arm','values_deg':[2,0,0,0,0,0,0]})
        actual={c['name']:c['pos'] for c in self.runtime.send.call_args.args[0]['topics']['/arm/cmd_pos']}
        self.assertEqual(len(actual),14);self.assertAlmostEqual(actual[21],math.radians(2))
        self.assertEqual(actual[11],self.current['left_arm'][0])
        self.session.moveit.reach_joints_and_wait.assert_not_called()

    def test_head_not_blocked_by_unrelated_leg_fault(self):
        self.state['groups']['leg']['valid']=False
        self.service.post('/api/motion/joint/step',{'group':'head','index':1,'delta_deg':.5})
        plan=self.runtime.send.call_args.args[0]
        self.assertEqual(set(plan['topics']),{'/head/cmd_pos'})
        self.assertEqual([c['name'] for c in plan['topics']['/head/cmd_pos']],[2])

    def test_leg_keeps_original_direct_plan_and_pending_feedback(self):
        self.service.post('/api/motion/leg/step',{'index':0,'direction':1,'step_deg':3})
        commands=self.runtime.send.call_args.args[0]['topics']['/leg/cmd_pos']
        self.assertEqual([c['name'] for c in commands],[51,52])
        self.assertTrue(all(c['spd']==.02 for c in commands));self.assertTrue(self.service.leg_test.pending)
        self.session.moveit.reach_joints_and_wait.assert_not_called()

    def test_dry_run_does_not_switch_or_publish(self):
        self.service.dry_run=True
        result=self.service.post('/api/motion/joint/step',{'group':'left_arm','index':0,'delta_deg':-.5})
        self.assertFalse(result['sent']);self.runtime.send.assert_not_called()
        self.session.prepare_manual.assert_not_called()

    def test_original_bounds_and_requested_group_fault_reported(self):
        with self.assertRaisesRegex(ValueError,'超出'):
            self.service.post('/api/motion/joint/step',{'group':'head','index':0,'delta_deg':100})
        self.state['groups']['head'].update(valid=False,motors=[{'error':12832},{'error':0},{'error':0}])
        with self.assertRaisesRegex(ValueError,'ID 1 错误码 12832'):
            self.service.post('/api/motion/joint/step',{'group':'head','index':0,'delta_deg':.5})
        self.runtime.send.assert_not_called()

    def test_record_selected_groups_uses_feedback_not_target(self):
        self.service.post('/api/motion/joint/step',{'group':'left_arm','index':0,'delta_deg':-.5})
        self.state['groups']['leg']['valid']=False
        self.service.post('/api/poses/save',{'filename':'teaching','groups':['left_arm'],'include_grippers':False})
        self.assertEqual(json.loads((self.root/'teaching.json').read_text()),{'left_arm':self.current['left_arm']})

    def test_handoff_failure_does_not_publish(self):
        self.session.prepare_manual.side_effect=RuntimeError('controller switch failed')
        with self.assertRaisesRegex(RuntimeError,'switch failed'):
            self.service.post('/api/motion/joint/step',{'group':'head','index':0,'delta_deg':.5})
        self.runtime.send.assert_not_called()

    def test_raw_publisher_removed_before_planned_execution(self):
        arm,head=Mock(),Mock();self.runtime.publishers={'/arm/cmd_pos':arm,'/head/cmd_pos':head}
        self.session.prepare_planned({'/arm/cmd_pos'})
        self.runtime.node.destroy_publisher.assert_called_once_with(arm)
        self.assertEqual(self.runtime.publishers,{'/head/cmd_pos':head})


class OfficialHandoffTests(unittest.TestCase):
    def test_release_only_controllers_claiming_affected_joints(self):
        node=Mock();listing,switch=Mock(),Mock();node.create_client.side_effect=[listing,switch]
        arm=Mock();arm.name='moveit_left_arm_controller';arm.state='active';arm.claimed_interfaces=['shoulder_pitch_l_joint/position']
        head=Mock();head.name='moveit_head_controller';head.state='active';head.claimed_interfaces=['head_yaw_joint/position']
        listing.call_async.return_value=resolved(Mock(controller=[arm,head]))
        switch.call_async.return_value=resolved(Mock(ok=True))
        activate_controllers(node,set(),{'shoulder_pitch_l_joint'},{'moveit_timeout_s':5,'connect_timeout_s':1})
        request=switch.call_async.call_args.args[0]
        self.assertEqual(request.activate_controllers,[])
        self.assertEqual(request.deactivate_controllers,['moveit_left_arm_controller'])

    def test_output_uses_public_setbool_and_cleans_client(self):
        node=Mock();name='/EAIHardware/set_arm_enable'
        node.get_service_names_and_types.return_value=[(name,['std_srvs/srv/SetBool'])]
        client=node.create_client.return_value;client.call_async.return_value=resolved(Mock(success=True))
        hardware_output(node,{'arm'},False,{'hardware_node':'/EAIHardware','moveit_timeout_s':5})
        self.assertFalse(client.call_async.call_args.args[0].data)
        node.destroy_client.assert_called_once_with(client)

    def test_sim_without_real_output_service(self):
        node=Mock();node.get_service_names_and_types.return_value=[]
        hardware_output(node,{'arm'},True,{'hardware_node':'/EAIHardware','moveit_timeout_s':5})
        node.create_client.assert_not_called()
