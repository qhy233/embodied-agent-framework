"""Check isolated stage targets and absence of unintended subsequent stages."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from shop_grasp.fanta_test import run_stage
from shop_grasp.tests.test_motion import FakeRobot


class StageTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out=Path(self.temp.name)/'report.json'
        root=Path(__file__).resolve().parents[1]
        self.cfg=json.loads((root/'config.json').read_text())
        self.test=json.loads((root/'fanta_test.json').read_text())
        self.robot=FakeRobot()
        self.robot.arm='right'

    def test_lift_only_is_four_point_five_cm_up_without_retreat_or_gripper(self):
        start=self.robot.current.copy()
        with patch('shop_grasp.fanta_test.close_right') as close:
            result=run_stage('lift',self.robot,self.cfg,self.test,execute=True,output=self.out,ask=Mock())
            close.assert_not_called()
        np.testing.assert_allclose(self.robot.current[:3,3]-start[:3,3],[0,0,.045],atol=1e-12)
        self.assertEqual([v['mode'] for v in self.robot.calls],['plan','plan_and_execute'])
        self.assertEqual(result['result']['stage'],'lift')

    def test_retreat_only_keeps_current_height(self):
        self.robot.current[2,3]+=.045
        start=self.robot.current.copy()
        run_stage('retreat',self.robot,self.cfg,self.test,execute=True,output=self.out,ask=Mock())
        np.testing.assert_allclose(self.robot.current[:3,3]-start[:3,3],[-.16,0,0],atol=1e-12)
        self.assertEqual([v['mode'] for v in self.robot.calls],['plan','plan_and_execute'])

    def test_lift_preview_does_not_prepare_or_execute(self):
        run_stage('lift',self.robot,self.cfg,self.test,execute=False,output=self.out)
        self.assertEqual(self.robot.prepared,0)
        self.assertEqual([v['mode'] for v in self.robot.calls],['plan'])

    def test_close_uses_no_robot_or_arm_movement(self):
        with patch('shop_grasp.fanta_test.web_status',return_value={'gripper_settings':{'right':{'force':255}}}), \
             patch('shop_grasp.fanta_test.close_right',return_value={'feedback':{'position':.34}}) as close:
            run_stage('close',None,self.cfg,self.test,execute=True,output=self.out,ask=Mock())
            close.assert_called_once_with(self.cfg,self.test)
