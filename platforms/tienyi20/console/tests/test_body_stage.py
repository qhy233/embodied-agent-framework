"""Body trajectories are constructed offline; no nodes or hardware."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from body_trajectory import trajectories
from core import GROUPS
from postures import PosturePlanner
from runtime import Runtime
from server import ROOT


class BodyStageTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.settings=json.loads((ROOT/'postures.json').read_text())
        self.settings['aliases']={}
        self.current={g:[0.]*len(spec['joints']) for g,spec in GROUPS.items()}
        self.target={'head':[.01,.02,.03],'waist':[.04,.05],'leg':[-.6,.7]}
        (Path(self.temp.name)/'body.json').write_text(json.dumps(self.target))
        self.planner=PosturePlanner(self.settings,self.temp.name)

    def test_head_order_and_trunk_motor_model_conversion(self):
        stage=self.planner.plan(self.current,file='body.json')['stages'][0]
        result=trajectories(stage,self.settings)
        self.assertEqual(list(result['moveit_head_controller'].points[-1].positions),[.03,.02,.01])
        values=result['moveit_trunk_controller'].points[-1].positions
        for actual,expected in zip(values,[.7,-1.3,.05,.04]):self.assertAlmostEqual(actual,expected)
        self.assertFalse(any('arm' in name for name in result))

    def test_trajectory_ends_at_rest_with_monotonic_time(self):
        stage=self.planner.plan(self.current,file='body.json')['stages'][0]
        for trajectory in trajectories(stage,self.settings).values():
            self.assertTrue(all(v==0. for v in trajectory.points[-1].velocities))
            self.assertTrue(all(v==0. for v in trajectory.points[-1].accelerations))
            stamps=[p.time_from_start.sec*1000000000+p.time_from_start.nanosec for p in trajectory.points]
            self.assertTrue(all(a<b for a,b in zip(stamps,stamps[1:])))

    def test_invalid_leg_model_is_rejected_before_any_action(self):
        stage=self.planner.plan(self.current,file='body.json')['stages'][0]
        stage['target']['leg']=[0.,2.]
        with self.assertRaises(ValueError):trajectories(stage,self.settings)

    def test_saved_hands_are_separate_and_use_current_force(self):
        runtime=Runtime(json.loads((ROOT/'config.json').read_text()));runtime.send=Mock()
        runtime.send_saved_hands({'left':[.6]})
        plan=runtime.send.call_args.args[0]
        self.assertEqual(plan['topics'],{})
        self.assertEqual(plan['grippers']['left']['force'],runtime.config['grippers']['left']['force'])
