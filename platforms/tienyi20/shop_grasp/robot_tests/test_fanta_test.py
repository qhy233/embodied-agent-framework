"""Operator script flow with mocked model/motion/network, no real commands."""
from pathlib import Path
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from shop_grasp.fanta_test import announce_step, main, run_stage, run_test


class OperatorTestTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output=Path(self.temp.name)/'report.json'
        self.settings={'moveit_velocity_scale':0.02}
        self.test={'product_id':3,'right_close_position':0.34}
        self.status={'dry_run':False,'motion_allowed':True,'gripper_settings':{'right':{'force':255,'speed':64}},
                     'state':{'grippers':{'right':{'position':0.01}}}}

    def run_case(self,execute,*,fail_plan=False):
        with patch('shop_grasp.fanta_test.observe_product',return_value={'status':'ok','wall_base_xyz_m':[.6,-.3,1.1]}), \
             patch('shop_grasp.fanta_test.web_status',return_value=self.status), \
             patch('shop_grasp.fanta_test.ShopGraspMotion') as factory, \
             patch('shop_grasp.fanta_test.close_right',return_value={'feedback':{'position':.34}}) as close:
            motion=factory.return_value
            motion.approach.return_value={'result':'test','surface_to_tcp_offset_m':.10,'forward_distance_m':.1}
            motion.withdraw.return_value={'result':'test'}
            ask=Mock()
            if fail_plan:
                motion.approach.side_effect=RuntimeError('plan failed')
                with self.assertRaisesRegex(RuntimeError,'plan failed'):
                    run_test(Mock(),self.settings,self.test,execute=execute,output=self.output,ask=ask)
                self.assertEqual(motion.approach.call_args.kwargs,{'plan_only':True})
                ask.assert_not_called();close.assert_not_called();motion.withdraw.assert_not_called()
                return
            result=run_test(Mock(),self.settings,self.test,execute=execute,output=self.output,ask=ask)
            if not execute:
                self.assertEqual(motion.approach.call_args.kwargs,{'plan_only':True})
                ask.assert_not_called();close.assert_not_called();motion.withdraw.assert_not_called()
                self.assertFalse(result['execution_requested'])
            else:
                self.assertEqual(ask.call_count,3)
                self.assertEqual(motion.approach.call_count,2)
                self.assertEqual(motion.approach.call_args.kwargs,{'execute':True})
                close.assert_called_once_with(self.settings,self.test)
                motion.withdraw.assert_called_once_with(execute=True)
                self.assertTrue(result['completed'])

    def test_default_only_plans(self):self.run_case(False)
    def test_execution_requires_each_operator_stage(self):self.run_case(True)
    def test_failed_preflight_never_closes_or_executes(self):self.run_case(True,fail_plan=True)

    def test_no_confirmation_flow_never_reads_stdin(self):
        with patch('shop_grasp.fanta_test.observe_product',return_value={'status':'ok','wall_base_xyz_m':[.6,-.3,1.1]}), \
             patch('shop_grasp.fanta_test.web_status',return_value=self.status), \
             patch('shop_grasp.fanta_test.ShopGraspMotion') as factory, \
             patch('shop_grasp.fanta_test.close_right',return_value={'feedback':{'position':.43}}) as close, \
             patch('builtins.input',side_effect=AssertionError('must not prompt')):
            motion=factory.return_value
            motion.approach.return_value={'surface_to_tcp_offset_m':.10,'forward_distance_m':.1}
            motion.withdraw.return_value={'executed':True}
            result=run_test(Mock(),self.settings,self.test,execute=True,output=self.output,ask=announce_step)
        self.assertTrue(result['completed'])
        close.assert_called_once()
        motion.withdraw.assert_called_once_with(execute=True)

    def test_sprite_cli_overrides_product_only_for_this_run(self):
        root=Path(self.temp.name)
        config=root/'test.json'
        original={'motion_config':'motion.json','product_id':3,'moveit_velocity_scale':.05,
                  'moveit_acceleration_scale':.0025,'moveit_timeout_s':240,'results_directory':'runs',
                  'right_close_position':.43}
        config.write_text(json.dumps(original))
        (root/'motion.json').write_text('{}')
        with patch('sys.argv',['test','--product-id','2','--execute','--no-confirm','--config',str(config)]), \
             patch('shop_grasp.fanta_test.MoveItRobot'),patch('shop_grasp.fanta_test.run_test') as run:
            main()
        self.assertEqual(run.call_args.args[2]['product_id'],2)
        self.assertEqual(run.call_args.args[2]['right_close_position'],.43)
        self.assertIs(run.call_args.kwargs['ask'],announce_step)
        self.assertEqual(json.loads(config.read_text())['product_id'],3)

    def test_baisuishan_overrides_closure_without_changing_other_products(self):
        root=Path(self.temp.name)
        config=root/'test.json'
        original={'motion_config':'motion.json','product_id':3,'moveit_velocity_scale':.05,
                  'moveit_acceleration_scale':.0025,'moveit_timeout_s':240,'results_directory':'runs',
                  'right_close_position':.43}
        config.write_text(json.dumps(original));(root/'motion.json').write_text('{}')
        with patch('sys.argv',['test','--product-id','5','--close-position','0.52','--execute',
                               '--no-confirm','--config',str(config)]), \
             patch('shop_grasp.fanta_test.MoveItRobot'),patch('shop_grasp.fanta_test.run_test') as run:
            main()
        self.assertEqual(run.call_args.args[2]['product_id'],5)
        self.assertEqual(run.call_args.args[2]['right_close_position'],.52)
        self.assertEqual(json.loads(config.read_text()),original)

    def test_all_and_approach_use_same_selection_in_preview(self):
        perception = {'status': 'ok', 'wall_base_xyz_m': [.6, -.3, 1.1]}
        robot = Mock()
        for stage in ('all', 'approach'):
            for side in ('left', 'right', 'center'):
                with self.subTest(stage=stage, side=side), \
                     patch('shop_grasp.fanta_test.observe_product', return_value=perception) as observe, \
                     patch('shop_grasp.fanta_test.web_status', return_value=self.status), \
                     patch('shop_grasp.fanta_test.ShopGraspMotion') as factory, \
                     patch('shop_grasp.fanta_test.close_right') as close:
                    motion = factory.return_value
                    motion.approach.return_value = {'surface_to_tcp_offset_m': .1, 'forward_distance_m': .1}
                    test = {'product_id': 1, 'target_side': side}
                    if stage == 'all':
                        result = run_test(robot, self.settings, test, execute=False, output=self.output)
                    else:
                        result = run_stage(stage, robot, self.settings, test, execute=False, output=self.output)
                    selection = {'target_side': side} if side != 'center' else {}
                    observe.assert_called_once_with(robot, self.settings, 1, **selection)
                    motion.approach.assert_called_once_with(perception, plan_only=True)
                    close.assert_not_called()
                    motion.withdraw.assert_not_called()
                    self.assertEqual(result['target_side'], side)

    def test_all_cli_uses_catalog_and_checks_missing_closure_before_motion(self):
        root = Path(self.temp.name)
        config = root / 'test.json'
        original = {'motion_config': 'motion.json', 'product_id': 3, 'moveit_velocity_scale': .05,
                    'moveit_acceleration_scale': .0025, 'moveit_timeout_s': 240, 'results_directory': 'runs',
                    'right_close_position': .43}
        config.write_text(json.dumps(original))
        catalog = root / 'products.json'
        catalog.write_text(json.dumps({'products': [{'product_id': 1},
                                                     {'product_id': 5, 'right_close_position': .52}]}))
        (root / 'motion.json').write_text(json.dumps({'product_detector_config': str(catalog)}))
        args = ['test', '--config', str(config), '--stage', 'all', '--target-side', 'left']
        with patch('shop_grasp.fanta_test.MoveItRobot') as robot, \
             patch('shop_grasp.fanta_test.run_test') as run:
            with patch('sys.argv', args + ['--product-id', '1', '--execute']):
                with self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)
            robot.assert_not_called()
            run.assert_not_called()
            with patch('sys.argv', args + ['--product-id', '5', '--execute']):
                main()
            self.assertEqual(run.call_args.args[2]['target_side'], 'left')
            self.assertEqual(run.call_args.args[2]['right_close_position'], .52)
