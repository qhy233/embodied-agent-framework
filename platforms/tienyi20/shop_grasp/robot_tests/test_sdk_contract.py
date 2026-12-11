"""Uses installed public SDK/ROS types, with the transport mocked; no robot commands."""
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

from controller_manager_msgs.msg import ControllerState
from controller_manager_msgs.srv import ListControllers
from std_srvs.srv import SetBool
from xrocs.common.data_type import PoseArray

from shop_grasp.robot import MoveItRobot


class SDKContractTests(unittest.TestCase):
    def setUp(self):
        self.settings=json.loads((Path(__file__).resolve().parents[1]/'config.json').read_text())
        self.points=[[.3,.2,.1,0.,0.,0.,1.]]

    def test_selected_arm_official_sdk_parameters(self):
        for arm,results in [('left',(1,None)),('right',(None,1))]:
            robot=MoveItRobot(arm,self.settings)
            robot.moveit=Mock()
            robot.moveit.reach_cartesian_and_wait.return_value=(True,results)
            robot.cartesian(self.points,mode='plan')
            kw=robot.moveit.reach_cartesian_and_wait.call_args.kwargs
            self.assertEqual(kw['group'],arm+'_arm')
            self.assertEqual(kw['mode'],'plan')
            self.assertTrue(kw['use_cartesian_path'])
            self.assertIsInstance(kw[arm+'_waypoints'],PoseArray)
            self.assertIsNone(kw[('right' if arm=='left' else 'left')+'_waypoints'])
            self.assertEqual(kw['vel_scale'],self.settings['moveit_velocity_scale'])
            self.assertEqual(kw['acc_scale'],self.settings['moveit_acceleration_scale'])

    def test_failed_or_unconfirmed_result_is_not_success(self):
        for result in [(False,(1,None)),(True,(0,None)),(True,(None,None))]:
            robot=MoveItRobot('left',self.settings)
            robot.moveit=Mock()
            robot.moveit.reach_cartesian_and_wait.return_value=result
            with self.assertRaises(RuntimeError):robot.cartesian(self.points,mode='plan_and_execute')
            robot.moveit.reach_cartesian_and_wait.assert_called_once()

    def test_cached_execute_mode_is_not_used(self):
        robot=MoveItRobot('left',self.settings)
        robot.moveit=Mock()
        with self.assertRaises(ValueError):robot.cartesian(self.points,mode='execute')
        robot.moveit.reach_cartesian_and_wait.assert_not_called()

    def test_foreign_controller_blocks_prepare_before_output_enable(self):
        robot=MoveItRobot('left',self.settings)
        left=ControllerState(name='moveit_left_arm_controller',state='active',required_command_interfaces=['a/position'])
        right=ControllerState(name='moveit_right_arm_controller',state='active',required_command_interfaces=['b/position'])
        other=ControllerState(name='other_task',state='active',claimed_interfaces=['a/position'])
        robot.call=Mock(return_value=ListControllers.Response(controller=[left,right,other]))
        # The web HTTP check is mocked; native ROS clients never exist in this test.
        with unittest.mock.patch('shop_grasp.robot.urllib.request.urlopen') as opened:
            opened.return_value.__enter__.return_value.read.return_value=json.dumps({
                'active_task':None,'state':{'power':{'age_seconds':0.,'is_power_on':True}}}).encode()
            with self.assertRaisesRegex(RuntimeError,'其它控制器'):robot.prepare()
        robot.call.assert_called_once()


if __name__=='__main__':unittest.main()
