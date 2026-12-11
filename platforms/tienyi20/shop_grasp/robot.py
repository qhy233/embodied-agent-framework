"""Installed official MoveIt SDK and live TF; no raw motor or gripper commands."""
import json
from threading import Event, Thread
import time
import urllib.request

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from controller_manager_msgs.srv import ListControllers, SwitchController
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from std_srvs.srv import SetBool
from tf2_ros import Buffer, TransformException, TransformListener
from xrocs.common.data_type import Coordinate, PoseArray, Rotation
from xrocs.entity.robot.TienKung3.tienkung3_mc.tienkung3_mc_moveit_ros2 import TienKung3MoveitControllerRos2
from cm_msgs.srv import CommonStreamRos2

from .geometry import transform


class MoveItRobot:
    def __init__(self, arm, settings):
        if arm not in ('left', 'right'):
            raise ValueError('arm 必须是 left 或 right')
        if settings['planning_frame'] != 'waist_pitch_link':
            raise ValueError('此安装版 SDK 的 WAIST_BASE 对应 waist_pitch_link')
        self.arm, self.settings = arm, settings
        self.context = self.node = self.executor = self.worker = self.listener = None
        self.counter = time.time_ns() % 1_000_000_000

    def __enter__(self):
        self.context = Context()
        rclpy.init(context=self.context, signal_handler_options=SignalHandlerOptions.NO)
        try:
            self.node = rclpy.create_node('shop_grasp_'+self.arm, context=self.context)
            self.buffer = Buffer()
            self.listener = TransformListener(self.buffer, self.node, spin_thread=False)
            self.executor = SingleThreadedExecutor(context=self.context)
            self.executor.add_node(self.node)
            self.worker = Thread(target=self.executor.spin, daemon=True)
            self.worker.start()
            for name in ('/joint_space_control', '/dual_arm_waypoints'):
                client = self.node.create_client(CommonStreamRos2, name)
                try:
                    if not client.wait_for_service(timeout_sec=self.settings['service_timeout_s']):
                        raise RuntimeError(name+' 未就绪；先按现有 run.sh 启动正式 MoveIt')
                finally:
                    self.node.destroy_client(client)
            self.moveit = TienKung3MoveitControllerRos2(self.node)
            return self
        except BaseException:
            self.close()
            raise

    def call(self, service_type, name, request):
        client = self.node.create_client(service_type, name)
        try:
            if not client.wait_for_service(timeout_sec=self.settings['service_timeout_s']):
                raise RuntimeError(name+' 不可用')
            future = client.call_async(request)
            done = Event()
            future.add_done_callback(lambda _:done.set())
            if not done.wait(self.settings['service_timeout_s']):
                raise TimeoutError(name+' 未确认完成；不自动重发')
            return future.result()
        finally:
            self.node.destroy_client(client)

    def matrix(self, target, source):
        return np.asarray(self.matrix_sample(target,source)['matrix'])

    def matrix_sample(self, target, source, *, newer_than=None):
        """Fresh latest TF with its native stamp; optionally await a newer sample."""
        if target == source:
            return {'matrix':np.eye(4).tolist(),'stamp_ns':0,'age_seconds':0.}
        deadline = time.monotonic()+self.settings['tf_timeout_s']
        while True:
            try:
                value = self.buffer.lookup_transform(target, source, Time())
            except TransformException:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.02)
                continue
            stamp = value.header.stamp.sec*1_000_000_000 + value.header.stamp.nanosec
            age = (self.node.get_clock().now().nanoseconds-stamp)/1e9
            if stamp and not 0 <= age <= self.settings['tf_max_age_s']:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f'TF {target} <- {source} 等待刷新超时，当前数据年龄 {age:.3f}s，'
                                       f'允许 {self.settings["tf_max_age_s"]:.1f}s')
                time.sleep(0.02)
                continue
            if newer_than is not None and stamp <= newer_than:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f'TF {target} <- {source} 未收到采图后的新反馈')
                time.sleep(0.02)
                continue
            p, q = value.transform.translation, value.transform.rotation
            return {'matrix':transform([p.x,p.y,p.z], [q.x,q.y,q.z,q.w]).tolist(),
                    'stamp_ns':stamp,'age_seconds':age}

    def snapshot(self, input_frame):
        base, plan = self.settings['base_frame'], self.settings['planning_frame']
        base_plan = self.matrix(base, plan)
        return {'base_tcp':self.matrix(base, self.settings['tcp_frames'][self.arm]).tolist(),
                'base_input':self.matrix(base, input_frame).tolist(),
                'plan_base':np.linalg.inv(base_plan).tolist()}

    def inspect(self):
        states = self.call(ListControllers, '/controller_manager/list_controllers', ListControllers.Request())
        enabled = self.call(SetBool, self.settings['hardware_node']+'/get_arm_enable', SetBool.Request())
        sdk_pose = self.moveit.get_left_tcp_pose() if self.arm == 'left' else self.moveit.get_right_tcp_pose()
        return {'arm':self.arm, 'snapshot':self.snapshot(self.settings['base_frame']),
                'sdk_tcp_waist_pitch':None if sdk_pose is None else sdk_pose.get_xyz_m_xyzw_ndarray().tolist(),
                'arm_output_enabled':enabled.success,
                'controllers':{c.name:c.state for c in states.controller},
                'raw_arm_publishers':[p.node_name for p in self.node.get_publishers_info_by_topic('/arm/cmd_pos')]}

    def prepare(self):
        # Read the existing Web owner's state; never stop another process or alter current limits.
        with urllib.request.urlopen(self.settings['web_status_url'], timeout=self.settings['service_timeout_s']) as response:
            status = json.load(response)
        if status['active_task'] is not None:
            raise RuntimeError('前端已有运动任务；不能同时运行商超动作')
        power = status['state']['power']
        if power.get('age_seconds',99)>2 or power.get('is_estop') or power.get('is_remote_estop') or not power.get('is_power_on'):
            raise RuntimeError('当前急停/电源反馈不满足运动条件')
        states = self.call(ListControllers, '/controller_manager/list_controllers', ListControllers.Request()).controller
        by_name = {c.name:c for c in states}
        names = self.settings['controllers']
        joints = {i.rsplit('/',1)[0] for name in names for i in by_name[name].required_command_interfaces}
        conflicts = [c.name for c in states if c.state=='active' and c.name not in names
                     and any(i.rsplit('/',1)[0] in joints for i in c.claimed_interfaces)]
        if conflicts:
            raise RuntimeError('其它控制器占用手臂: '+', '.join(conflicts))
        activate = [name for name in names if by_name[name].state!='active']
        if activate:
            request = SwitchController.Request(activate_controllers=activate,
                strictness=SwitchController.Request.STRICT,
                timeout=Duration(sec=int(self.settings['service_timeout_s'])))
            if not self.call(SwitchController,'/controller_manager/switch_controller',request).ok:
                raise RuntimeError('官方手臂控制器未成功激活')
        result = self.call(SetBool, self.settings['hardware_node']+'/set_arm_enable', SetBool.Request(data=True))
        if not result.success:
            raise RuntimeError(result.message)

    def cartesian(self, waypoints, *, mode):
        if mode not in ('plan', 'plan_and_execute'):
            raise ValueError('本模块只规划当前目标，不执行历史缓存轨迹')
        self.counter += 1
        points = PoseArray(waypoints, coordinate_system_type=Coordinate.CoordinateSystem.WAIST_BASE,
                           rotation_form_type=Rotation.FormType.XYZW)
        overall, results = self.moveit.reach_cartesian_and_wait(
            group=self.arm+'_arm', mode=mode, use_cartesian_path=True,
            left_motion_id=self.counter if self.arm=='left' else None,
            right_motion_id=self.counter if self.arm=='right' else None,
            left_waypoints=points if self.arm=='left' else None,
            right_waypoints=points if self.arm=='right' else None,
            vel_scale=self.settings['moveit_velocity_scale'],
            acc_scale=self.settings['moveit_acceleration_scale'], timeout=self.settings['moveit_timeout_s'])
        selected = results[0] if self.arm=='left' else results[1]
        if not overall or selected != 1:
            raise RuntimeError(f'官方 MoveIt {mode} 未成功: overall={overall}, results={results}')
        return {'mode':mode, 'overall_ok':bool(overall), 'arm_result':int(selected)}

    def close(self):
        if self.executor is not None:
            self.executor.shutdown()
        if self.worker is not None:
            self.worker.join()
        if self.listener is not None:
            self.listener.unregister()
        if self.node is not None:
            self.node.destroy_node()
        if self.context is not None:
            self.context.shutdown()

    def __exit__(self, *_):
        # The external official controller continues holding; no disable/return motion.
        self.close()
