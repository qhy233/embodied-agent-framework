"""One official MoveIt client and asynchronous posture/TCP jobs.

Owns only its ROS context/node. Body and hand actions use the shared Runtime.
"""
import copy
import json
from pathlib import Path
import threading
import time
import traceback
import uuid

from xrocs.common.data_type import Joints, PoseArray, Coordinate, Rotation
import rclpy
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from cm_msgs.srv import CommonStreamRos2
from xrocs.entity.robot.TienKung3.tienkung3_mc.tienkung3_mc_moveit_ros2 import TienKung3MoveitControllerRos2

from core import GROUPS, fresh_group

from postures import PosturePlanner
from tcp_motion import tcp_request
from body_trajectory import execute_body, activate_controllers, hardware_output


class PostureSession:
    def __init__(self, settings_path, pose_dir, runtime=None):
        self.settings_path = Path(settings_path)
        self.pose_dir = Path(pose_dir)
        self.settings = json.loads(self.settings_path.read_text())
        self.planner = PosturePlanner(self.settings,self.pose_dir)
        self.runtime = runtime
        self.moveit = None
        self.node = None
        self.context = None
        self.executor = None
        self.spin_thread = None
        self.lock = threading.RLock()
        self.cancel = threading.Event()
        self.thread = None
        self.job = None
        self.body_goals = []

    def connect(self):
        with self.lock:
            if self.moveit is not None:
                return
            self.runtime.connect()
            self.context = Context()
            rclpy.init(context=self.context)
            self.node = rclpy.create_node('tienyi20_moveit', context=self.context)
            self.executor = SingleThreadedExecutor(context=self.context)
            try:
                # Fail promptly instead of entering the SDK's unbounded startup wait.
                for name in ('/joint_space_control','/dual_arm_waypoints'):
                    client = self.node.create_client(CommonStreamRos2,name)
                    try:
                        if not client.wait_for_service(timeout_sec=self.settings['connect_timeout_s']):
                            raise RuntimeError(name+' 未就绪，请先运行 ./run.sh 启动正式MoveIt')
                    finally:
                        self.node.destroy_client(client)
                self.moveit = TienKung3MoveitControllerRos2(self.node)
                self.executor.add_node(self.node)
                self.spin_thread = threading.Thread(target=self.executor.spin, daemon=True)
                self.spin_thread.start()
            except BaseException:
                self.close()
                raise

    def snapshot(self):
        state = self.runtime.snapshot()
        return {g:fresh_group(state,g,self.runtime.config['max_state_age_seconds']) for g in GROUPS}

    def planner_status(self):
        node = self.node if self.node is not None else (self.runtime.node if self.runtime is not None else None)
        services = dict(node.get_service_names_and_types()) if node is not None else {}
        scene = 'moveit_msgs/srv/GetPlanningScene' in services.get('/get_planning_scene',[])
        joint = 'cm_msgs/srv/CommonStreamRos2' in services.get('/joint_space_control',[])
        cartesian = 'cm_msgs/srv/CommonStreamRos2' in services.get('/dual_arm_waypoints',[])
        controllers = [*self.settings['arm_controllers'].values(),*self.settings['body_controllers'].values()]
        actions = all('control_msgs/action/FollowJointTrajectory_SendGoal' in services.get(
            '/'+cfg['name']+'/follow_joint_trajectory/_action/send_goal',[]) for cfg in controllers)
        return {'connected':self.moveit is not None,
                'planning_scene_service':scene, 'joint_service':joint, 'cartesian_service':cartesian,
                'trajectory_controllers':actions, 'ready':scene and joint and cartesian and actions}

    def submit(self, *, alias=None, file=None):
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                raise RuntimeError("姿态任务正在运行")
            if self.moveit is None:
                raise RuntimeError("请连接 xrocs 姿态执行器")
            plan = self.planner.plan(self.snapshot(),alias=alias,file=file)
            return self.start_job(plan, alias or plan["file"], self.planner.preview(plan))

    def prepare_manual(self, topics):
        if not topics:
            return
        # Releasing output does not disconnect MoveIt or change motor targets.
        node = self.node if self.node is not None else self.runtime.node
        services = dict(node.get_service_names_and_types()) if node is not None else {}
        if '/controller_manager/list_controllers' not in services:
            return
        joints = set()
        if '/arm/cmd_pos' in topics:
            for cfg in self.settings['arm_controllers'].values():
                joints.update(cfg['joints'])
        if '/head/cmd_pos' in topics:
            joints.update(self.settings['body_controllers']['head']['joints'])
        if {'/waist/cmd_pos','/leg/cmd_pos'} & topics:
            joints.update(self.settings['body_controllers']['trunk']['joints'])
        activate_controllers(node,set(),joints,self.settings)
        hardware_output(node,{t.split('/')[1] for t in topics},False,self.settings)

    def prepare_planned(self, topics):
        # Persistent raw publishers make official hardware yield output.
        for topic in topics:
            publisher = self.runtime.publishers.pop(topic,None)
            if publisher is not None:
                self.runtime.node.destroy_publisher(publisher)


    def tcp_feedback(self):
        moveit = self.moveit
        result = {}
        for side, pose in [('left', moveit.get_left_tcp_pose()), ('right', moveit.get_right_tcp_pose())]:
            if pose is not None:
                values = pose.get_xyz_m_xyzw_ndarray()
                result[side] = {'xyz_mm':(values[:3]*1000).tolist(), 'quaternion':values[3:].tolist(),
                                'reference_frame':'waist_pitch_link', 'backend':'xrocs_moveit'}
        return result

    def preview_tcp(self, side, delta_mm, coordinate_frame):
        request = tcp_request(side, delta_mm, coordinate_frame, self.settings)
        if self.moveit is None:
            return request
        moveit = self.moveit
        pose = moveit.get_left_tcp_pose() if side == 'left' else moveit.get_right_tcp_pose()
        if pose is None:
            raise RuntimeError('官方TCP变换暂不可用，请检查TF和XARM')
        return tcp_request(side, delta_mm, coordinate_frame, self.settings, pose)

    def submit_tcp(self, side, delta_mm, coordinate_frame, *, planning_only=False):
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                raise RuntimeError('MoveIt任务正在运行')
            if self.moveit is None:
                raise RuntimeError('请先连接MoveIt执行器')
            request = self.preview_tcp(side, delta_mm, coordinate_frame)
            request['mode'] = 'plan' if planning_only else 'plan_and_execute'
            plan = {'stages':[{'kind':'tcp','request':request}], 'hands':{},
                    'planning_only':planning_only}
            return self.start_job(plan, side + (' TCP仅规划' if planning_only else ' TCP'), request)

    def start_job(self, plan, title, public):
        # Caller holds the session lock. Both routes share one worker and official MoveIt client.
        self.cancel.clear()
        self.job = {'id':uuid.uuid4().hex, 'title':title, 'alias':plan.get('alias'),
                    'file':plan.get('file'), 'state':'running', 'stage':0,
                    'stage_count':len(plan['stages']), 'body_sample':0, 'error':None,
                    'cancel_requested':False, 'active_motion_stop_supported':False,
                    'planning_only':plan.get('planning_only',False), 'plan':public,
                    'started_at':time.time(), 'ended_at':None}
        self.thread = threading.Thread(target=self.run,args=(plan,),daemon=True)
        self.thread.start()
        return copy.deepcopy(self.job)

    def run(self, plan):
        try:
            moveit = self.moveit
            for index,stage in enumerate(plan["stages"]):
                if self.cancel.is_set():
                    break
                with self.lock:
                    self.job["stage"] = index+1
                    self.job["stage_kind"] = stage["kind"]
                    self.job["body_sample"] = 0
                if stage['kind'] in ('arms','tcp') and not self.planner_status()['planning_scene_service']:
                    raise RuntimeError('正式MoveIt /get_planning_scene 服务未就绪；不使用轻量规划器或直接关节发送作为回退')
                if stage['kind']=='arms' or (stage['kind']=='tcp' and stage['request']['mode']!='plan'):
                    self.runtime.check_motion({'topics':{},'grippers':{}})
                    self.prepare_planned({'/arm/cmd_pos'})
                    cfg = self.settings['arm_controllers']
                    activate_controllers(self.node,{c['name'] for c in cfg.values()},
                                         {joint for c in cfg.values() for joint in c['joints']},self.settings)
                    hardware_output(self.node,{'arm'},True,self.settings)
                if stage["kind"] == "arms":
                    request = stage["moveit"]
                    result = moveit.reach_joints_and_wait(
                        motion_mode="dual_arm",
                        left_target_joints=Joints(request["left_target_joints"],num_of_dofs=7),
                        right_target_joints=Joints(request["right_target_joints"],num_of_dofs=7),
                        vel_scale=request["vel_scale"],acc_scale=request["acc_scale"],
                        timeout=request["timeout"])
                    # SDK returns bool; consume its result without convergence polling.
                    if not result:
                        raise RuntimeError("xrocs MoveIt 关节任务返回 False")
                elif stage['kind'] == 'tcp':
                    request = stage['request']
                    waypoints = PoseArray([request['target_xyzw_m']],
                        coordinate_system_type=Coordinate.CoordinateSystem.WAIST_BASE,
                        rotation_form_type=Rotation.FormType.XYZW)
                    overall, (left, right) = moveit.reach_cartesian_and_wait(
                        group=request['group'], mode=request['mode'], use_cartesian_path=True,
                        left_motion_id=(int(self.job['id'][:8],16)&0x7fffffff) if request['side']=='left' else None,
                        right_motion_id=(int(self.job['id'][:8],16)&0x7fffffff) if request['side']=='right' else None,
                        left_waypoints=waypoints if request['side']=='left' else None,
                        right_waypoints=waypoints if request['side']=='right' else None,
                        vel_scale=request['vel_scale'], acc_scale=request['acc_scale'],
                        timeout=request['timeout'])
                    with self.lock:
                        self.job['result'] = {'overall_ok':overall,'left':left,'right':right}
                    # Installed SDK returns integer report codes (1/0), despite bool annotations.
                    if not overall or (left if request['side']=='left' else right) != 1:
                        raise RuntimeError(f'xrocs MoveIt TCP未确认成功: overall={overall}, left={left}, right={right}')
                else:
                    self.runtime.check_motion({'topics':{},'grippers':{}})
                    topics = {'/head/cmd_pos'} if 'head' in stage['groups'] else set()
                    if {'waist','leg'} & set(stage['groups']):
                        topics.update({'/waist/cmd_pos','/leg/cmd_pos'})
                    self.prepare_planned(topics)
                    execute_body(self,stage)
            if not self.cancel.is_set() and plan["hands"]:
                self.runtime.send_saved_hands(plan["hands"])
            with self.lock:
                self.job["state"] = "cancelled" if self.cancel.is_set() else ('planned' if plan.get('planning_only') else "completed")
        except Exception as error:
            # Worker boundary exposes the failed job and full traceback to the UI.
            details = traceback.format_exc()
            traceback.print_exc()
            with self.lock:
                self.job["state"] = "failed"
                self.job["error"] = str(error)
                self.job["traceback"] = details
        finally:
            with self.lock:
                self.job["ended_at"] = time.time()

    def close(self):
        self.cancel.set()
        for handle in self.body_goals:
            handle.cancel_goal_async()
        if self.thread:
            self.thread.join()
        if self.executor is not None:
            self.executor.shutdown()
        if self.spin_thread is not None:
            self.spin_thread.join()
        if self.node is not None:
            self.node.destroy_node()
        if self.context is not None:
            self.context.shutdown()
        self.moveit = None
        self.node = self.context = self.executor = self.spin_thread = None
