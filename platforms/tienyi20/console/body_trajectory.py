"""Head/trunk replay via installed XARM trajectory controllers, never arm topics.

Saved legs are motor51/52. Controller trunk positions use model first/second.
The session owns node/executor; this stage owns its service/action clients.
"""
import threading

from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from controller_manager_msgs.srv import ListControllers, SwitchController
from rclpy.action import ActionClient
from rclpy.duration import Duration as RosDuration
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from std_srvs.srv import SetBool

from leg_coordinates import motors_to_model, validate_model
from postures import quintic


def wait_result(future, timeout):
    ready = threading.Event()
    future.add_done_callback(lambda _:ready.set())
    if not ready.wait(timeout):
        raise TimeoutError('XARM轨迹请求等待超时')
    return future.result()


def trajectories(stage, settings):
    result = {}
    count = max(1,len(stage['frames']))
    duration = stage['estimated_duration_s']
    for role, groups in [('head',{'head'}), ('trunk',{'waist','leg'})]:
        if not groups.intersection(stage['groups']):
            continue
        cfg = settings['body_controllers'][role]
        states = []
        for state in (stage['start'],stage['target']):
            first,second = motors_to_model(state['leg'])
            validate_model((first,second))
            states.append(dict(zip(['head_roll_joint','head_pitch_joint','head_yaw_joint',
                                    'first_leg_pitch_joint','second_leg_pitch_joint','waist_yaw_joint','waist_pitch_joint'],
                                   [*state['head'],first,second,*state['waist']])))
        trajectory = JointTrajectory(joint_names=cfg['joints'])
        for i in range(1,count+1):
            s,v,a = quintic(i/count)
            start = [states[0][n] for n in cfg['joints']]
            delta = [states[1][n]-q for n,q in zip(cfg['joints'],start)]
            ns = round(duration*i/count*1e9)
            trajectory.points.append(JointTrajectoryPoint(
                positions=[q+d*s for q,d in zip(start,delta)],
                velocities=[d*v/duration for d in delta],
                accelerations=[d*a/duration**2 for d in delta],
                time_from_start=Duration(sec=ns//1000000000,nanosec=ns%1000000000)))
        result[cfg['name']] = trajectory
    return result


def activate_controllers(node, names, joints, settings):
    clients = []
    timeout = settings['moveit_timeout_s']
    try:
        listing = node.create_client(ListControllers,'/controller_manager/list_controllers')
        clients.append(listing)
        if not listing.wait_for_service(timeout_sec=settings['connect_timeout_s']):
            raise RuntimeError('XARM controller_manager未就绪')
        controllers = wait_result(listing.call_async(ListControllers.Request()),timeout).controller
        active = {c.name for c in controllers if c.state=='active'}
        stop = [c.name for c in controllers if c.state=='active' and c.name not in names and
                any(interface.rsplit('/',1)[0] in joints for interface in c.claimed_interfaces)]
        start = [name for name in names if name not in active]
        if start or stop:
            switch = node.create_client(SwitchController,'/controller_manager/switch_controller')
            clients.append(switch)
            if not switch.wait_for_service(timeout_sec=settings['connect_timeout_s']):
                raise RuntimeError('XARM控制器切换服务未就绪')
            response = wait_result(switch.call_async(SwitchController.Request(
                activate_controllers=start,deactivate_controllers=stop,strictness=SwitchController.Request.STRICT,
                activate_asap=True,timeout=Duration(sec=int(timeout)))),timeout)
            if not response.ok:
                raise RuntimeError('XARM身体控制器切换失败')
    finally:
        for client in clients:
            node.destroy_client(client)


def hardware_output(node, groups, enabled, settings):
    """Switch official XARM command output, not a motor position/enable command."""
    services = dict(node.get_service_names_and_types())
    for group in sorted(groups):
        name = settings['hardware_node']+'/set_'+group+'_enable'
        if name not in services:
            continue  # GenericSystem simulation or legacy direct-only startup.
        client = node.create_client(SetBool,name)
        try:
            response = wait_result(client.call_async(SetBool.Request(data=enabled)),settings['moveit_timeout_s'])
            if not response.success:
                raise RuntimeError(name+': '+response.message)
        finally:
            node.destroy_client(client)


def execute_body(session, stage):
    node,settings = session.node,session.settings
    requests = trajectories(stage,settings)
    timeout = settings['moveit_timeout_s']
    clients,goals = [],[]
    try:
        activate_controllers(node,set(requests),{joint for t in requests.values() for joint in t.joint_names},settings)
        groups = {'head'} if 'head' in stage['groups'] else set()
        if {'waist','leg'} & set(stage['groups']):
            groups.update({'waist','leg'})
        hardware_output(node,groups,True,settings)
        stamp = (node.get_clock().now()+RosDuration(seconds=settings['body_start_delay_s'])).to_msg()
        for name,trajectory in requests.items():
            client = ActionClient(node,FollowJointTrajectory,'/'+name+'/follow_joint_trajectory')
            clients.append(client)
            if not client.wait_for_server(timeout_sec=settings['connect_timeout_s']):
                raise RuntimeError(name+' 轨迹Action未就绪')
            trajectory.header.stamp = stamp
            handle = wait_result(client.send_goal_async(FollowJointTrajectory.Goal(trajectory=trajectory)),timeout)
            if not handle.accepted:
                raise RuntimeError(name+' 拒绝身体轨迹')
            goals.append(handle)
            with session.lock:
                session.body_goals = list(goals)
                session.job['active_motion_stop_supported'] = True
        for handle in goals:
            if session.cancel.is_set():
                handle.cancel_goal_async()
            response = wait_result(handle.get_result_async(),timeout)
            if session.cancel.is_set() and response.status==GoalStatus.STATUS_CANCELED:
                continue
            if response.status!=GoalStatus.STATUS_SUCCEEDED or response.result.error_code!=0:
                raise RuntimeError('XARM身体轨迹失败: '+response.result.error_string)
    finally:
        for handle in goals:
            if not handle.status in (GoalStatus.STATUS_SUCCEEDED,GoalStatus.STATUS_CANCELED,GoalStatus.STATUS_ABORTED):
                handle.cancel_goal_async()
        with session.lock:
            session.body_goals = []
            session.job['active_motion_stop_supported'] = False
        for client in clients:
            if isinstance(client,ActionClient):
                client.destroy()
            else:
                node.destroy_client(client)
