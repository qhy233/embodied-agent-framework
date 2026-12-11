"""Two explicit tasks: approach, or lift then withdraw. Never operates grippers."""
import numpy as np

from .geometry import approach_geometry, check_arrival, check_body_fixed, observation, pose, withdrawal_geometry


class ShopGraspMotion:
    def __init__(self, robot, settings):
        self.robot = robot
        self.settings = settings

    def move_stage(self, label, target_base, locked):
        before = self.robot.snapshot(self.settings['base_frame'])
        check_body_fixed(locked['plan_base'], before['plan_base'], self.settings)
        waypoint = pose(np.asarray(before['plan_base']) @ target_base)
        result = self.robot.cartesian([waypoint], mode='plan_and_execute')
        after = self.robot.snapshot(self.settings['base_frame'])
        check_body_fixed(locked['plan_base'], after['plan_base'], self.settings)
        errors = check_arrival(target_base, after['base_tcp'], self.settings)
        return {'stage':label, 'result':result, 'target_base':pose(target_base),
                'actual_base':pose(np.asarray(after['base_tcp'])), **errors}

    def approach(self, perception, *, execute=False, plan_only=False):
        if execute and plan_only:
            raise ValueError('execute 与 plan_only 不能同时指定')
        target = observation(perception)
        snapshot = self.robot.snapshot(target['frame_id'])
        geometry = approach_geometry(target, snapshot, self.settings)
        report = {'task':'approach', 'arm':self.robot.arm, 'executed':False,
                  'base_frame':self.settings['base_frame'], 'planning_frame':self.settings['planning_frame'],
                  'object_base_xyz_m':geometry['object_base_xyz_m'],
                  'forward_distance_m':geometry['forward_distance_m'],
                  'surface_to_tcp_offset_m':geometry['surface_to_tcp_offset_m'],
                  'stages':[{'stage':name, 'target_base':pose(geometry[name])} for name in ('align','grasp')],
                  'gripper_command_sent':False}
        if plan_only or execute:
            waypoints = [pose(np.asarray(snapshot['plan_base']) @ geometry[name]) for name in ('align','grasp')]
            report['planning_result'] = self.robot.cartesian(waypoints, mode='plan')
        if execute:
            self.robot.prepare()
            report['stages'] = [self.move_stage('align', geometry['align'], snapshot)]
            report['stages'].append(self.move_stage('grasp', geometry['grasp'], snapshot))
            report['executed'] = True
        return report

    def withdraw(self, *, execute=False, plan_only=False):
        if execute and plan_only:
            raise ValueError('execute 与 plan_only 不能同时指定')
        snapshot = self.robot.snapshot(self.settings['base_frame'])
        geometry = withdrawal_geometry(snapshot['base_tcp'], self.settings)
        report = {'task':'withdraw', 'arm':self.robot.arm, 'executed':False,
                  'base_frame':self.settings['base_frame'], 'planning_frame':self.settings['planning_frame'],
                  'stages':[{'stage':name, 'target_base':pose(geometry[name])} for name in ('lift','retreat')],
                  'gripper_command_sent':False}
        if plan_only or execute:
            waypoints = [pose(np.asarray(snapshot['plan_base']) @ geometry[name]) for name in ('lift','retreat')]
            report['planning_result'] = self.robot.cartesian(waypoints, mode='plan')
        if execute:
            self.robot.prepare()
            report['stages'] = [self.move_stage('lift', geometry['lift'], snapshot)]
            # Preserve the actually achieved height instead of descending to the nominal height.
            after_lift = self.robot.snapshot(self.settings['base_frame'])
            retreat = np.asarray(after_lift['base_tcp']).copy()
            retreat[:3, 3] += self.settings['retreat_m'] * np.asarray(geometry['retreat_axis_base'])
            report['stages'].append(self.move_stage('retreat', retreat, snapshot))
            report['executed'] = True
        return report
