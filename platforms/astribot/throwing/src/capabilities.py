"""Single-thread SDK boundary. No robot imports or construction in mock mode."""
from __future__ import annotations
import threading

PARTS = ['astribot_arm_right', 'astribot_gripper_right']


class MockRobot:
    def __init__(self):
        self.owner=threading.get_ident()
        self.joints=[0.5,-0.5,0.5,1.4,0,0,0]
        self.gripper=20.0
        self.history=[]
        self.pose=[.4,-.2,1.2,0.,0.,0.,1.]

    def check_thread(self):
        if threading.get_ident()!=self.owner:
            raise RuntimeError('SDK accessed outside owning worker')

    def connect(self, profile):
        self.check_thread()
        return self.joints[:],self.gripper,[-1.606,-1.539,-0.741,-0.052,-2.09,-0.76,-1.477],[3.158,0.192,2.331,2.574,2.108,0.757,1.447],[3,3,3,5,10,5,5]

    def write(self, q, grip, dt):
        self.check_thread();self.joints=q[:];self.gripper=grip;self.history.append((q[:],grip))

    def aim_feedback(self):
        self.check_thread()
        return self.joints[:],self.gripper,self.pose[:]

    def write_cartesian(self,pose,grip,dt):
        self.check_thread()
        # UI/state-machine stub only, not a WBC or kinematics simulation.
        self.joints[0]+=pose[2]-self.pose[2]
        self.joints[1]+=pose[1]-self.pose[1]
        self.pose=pose[:];self.gripper=grip

    def hold(self):
        self.check_thread()

    def close(self):
        self.check_thread()


class RealRobot:
    def __init__(self, config):
        self.config=config
        self.owner=threading.get_ident()
        self.robot=None
        self.acquired=False

    def before_connect(self):
        pass

    def check_thread(self):
        if threading.get_ident()!=self.owner:
            raise RuntimeError('SDK accessed outside owning worker')

    def connect(self, profile):
        self.check_thread()
        self.before_connect()
        import os
        if os.environ.get('ROBOT_TYPE') != 'T1':
            raise ValueError('real mode requires explicit ROBOT_TYPE=T1')
        from astribot_sdk import Astribot
        # Installed SDK constructor implicitly calls self.acquire_control(). Scope
        # that first call too, so it cannot acquire the base/left arm/gripper.
        class RightArmOnly(Astribot):
            def acquire_control(self, objects=None, priority=2, sub_priority=0, reason='touhu_throw'):
                chosen=PARTS if objects is None else objects
                if set(chosen)-set(PARTS):
                    raise ValueError('throw adapter cannot acquire unrelated body parts')
                return super().acquire_control(objects=chosen,priority=priority,sub_priority=sub_priority,reason=reason)
        self.robot=RightArmOnly(freq=profile.rate_hz,node_name='touhu_throw',remote_wbc=True)
        ret=self.robot.acquire_control(objects=PARTS,priority=2,reason='touhu shoulder aim and throw')
        if not isinstance(ret,dict) or ret.get('granted') is not True:
            raise RuntimeError(f'right arm/gripper control denied: {ret}')
        self.acquired=True
        positions=self.robot.get_current_joints_position(PARTS)
        lower,upper=self.robot.get_joints_position_limit(PARTS)
        velocity=self.robot.get_joints_velocity_limit([PARTS[0]])[0]
        envelope=self.config['start_envelope_rad']
        if len(positions[0]) != 7 or (not getattr(self,'preparing',False) and any(not lo <= q <= hi for q,(lo,hi) in zip(positions[0],envelope))):
            raise ValueError('current right-arm pose is outside calibrated throwing start envelope')
        if len(positions)!=2 or len(positions[1])!=1:
            raise ValueError('expected T1 7-joint arm and 1-joint gripper')
        if not lower[1][0] <= profile.release_position <= upper[1][0]:
            raise ValueError('release gripper position outside actual limits')
        return positions[0],positions[1][0],lower[0],upper[0],velocity

    def write(self,q,grip,dt):
        self.check_thread()
        # Arm + gripper travel in the same nonblocking command. Avoid a blocking
        # open_effector() call delaying the 100-Hz throwing trajectory.
        self.robot.set_joints_position(PARTS,[q,[grip]],control_way='direct',use_wbc=False,add_default_torso=False,dt=dt)

    def aim_feedback(self):
        self.check_thread()
        joints=self.robot.get_current_joints_position(PARTS)
        pose=self.robot.get_current_cartesian_pose([PARTS[0]],frame='chassis')
        if len(joints)!=2 or len(joints[0])!=7 or len(joints[1])!=1 or len(pose)!=1:
            raise ValueError('SDK末端/关节反馈维度错误')
        return joints[0],joints[1][0],pose[0]

    def write_cartesian(self,pose,grip,dt):
        self.check_thread()
        # Nonblocking WBC target, right arm only. No automatic torso target.
        self.robot.set_cartesian_pose([PARTS[0]],[pose],control_way='direct',
            use_wbc=True,add_default_torso=False,dt=dt)
        self.robot.set_joints_position([PARTS[1]],[[grip]],control_way='direct',
            use_wbc=False,add_default_torso=False,dt=dt)

    def hold(self):
        self.check_thread()
        if self.robot and self.acquired:
            positions=self.robot.get_current_joints_position(PARTS)
            self.robot.set_joints_position(PARTS,positions,control_way='filter',use_wbc=False,add_default_torso=False)

    def close(self):
        self.check_thread()
        if self.robot:
            try:
                if self.robot.release_control(objects=PARTS) is not True:
                    raise RuntimeError('SDK did not confirm right-arm control release')
            finally:
                self.robot.shutdown()


class SimulationRobot(RealRobot):
    """Same SDK control path, only after local Link simulator identity proof."""
    def __init__(self, config, preparing=False):
        super().__init__(config)
        from src.simulation import SimulationGuard
        self.guard=SimulationGuard()
        self.preparing=preparing
        self.evidence={}

    def before_connect(self):
        import os
        if os.environ.get('ASTRIBOT_ON_SIMULATION_MODE'):
            raise ValueError('App终端不要source仿真env.sh；SDK必须走Mock RK的Link服务')
        self.evidence=self.guard.verify(read_state=True)

    def write(self,q,grip,dt):
        self.guard.check_live()
        return super().write(q,grip,dt)

    def hold(self):
        if self.acquired:
            self.guard.check_live()
        return super().hold()

    def feedback(self):
        self.check_thread()
        return self.robot.get_current_joints_position(PARTS)

    def aim_feedback(self):
        self.guard.check_live()
        return super().aim_feedback()

    def write_cartesian(self,pose,grip,dt):
        self.guard.check_live()
        return super().write_cartesian(pose,grip,dt)
