"""Synchronous adapter for an existing robot worker; never constructs a robot.

Copy embedded_throw.py, cartesian_aim.py, throw_core.py and an __init__.py into
one package; only Python standard library is needed. All internal imports are relative.

Example inside an existing 100 Hz worker (no robot/thread/SDK construction here)::

    profile = ThrowProfile(aim_mode='cartesian', elbow_delta=-math.radians(75),
        swing_s=.3, swing_curve='trapezoid', release_delay_s=.220,
        release_position=0)  # Native MuJoCo: 0=open; public SDK: 100=open.
    session = EmbeddedThrowSession(profile, actual_q7, actual_grip_scalar,
        lower7, upper7, velocity7, time.monotonic(), pose=actual_pose7,
        arrow_present=True, evidence_timeout_s=.5)
    # Every tick; pose7 = [x,y,z,qx,qy,qz,qw], metres in fixed chassis frame.
    # Positive input x means right (-chassis Y), y means up (+chassis Z).
    session.feed(x, y, enable, trigger, connected, input_monotonic_timestamp)
    session.set_arrow(present, evidence_monotonic_timestamp)
    command = session.step(time.monotonic(), joints=actual_q7, pose=actual_pose7)
    # command is None (terminal/abort), or one of:
    # {'kind':'cartesian', 'pose':[...7...], 'gripper':closed_value, 'dt':.01}
    # {'kind':'joint', 'joints':[...7...], 'gripper':value, 'dt':.01}
    # Cartesian: owner invokes official WBC, holds depth/orientation and grip.
    # Joint: owner writes right-arm q plus gripper in one command.
    # On None/error/cancel: owner holds current q, does NOT open the gripper.
    # On done: retain final q and released grip, do not return to ready.

First provide a trigger=False packet, then a new press. Trigger while moving is
ignored, not queued; center axes and wait for snapshot()['aim_ready'], then press.
set_arrow timestamps must be evidence capture times, not restamped stale data.
Stop the pickup controller/monitor before creating this session. Never fixture,
teleport, replace the arrow, reset simulator state or acquire another lease.
The 15 cm constraint applies only to pre-throw adjustment, not the swing.

The owner supplies continuous feedback from the SAME robot/arrow, applies returned
commands, and holds current joints on abort/error. It retains its lease throughout.
"""
from .cartesian_aim import CartesianAim
from .throw_core import ThrowController


class EmbeddedThrowSession:
    def __init__(self,profile,joints,gripper,lower,upper,velocity,now,*,pose=None,
                 arrow_present=True,evidence_timeout_s=.5):
        self.core=ThrowController(profile,joints,gripper,lower,upper,velocity,now)
        self.aim=None
        if profile.aim_mode=='cartesian':
            if pose is None:raise ValueError('WBC末端调整需要实际末端反馈')
            self.aim=CartesianAim(pose,joints,now)
        self.evidence_timeout_s=evidence_timeout_s
        self.evidence_at=now
        self.core.set_arrow(arrow_present,now)

    def feed(self,x,y,enabled,trigger,connected,now):
        self.core.feed(x,y,enabled,trigger,connected,now)

    def set_arrow(self,present,now):
        self.evidence_at=now
        self.core.set_arrow(present,now)

    def abort(self,reason='operator_stop'):
        self.core.abort(reason)

    def step(self,now,*,joints=None,pose=None):
        c=self.core;target=None
        if not c.released and self.evidence_timeout_s is not None and now-self.evidence_at>self.evidence_timeout_s:
            c.abort('arrow_evidence_timeout')
        try:
            if self.aim is not None and c.status=='aiming':
                if joints is None or pose is None:raise ValueError('末端调整缺少实际反馈')
                fresh=now-c.last_input<=c.p.input_timeout_s
                target=self.aim.update(pose,joints,c.x,c.y,c.enabled and fresh,now,c.p.deadzone)
                c._check_pose(joints)
                c.q=joints[:]
                if c.pending_fire and not self.aim.ready:c.pending_fire=False
            result=c.tick(now)
        except Exception:
            c.abort('aim_or_trajectory_error')
            raise
        if result is None:return None
        if self.aim is not None and c.status=='aiming':
            return dict(kind='cartesian',pose=target,gripper=c.gripper,dt=1/c.p.rate_hz)
        return dict(kind='joint',joints=result[0],gripper=result[1],dt=1/c.p.rate_hz)

    def snapshot(self):
        state=self.core.snapshot()
        if self.aim is not None:
            state.update(self.aim.snapshot())
            if self.core.status!='aiming':state.update(aim_ready=False,aim_message='末端调整已结束')
        return state
