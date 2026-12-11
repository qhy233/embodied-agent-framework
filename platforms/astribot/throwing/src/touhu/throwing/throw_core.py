"""Deterministic throwing state machine; no SDK, network, threads or wall clock."""
from __future__ import annotations
from dataclasses import dataclass
import math


def finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{label} must be a finite number')
    return float(value)


def swing_progress(t, curve):
    """Normalized position; trapezoid uses 10% acceleration/deceleration ramps."""
    t=max(0.,min(1.,t))
    if curve == 'smoothstep':
        return t*t*(3-2*t)
    ramp=.1
    if t < ramp:
        return t*t/(2*ramp*(1-ramp))
    if t > 1-ramp:
        return 1-(1-t)**2/(2*ramp*(1-ramp))
    return (t-ramp/2)/(1-ramp)


def swing_peak_factor(curve):
    return 1.5 if curve == 'smoothstep' else 1/.9


@dataclass(frozen=True)
class ThrowProfile:
    pitch_joint: int = 0
    yaw_joint: int = 1
    elbow_joint: int = 3
    pitch_sign: float = 1.0
    yaw_sign: float = 1.0
    aim_mode: str = 'joint'
    aim_speed: float = 0.2
    aim_range: float = 0.25
    deadzone: float = 0.12
    elbow_delta: float = -1.0
    windup_delta: float = 0.0
    windup_s: float = 2.0
    settle_s: float = 0.5
    swing_s: float = 0.3
    swing_curve: str = 'smoothstep'
    release_delay_s: float = 0.220
    release_position: float = 100.0
    final_hold_s: float = 0.3
    input_timeout_s: float = 0.35
    max_tick_gap_s: float = 0.06
    arrow_ttl_s: float = 120.0
    rate_hz: float = 100.0

    def __post_init__(self):
        joints = (self.pitch_joint, self.yaw_joint, self.elbow_joint)
        if any(type(i) is not int or not 0 <= i < 7 for i in joints) or len(set(joints)) != 3:
            raise ValueError('shoulder/elbow indices must be three distinct integers in [0,6]')
        for name, value in vars(self).items():
            if name not in {'pitch_joint', 'yaw_joint', 'elbow_joint', 'swing_curve', 'aim_mode'}:
                finite(value, name)
        if self.aim_mode not in ('joint','cartesian'):
            raise ValueError('invalid aim mode')
        if self.swing_curve not in ('smoothstep', 'trapezoid'):
            raise ValueError('invalid swing curve')
        if self.pitch_sign not in (-1, 1) or self.yaw_sign not in (-1, 1):
            raise ValueError('axis signs must be -1 or 1')
        if not (0 < self.aim_speed <= 0.5 and 0 < self.aim_range <= 0.5 and 0 <= self.deadzone < 0.5):
            raise ValueError('invalid aiming envelope')
        if not (0 < abs(self.elbow_delta) <= 1.5 and abs(self.windup_delta) <= 0.8):
            raise ValueError('invalid elbow excursion')
        if not (0.2 <= self.swing_s <= 3 and 0 < self.release_delay_s < self.swing_s):
            raise ValueError('release must occur strictly within swing')
        if not (0.5 <= self.windup_s <= 5 and 0 <= self.settle_s <= 2 and 0.1 <= self.final_hold_s <= 2):
            raise ValueError('invalid segment duration')
        if not (20 <= self.rate_hz <= 200 and 2/self.rate_hz <= self.max_tick_gap_s <= 0.2):
            raise ValueError('invalid control rate/deadline')
        if not (0.1 <= self.input_timeout_s <= 1 and 0.2 <= self.arrow_ttl_s <= 120):
            raise ValueError('invalid freshness deadline')


ACTIVE = {'aiming', 'windup', 'settling', 'swing', 'final_hold'}


class ThrowController:
    def __init__(self, profile, joints, gripper, lower, upper, velocity, now):
        self.p = profile
        for vector in (joints, lower, upper, velocity):
            if len(vector) != 7:
                raise ValueError('right arm requires 7 joints')
            for x in vector:
                finite(x, 'joint data')
        if any(lo >= hi or v <= 0 for lo, hi, v in zip(lower, upper, velocity)):
            raise ValueError('invalid robot limits')
        self.q = list(joints)
        self.base = list(joints)
        self.lower, self.upper, self.velocity = lower, upper, velocity
        self.gripper = finite(gripper, 'gripper')
        self.status, self.reason = 'aiming', ''
        self.released = False
        self.release_elapsed_s = None
        self.arrow = True
        self.arrow_at = now
        self.last_input = now
        self.last_tick = now
        self.x = self.y = 0.0
        self.enabled = False
        self.neutral_seen = False
        self.previous_trigger = False
        self.pending_fire = False
        self.phase_at = now
        self.start = self.target = list(joints)
        self._check_pose(self.q)

    def _check_pose(self, q):
        if any(not lo <= v <= hi for v, lo, hi in zip(q, self.lower, self.upper)):
            raise ValueError('trajectory exceeds current joint limits')

    def _check_segment(self, a, b, duration, curve='smoothstep'):
        self._check_pose(a)
        self._check_pose(b)
        # Check the analytic peak derivative of the selected position curve.
        if any(swing_peak_factor(curve) * abs(y-x) / duration > v for x, y, v in zip(a, b, self.velocity)):
            raise ValueError('trajectory exceeds current joint velocity limits')

    def set_arrow(self, present, now):
        self.arrow, self.arrow_at = present, now
        if not present and not self.released:
            self.abort('no_arrow')

    def feed(self, x, y, enabled, trigger, connected, now):
        self.last_input = now
        if not connected:
            self.abort('controller_disconnected')
            return
        if not trigger:
            self.neutral_seen = True
        if trigger and not self.previous_trigger and self.neutral_seen and enabled and self.status == 'aiming':
            self.pending_fire = True
        self.previous_trigger = trigger
        self.x, self.y, self.enabled = x, y, enabled

    def abort(self, reason):
        if self.status in ACTIVE:
            self.status, self.reason = 'aborted', reason
            self.pending_fire = False

    def _fire(self, now):
        self.start = list(self.q)  # Preserve BOTH shoulder offsets; never use foreign absolute poses.
        self.windup = list(self.q)
        self.windup[self.p.elbow_joint] += self.p.windup_delta
        self.finish = list(self.q)
        self.finish[self.p.elbow_joint] += self.p.elbow_delta
        self._check_segment(self.windup, self.finish, self.p.swing_s, self.p.swing_curve)
        if self.p.windup_delta:
            self._check_segment(self.start, self.windup, self.p.windup_s)
            self.target, self.status = self.windup, 'windup'
        else:
            self.target, self.status = self.finish, 'swing'
        self.phase_at = now

    def tick(self, now):
        if self.status not in ACTIVE:
            return None
        dt = now-self.last_tick
        self.last_tick = now
        if dt < 0 or dt > self.p.max_tick_gap_s:
            self.abort('control_deadline_missed')
        elif now-self.last_input > self.p.input_timeout_s:
            self.abort('input_timeout')
        elif not self.released and (not self.arrow or now-self.arrow_at > self.p.arrow_ttl_s):
            self.abort('arrow_missing_or_stale')
        elif self.status != 'aiming' and not self.enabled:
            self.abort('enable_released')
        if self.status not in ACTIVE:
            return None
        if self.status == 'aiming':
            if self.enabled and self.p.aim_mode=='joint':
                for axis, idx, sign in ((self.y,self.p.pitch_joint,self.p.pitch_sign),(self.x,self.p.yaw_joint,self.p.yaw_sign)):
                    value = 0 if abs(axis) <= self.p.deadzone else math.copysign((abs(axis)-self.p.deadzone)/(1-self.p.deadzone), axis)
                    lo=max(self.lower[idx], self.base[idx]-self.p.aim_range)
                    hi=min(self.upper[idx], self.base[idx]+self.p.aim_range)
                    self.q[idx]=max(lo,min(hi,self.q[idx]+value*sign*min(self.p.aim_speed,self.velocity[idx])*dt))
            if self.pending_fire:
                self.pending_fire = False
                if self.enabled:
                    self._fire(now)
            return self.q[:], self.gripper
        elapsed = now-self.phase_at
        if self.status in {'windup','swing'}:
            duration = self.p.windup_s if self.status == 'windup' else self.p.swing_s
            s = swing_progress(elapsed/duration, self.p.swing_curve if self.status == 'swing' else 'smoothstep')
            self.q = [a+(b-a)*s for a,b in zip(self.start,self.target)]
            if self.status == 'swing' and not self.released and elapsed + 1e-9 >= self.p.release_delay_s:
                self.gripper = self.p.release_position
                self.released = True
                self.release_elapsed_s = elapsed  # Command schedule, NOT measured physical release.
                self.arrow = False
            if elapsed >= duration:
                self.status = 'settling' if self.status == 'windup' else 'final_hold'
                self.phase_at = now
        elif self.status == 'settling' and elapsed >= self.p.settle_s:
            self.start, self.target = self.windup[:], self.finish[:]
            self.status, self.phase_at = 'swing', now
        elif self.status == 'final_hold' and elapsed >= self.p.final_hold_s:
            self.status = 'done'
        return self.q[:], self.gripper

    def snapshot(self):
        return dict(status=self.status,reason=self.reason,joints=self.q[:],
                    shoulder_offset=[self.q[self.p.pitch_joint]-self.base[self.p.pitch_joint],self.q[self.p.yaw_joint]-self.base[self.p.yaw_joint]],
                    arrow_present=self.arrow,release_command_issued=self.released,
                    release_command_elapsed_s=self.release_elapsed_s)
