"""Coupled leg motion plans bounded by the documented model joint ranges.

The dedicated manual endpoint sends both motor targets. No homing or zeroing.
"""
import math
import time
from core import fresh_group, number
from leg_coordinates import motors_to_model, validate_model, MODEL_NAMES, MODEL_LIMITS_DEG

STEP_DEG = 3.
SPEED_RAD_S = .02
SETTLE_TOL_DEG = .02
TIMEOUT_SECONDS = 8.
INTERVAL_SECONDS = 1.


def validate_plan(plan, state, config):
    meta = plan.get('leg_test')
    if not config.get('allow_leg_test') or not isinstance(meta, dict):
        raise ValueError('腿部控制未启用或目标缺少耦合换算信息')
    if set(plan['topics']) != {'/leg/cmd_pos'} or plan.get('grippers'):
        raise ValueError('腿部控制不能混入其他部位或夹爪命令')
    commands = plan['topics']['/leg/cmd_pos']
    if [c['name'] for c in commands] != [51, 52]:
        raise ValueError('腿部控制必须同时明确 51/52 目标')
    q = fresh_group(state, 'leg', config['max_state_age_seconds'])
    validate_model(motors_to_model(q))
    target = [number(c['pos'], '腿部目标') for c in commands]
    validate_model(motors_to_model(target))
    start = meta.get('start_rad')
    validate_model(motors_to_model(start))
    step = number(meta.get('step_deg'), '腿部步长')
    if step <= 0:
        raise ValueError('腿部步长必须大于 0')
    limit = math.radians(step) + 1e-7
    if any(abs(a-b) > limit for a,b in zip(start, target)):
        raise ValueError('腿部目标与请求步长不一致')
    for c in commands:
        if not 0 < number(c['spd'], '腿部速度') <= SPEED_RAD_S:
            raise ValueError('腿部控制速度不得超过 0.02 rad/s')
        if not 0 < number(c['cur'], '腿部电流字段') <= config['current_limits_a']['leg']:
            raise ValueError('腿部控制电流字段无效')
    return target


class LegTestSession:
    def __init__(self, enabled=False):
        self.enabled = enabled
        self.pending = None
        self.last_sent = None
        self.last_result = None
        self.error = None

    def update(self, state, now=None):
        now = time.monotonic() if now is None else now
        if self.pending:
            group = state['groups']['leg']
            age = group.get('age_seconds')
            vals = group.get('values_rad')
            valid = (group.get('valid') and age is not None and 0 <= age <= 1 and
                     isinstance(vals, list) and len(vals) == 2 and all(math.isfinite(v) for v in vals))
            if valid and max(abs(a-b) for a,b in zip(vals, self.pending['target_rad'])) <= math.radians(SETTLE_TOL_DEG):
                self.last_result = '已到位（编码器反馈）'
                self.pending = None
            elif now - self.pending['sent_monotonic'] >= self.pending['timeout_seconds']:
                self.error = f"腿部目标在 {self.pending['timeout_seconds']:.1f} 秒内未到位或反馈失效，请检查反馈"
                self.last_result = '未到位，检查目标'
                self.pending = None
        return {'enabled': self.enabled, 'step_deg': STEP_DEG, 'speed_rad_s': SPEED_RAD_S,
                'model_limits_deg': dict(zip(MODEL_NAMES,MODEL_LIMITS_DEG)),
                'pending': bool(self.pending),
                'cooldown': self.last_sent is not None and now-self.last_sent < INTERVAL_SECONDS,
                'last_result': self.last_result, 'error': self.error}

    def plan(self, index, direction, state, config, now=None, step_deg=.1):
        now = time.monotonic() if now is None else now
        self.update(state, now)
        if not self.enabled:
            raise ValueError('本次启动未开放腿部控制')
        if self.error:
            raise ValueError(self.error)
        if self.pending or (self.last_sent is not None and now-self.last_sent < INTERVAL_SECONDS):
            raise ValueError('请等待上次腿部点动到位，每次至少间隔 1 秒')
        if isinstance(index, bool) or not isinstance(index, int) or index not in (0,1) or isinstance(direction, bool) or not isinstance(direction, int) or direction not in (-1,1):
            raise ValueError('腿部索引为 0/1，方向为 -1/+1')
        step_deg = number(step_deg, '腿部控制步长')
        if step_deg <= 0:
            raise ValueError('腿部步长必须大于 0')
        current = fresh_group(state, 'leg', config['max_state_age_seconds'])
        validate_model(motors_to_model(current))
        target = list(current)
        target[index] += math.radians(direction*step_deg)
        plan = {'topics': {'/leg/cmd_pos': [
            {'name': motor, 'pos': pos, 'spd': SPEED_RAD_S, 'cur': config['current_limits_a']['leg']}
            for motor,pos in zip((51,52),target)]}, 'grippers': {},
            'units': {'pos': 'rad', 'spd': 'rad/s', 'cur': 'A'},
            'leg_test': {'start_rad': list(current), 'requested_id': 51+index, 'step_deg': step_deg}}
        validate_plan(plan, state, config)
        return plan

    def record_sent(self, plan, now=None):
        now = time.monotonic() if now is None else now
        self.last_sent = now
        commands = plan['topics']['/leg/cmd_pos']
        travel_s = max(abs(c['pos']-q)/c['spd'] for c,q in zip(commands,plan['leg_test']['start_rad']))
        self.pending = {'target_rad': [c['pos'] for c in commands], 'sent_monotonic': now,
                        'timeout_seconds': max(TIMEOUT_SECONDS,travel_s+TIMEOUT_SECONDS)}
        self.last_result = '已发送，等待到位'
