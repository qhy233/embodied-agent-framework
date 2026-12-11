"""Offline Tianyi2 coupled-coordinate diagnostics; no ROS or hardware writes.

Evidence: installed XARM/libtianyi_hardware.so, tianyi2 branch, both
leg_state_callback() and write(). See LEG_COUPLING_20261028.md.
This module does not unlock GROUPS['leg'] or establish hardware readiness.
"""
import math

PROFILE_ID = 'tianyi2_coupled_v1'
MODEL_NAMES = ('first_leg_pitch_joint', 'second_leg_pitch_joint')
MODEL_LIMITS_DEG = ((-24., 52.), (-100., 29.))


def profile_schema():
    return {'id': PROFILE_ID, 'motor_ids': [51, 52], 'units': 'rad',
            'feedback_to_model': {'first_leg_pitch_joint': 'motor52', 'second_leg_pitch_joint': 'motor51 - motor52'},
            'model_to_command': {'motor51': 'first + second', 'motor52': 'first'},
            'model_limits_deg': dict(zip(MODEL_NAMES, MODEL_LIMITS_DEG))}


def pair(values):
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        raise ValueError('需要两个有限角度，单位 rad')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise ValueError('需要两个有限角度，单位 rad')
    return tuple(float(v) for v in values)


def motors_to_model(values):
    """[motor51, motor52] -> [first, second], radians; no extra sign flip."""
    m51, m52 = pair(values)
    return (m52, m51 - m52)


def model_to_motors(values):
    """[first, second] -> [motor51, motor52], radians."""
    first, second = pair(values)
    return (first + second, first)


def validate_model(values):
    q = pair(values)
    for name, v, (low, high) in zip(('first_leg_pitch_joint', 'second_leg_pitch_joint'), q, MODEL_LIMITS_DEG):
        if not math.radians(low) - 1e-7 <= v <= math.radians(high) + 1e-7:
            raise ValueError(f'{name} 模型角 {math.degrees(v):.4f}° 超出 [{low:g}, {high:g}]°')
    return q


def describe(values):
    m51, m52 = pair(values)
    q = motors_to_model((m51, m52))
    errors = []
    try:
        validate_model(q)
    except ValueError as exc:
        errors.append(str(exc))
    a, b = MODEL_LIMITS_DEG
    raw51 = (math.degrees(m52) + b[0], math.degrees(m52) + b[1])
    raw52 = (max(a[0], math.degrees(m51) - b[1]), min(a[1], math.degrees(m51) - b[0]))
    return {
        'mapping': 'tianyi2 XARM: first=motor52; second=motor51-motor52',
        'raw_motor_deg': {'51': math.degrees(m51), '52': math.degrees(m52)},
        'profile_id': PROFILE_ID,
        'model_deg': dict(zip(MODEL_NAMES, map(math.degrees, q))),
        'model_limits_deg': dict(zip(MODEL_NAMES, MODEL_LIMITS_DEG)),
        'model_within_limits': not errors,
        'errors': errors,
        'conditional_motor_ranges_deg': {'51_with_52_fixed': raw51, '52_with_51_fixed': raw52},
        'motion_enabled_by_this_module': False,
    }


def preview_raw_step(values, motor_id, delta_deg):
    """Compute diagnostics only; the result is deliberately not a ROS plan."""
    current = pair(values)
    if isinstance(motor_id, bool) or motor_id not in (51, 52):
        raise ValueError('只读预览的电机 ID 必须为 51 或 52')
    if isinstance(delta_deg, bool) or not isinstance(delta_deg, (int, float)) or not math.isfinite(delta_deg) or not 0 < abs(delta_deg) <= .1:
        raise ValueError('只读预览步长必须非零且不超过 0.1°')
    before = validate_model(motors_to_model(current))
    target = list(current)
    target[motor_id-51] += math.radians(delta_deg)
    after = validate_model(motors_to_model(target))
    return {
        'sent': False,
        'purpose': '离线联动坐标校验，不是已授权发送的运动计划',
        'motor_id': motor_id,
        'raw_target_rad': target,
        'model_delta_deg': [math.degrees(a-b) for a, b in zip(after, before)],
        'upper_body_pitch_change_deg_if_waist_fixed': math.degrees(target[0] - current[0]),
        'target_diagnostics': describe(target),
    }
