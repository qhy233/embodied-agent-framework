"""Validated 2.0 Pro command construction; importing this module never touches ROS."""
import math
import re
from pathlib import Path

# Motor IDs / limits: supplied ROS2 SDK, 2026-05-21. Waist yaw uses the
# intersection with the installed xRocs controller's narrower lower limit.
GROUPS = {
    'head': {'title': '头部 3 关节', 'topic': 'head', 'joints': [
        ['横滚 Roll', 1, -26, 26], ['俯仰 Pitch', 2, -25, 25], ['偏航 Yaw', 3, -90, 90]]},
    'left_arm': {'title': '左臂 7 关节', 'topic': 'arm', 'joints': [
        ['肩俯仰', 11, -170, 170], ['肩横滚', 12, -15, 150], ['肩偏航', 13, -170, 170],
        ['肘俯仰', 14, -150, 15], ['腕偏航', 15, -170, 170], ['腕俯仰', 16, -45, 60], ['腕横滚', 17, -95, 75]]},
    'right_arm': {'title': '右臂 7 关节', 'topic': 'arm', 'joints': [
        ['肩俯仰', 21, -170, 170], ['肩横滚', 22, -150, 15], ['肩偏航', 23, -170, 170],
        ['肘俯仰', 24, -150, 15], ['腕偏航', 25, -170, 170], ['腕俯仰', 26, -45, 60], ['腕横滚', 27, -75, 95]]},
    'waist': {'title': '腰部 2 关节', 'topic': 'waist', 'joints': [
        ['腰偏航', 31, -160, 180], ['腰俯仰', 32, -45, 120]]},
    'leg': {'title': '腿部 2 关节', 'topic': 'leg', 'joints': [
        ['髋控制量', 51, None, None], ['膝控制量', 52, None, None]]},
}
GROUPS['leg']['blocked_reason'] = '51/52 实机反馈是耦合控制量；常规腿部原始单轴/整组接口禁用，请使用腿部联动控制的 ± 按钮'

def number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} 必须是有限数值')
    return float(value)

def battery_motion_percent(battery):
    age = number(battery.get('age_seconds'), '电池反馈时间')
    if not 0 <= age <= 3:
        raise ValueError('电池反馈超时')
    working = battery.get('working')
    if working == 1:
        percent = battery.get('master_percent')
    elif working == 16:
        percent = battery.get('little_percent')
    elif working == 0:
        # This robot reports working=0; use its master-battery telemetry.
        # Charging, idle current and low charge do not gate application commands.
        voltage = number(battery.get('master_voltage'), '主电池电压')
        number(battery.get('master_current'), '主电池电流')
        if voltage <= 0:
            raise ValueError('主电池电压无效')
        percent = battery.get('master_percent')
    else:
        raise ValueError('当前供电电池未确认')
    percent = number(percent, '电池电量')
    if not 0 <= percent <= 100:
        raise ValueError('电池电量数据无效')
    return percent

def vector(value, count, name):
    if not isinstance(value, list) or len(value) != count:
        raise ValueError(f'{name} 必须包含 {count} 个数值')
    return [number(v, name) for v in value]

def pose_path(root, name):
    if not isinstance(name, str) or not re.fullmatch(r'[\w\-\u4e00-\u9fff]{1,80}\.json', name):
        raise ValueError('文件名仅允许中英文、数字、下划线、短横线，扩展名为 .json')
    target = (Path(root) / name).resolve()
    if target.parent != Path(root).resolve():
        raise ValueError('文件路径超出 poses 目录')
    return target

def fresh_group(state, group, max_age=1.0):
    item = state.get('groups', {}).get(group, {})
    age = item.get('age_seconds')
    faults = [f"ID {motor[1]} 错误码 {row['error']}" for motor,row in zip(GROUPS[group]['joints'],item.get('motors',[])) if row.get('error')]
    if faults:
        raise ValueError(f"{GROUPS[group]['title']} 电机报错：" + '、'.join(faults))
    if age is None or age > max_age or not item.get('valid'):
        raise ValueError(f'{GROUPS[group]["title"]} 缺少有效实时反馈或数据超过 {max_age} 秒')
    return vector(item.get('values_rad'), len(GROUPS[group]['joints']), group)

def build_joint_target(group, index, target_rad, state, config):
    if group not in GROUPS:
        raise ValueError('未知关节组')
    spec = GROUPS[group]
    if spec.get('blocked_reason'):
        raise ValueError(spec['blocked_reason'])
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(spec['joints']):
        raise ValueError('关节索引无效')
    fresh_group(state, group, config['max_state_age_seconds'])
    target = number(target_rad, '目标角度')
    label, motor, low, high = spec['joints'][index]
    if not math.radians(low)-1e-7 <= target <= math.radians(high)+1e-7:
        raise ValueError(f'{label} / ID {motor} 目标 {math.degrees(target):.3f}° 超出 [{low}, {high}]°；请朝范围内点动')
    speed = number(config['default_speed_rad_s'], '速度')
    if not 0 < speed <= config['max_speed_rad_s']:
        raise ValueError('点动速度配置无效')
    return {'topics': {'/'+spec['topic']+'/cmd_pos': [
        {'name': motor, 'pos': target, 'spd': speed, 'cur': config['current_limits_a'][spec['topic']]}]},
        'grippers': {}, 'units': {'pos': 'rad', 'spd': 'rad/s', 'cur': 'A'}}

def build_pose(pose, state, config):
    if not isinstance(pose, dict) or not pose:
        raise ValueError('位姿必须是非空 JSON 对象')
    unknown = set(pose) - (set(GROUPS) | {'left_hand', 'right_hand', 'speed'})
    if unknown:
        raise ValueError(f'2.0 不支持这些位姿字段: {", ".join(sorted(unknown))}；height/pitch 不能沿用 2.5 的映射')
    speeds = pose.get('speed', {})
    if not isinstance(speeds, dict) or set(speeds) - set(GROUPS):
        raise ValueError('speed 必须是关节组到速度的对象')
    if set(speeds) - set(pose):
        raise ValueError('speed 中的关节组必须同时提供目标角度')
    plan = {'topics': {}, 'grippers': {}, 'units': {'pos': 'rad', 'spd': 'rad/s', 'cur': 'A'}}
    targets = {g: pose[g] for g in GROUPS if g in pose}
    for group in targets:
        if GROUPS[group].get('blocked_reason'):
            raise ValueError(GROUPS[group]['blocked_reason'])
    # The arm topic contains both arms: explicitly hold the unspecified side.
    if ('left_arm' in targets) != ('right_arm' in targets):
        other = 'right_arm' if 'left_arm' in targets else 'left_arm'
        targets[other] = fresh_group(state, other, config['max_state_age_seconds'])
    for group, raw in targets.items():
        spec = GROUPS[group]
        values = vector(raw, len(spec['joints']), group)
        fresh_group(state, group, config['max_state_age_seconds'])
        speed = speeds.get(group, config['default_speed_rad_s'])
        speed = vector(speed, len(values), 'speed') if isinstance(speed, list) else [number(speed, 'speed')] * len(values)
        commands = []
        for value, spd, (label, motor, low, high) in zip(values, speed, spec['joints']):
            if not math.radians(low) - 1e-7 <= value <= math.radians(high) + 1e-7:
                raise ValueError(f'{group} {label} / ID {motor} 超出 [{low}, {high}]°')
            if not 0 < spd <= config['max_speed_rad_s']:
                raise ValueError(f'速度必须在 (0, {config["max_speed_rad_s"]}] rad/s')
            commands.append({'name': motor, 'pos': value, 'spd': spd, 'cur': config['current_limits_a'][spec['topic']]})
        plan['topics'].setdefault('/' + spec['topic'] + '/cmd_pos', []).extend(commands)
    for side in ('left', 'right'):
        key = side + '_hand'
        if key in pose:
            value = vector(pose[key], 1, key)[0]
            if not 0 <= value <= 1:
                raise ValueError('夹爪位置须在 0–1 之间')
            cfg = config['grippers'][side]
            plan['grippers'][side] = {'target_joint': value, 'speed': cfg['speed'], 'force': cfg['force']}
    if not plan['topics'] and not plan['grippers']:
        raise ValueError('位姿没有动作字段')
    return plan
