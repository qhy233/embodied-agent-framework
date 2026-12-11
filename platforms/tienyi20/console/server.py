#!/usr/bin/env python3
"""Local browser console for Tianyi 2.0 Pro. Starts with hardware writes locked."""
import argparse
import copy
import json
import math
import mimetypes
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from core import GROUPS, build_pose, build_joint_target, fresh_group, number, pose_path, vector
from runtime import Runtime
from posture_session import PostureSession
from postures import PosturePlanner
from leg_test import LegTestSession, STEP_DEG
from leg_coordinates import PROFILE_ID, profile_schema, describe as describe_leg

ROOT = Path(__file__).resolve().parent

class DemoRuntime(Runtime):
    """Explicit offline UI fixture. Never imports ROS or opens a robot socket."""
    def connect(self):
        self.connected = True
    def snapshot(self):
        if self.connected:
            now = time.monotonic()
            for group, spec in GROUPS.items():
                stamp, motors = self.samples.setdefault(spec['topic'], (now, {}))
                for _, motor, _, _ in spec['joints']:
                    motors[motor] = dict(pos=0., speed=0., current=0., temperature=25., error=0)
                self.samples[spec['topic']] = (now, motors)
        return super().snapshot()
    def disconnect(self):
        self.connected = False; self.samples.clear()
    def start_cameras(self):
        return ['离线演示没有相机']
    def send(self, plan):
        raise ValueError('离线演示禁止发送硬件命令')

class Service:
    def __init__(self, config, allow_motion=True, demo=False, allow_leg_test=True, config_path=None):
        self.config = copy.deepcopy(config)
        self.config_path = Path(config_path).resolve() if config_path is not None else None
        self.demo = demo
        self.allow_motion = bool(allow_motion and not demo)
        if allow_leg_test and self.config.get('leg_profile') != PROFILE_ID:
            raise ValueError('腿部控制配置不匹配，必须明确选择 ' + PROFILE_ID)
        self.config['allow_leg_test'] = bool(allow_leg_test)
        self.leg_test = LegTestSession(bool(allow_leg_test))
        self.dry_run = True
        self.runtime = (DemoRuntime if demo else Runtime)(self.config)
        self.lock = threading.RLock()
        self.logs = deque(maxlen=150)
        self.last_task = None
        self.last_plan = None
        self.json_motion = None
        self.pose_dir = ROOT / 'poses'
        self.pose_dir.mkdir(exist_ok=True)
        self.postures = PostureSession(ROOT / self.config['postures_file'], self.pose_dir, self.runtime)
        self.log('2.0 Pro 控制台已启动；Dry run 开启，真实运动' + ('可在网页关闭 Dry run 后使用' if self.allow_motion else '已禁用'))

    def log(self, message):
        self.logs.append({'time': time.strftime('%H:%M:%S'), 'message': str(message)})

    def status(self):
        with self.lock:
            state = self.runtime.snapshot()
            if self.postures.moveit is not None:
                state['tcp'] = self.postures.tcp_feedback()
            state['leg_model'] = None
            if state['groups']['leg']['valid']:
                state['leg_model'] = describe_leg(state['groups']['leg']['values_rad'])
            leg_control = self.leg_test.update(state)
            leg_control['profile_id'] = self.config.get('leg_profile')
            return {'connected': self.runtime.connected or self.postures.moveit is not None, 'demo': self.demo, 'dry_run': self.dry_run,
                    'motion_allowed': self.allow_motion, 'state': state, 'cameras': self.runtime.camera_status(),
                    'chassis': {'reason': '2.0 提供 /cmd_vel 与思岚导航接口；本版保留底盘禁用，尚未完成底盘停止与现场运动验证。'},
                    'logs': list(self.logs), 'active_task': copy.deepcopy(self.postures.job) if self.postures.job and self.postures.job['state']=='running' else None,
                    'posture_connected': self.postures.moveit is not None, 'moveit_speed_scale':self.postures.settings['speed_scale'], 'moveit_planner':self.postures.planner_status(), 'last_task': ({'title':self.postures.job['title'],'state':self.postures.job['state']}
                                  if self.postures.job and self.last_task and self.last_task['title']==self.postures.job['title']
                                  else self.last_task),
                    'last_plan': self.last_plan, 'json_motion': self.json_motion, 'hold_requested': False,
                    'transport_error': self.runtime.transport_error,
                    'joint_speed_settings': {key: self.config[key] for key in ('default_speed_rad_s', 'max_speed_rad_s')},
                    'gripper_settings': {side: {'force': cfg['force'], 'speed': cfg['speed']} for side, cfg in self.config['grippers'].items()},
                    'leg_control': leg_control,
                    'leg_test': leg_control}  # Compatibility with existing UI clients.

    def schema(self):
        groups = copy.deepcopy(GROUPS)
        groups['leg']['test_step_enabled'] = self.leg_test.enabled
        groups['leg']['control_enabled'] = self.leg_test.enabled
        groups['leg']['test_step_deg'] = STEP_DEG
        groups['leg']['profile'] = profile_schema()
        return {'groups': groups}

    def execute(self, pose, title, filename=None):
        return self.execute_builder(lambda state: build_pose(pose, state, self.config), title, filename)

    def execute_builder(self, builder, title, filename=None):
        if not self.runtime.connected:
            raise ValueError('请先连接反馈订阅')
        leg_status = self.leg_test.update(self.runtime.snapshot())
        if leg_status['pending']:
            raise ValueError('腿部点动尚未到位，暂不接受其他运动命令')
        plan = builder(self.runtime.snapshot())
        self.last_plan = plan
        if not self.dry_run:
            if not self.allow_motion:
                raise ValueError('真实运动未解锁')
            if plan['topics']:
                self.runtime.check_motion(plan)
                self.postures.prepare_manual(set(plan['topics']))
            self.runtime.send(plan)
            if plan['topics']:
                self.json_motion = {'file': filename, 'groups': [g for g, spec in GROUPS.items() if '/'+spec['topic']+'/cmd_pos' in plan['topics']]} if filename else None
        self.last_task = {'title': title, 'state': 'previewed' if self.dry_run else 'sent'}
        self.log(('Dry run 预览（未发送）: ' if self.dry_run else '命令已发送: ') + title)
        return {'ok': True, 'sent': not self.dry_run, 'plan': plan}

    def post(self, path, data):
        with self.lock:
            active = self.postures.thread is not None and self.postures.thread.is_alive()
            if path.startswith('/api/motion/') and path != '/api/motion/pose' and active:
                raise ValueError('姿态任务正在运行')
            if path == '/api/postures/connect':
                if self.demo:
                    raise ValueError('离线演示使用模拟执行器')
                self.postures.connect()
                return {'ok': True, 'connected': True}
            if path == '/api/postures/disconnect':
                self.postures.close()
                return {'ok': True, 'connected': False}
            if path == '/api/postures/cancel':
                with self.postures.lock:
                    if self.postures.job is None or data['id'] != self.postures.job['id']:
                        raise ValueError('姿态任务 ID 不匹配')
                    self.postures.cancel.set()
                    self.postures.job['cancel_requested'] = True
                    for handle in self.postures.body_goals:
                        handle.cancel_goal_async()
                    return {'ok': True, 'id': data['id'], 'state': 'cancel_requested',
                            'scope':'owned_body_goal_and_remaining_stages',
                            'active_motion_stop_supported':self.postures.job['active_motion_stop_supported']}
            if path in ('/api/postures/reload', '/api/postures/speed'):
                if active:
                    raise ValueError('姿态任务正在运行')
                settings = json.loads(self.postures.settings_path.read_text())
                if path.endswith('/speed'):
                    scale = float(data['speed_scale'])
                    if not math.isfinite(scale) or not 0 < scale <= 1:
                        raise ValueError('MoveIt速度比例须在 (0,1] 内')
                    settings['speed_scale'] = scale
                    tmp = self.postures.settings_path.with_suffix('.json.tmp')
                    tmp.write_text(json.dumps(settings, ensure_ascii=False, indent=2)+'\n')
                    tmp.replace(self.postures.settings_path)
                self.postures.settings = settings
                self.postures.planner = PosturePlanner(settings, self.pose_dir)
                return {'ok': True, **settings}
            if path.startswith('/api/motion/') and path != '/api/motion/leg/step' and self.leg_test.update(self.runtime.snapshot())['pending']:
                raise ValueError('腿部点动尚未到位，暂不接受其他运动命令；软件保持不作用于腿部')
            if path == '/api/connect':
                try:
                    self.runtime.connect()
                except Exception:
                    if self.runtime.node is not None:
                        self.runtime.connected = True
                        self.runtime.disconnect()
                    raise
                self.log('已连接 ROS 2 反馈订阅' if not self.demo else '已连接离线演示数据')
                return {'ok': True, 'message': '反馈订阅已连接；实时数据状态见页面'}
            if path == '/api/disconnect':
                self.dry_run = True
                self.postures.close()
                self.runtime.disconnect()
                self.log('已断开订阅并恢复 Dry run；断开连接不会停止已发送的机器人动作')
                return {'ok': True}
            if path == '/api/state/refresh':
                return self.status()
            if path == '/api/settings/joint-speed':
                settings = {key: number(data.get(key), key) for key in ('default_speed_rad_s', 'max_speed_rad_s')}
                if not 0 < settings['default_speed_rad_s'] <= settings['max_speed_rad_s']:
                    raise ValueError('速度须满足 0 < 默认速度 <= 速度上限，单位 rad/s')
                if self.config_path is not None:
                    # Persist only these fields, preserving other on-disk tuning.
                    persisted = json.loads(self.config_path.read_text(encoding='utf-8'))
                    persisted.update(settings)
                    temporary = self.config_path.with_name(self.config_path.name + '.tmp')
                    temporary.write_text(json.dumps(persisted, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
                    temporary.replace(self.config_path)
                self.config.update(settings)
                self.log(f"关节默认速度 {settings['default_speed_rad_s']:g} rad/s，上限 {settings['max_speed_rad_s']:g} rad/s；后续命令生效，未发送动作")
                return {'ok': True, **settings, 'saved': self.config_path is not None, 'sent': False}
            if path == '/api/settings/gripper':
                side = data.get('side')
                if side not in ('left', 'right'):
                    raise ValueError('夹爪侧别必须是 left/right')
                force = number(data.get('force'), '夹爪力度')
                # The existing driver encodes rFR as one byte, not newtons.
                if not force.is_integer() or not 0 <= force <= 255:
                    raise ValueError('夹爪力度必须是 0～255 的整数')
                if self.config_path is not None:
                    # Edit only this field; preserve other parameters edited on disk.
                    persisted = json.loads(self.config_path.read_text(encoding='utf-8'))
                    persisted['grippers'][side]['force'] = int(force)
                    temporary = self.config_path.with_name(self.config_path.name + '.tmp')
                    temporary.write_text(json.dumps(persisted, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
                    temporary.replace(self.config_path)
                self.config['grippers'][side]['force'] = int(force)
                self.log(f'{side} 夹爪力度设为 {int(force)}；未发送动作，后续夹爪命令使用此值')
                return {'ok': True, 'side': side, 'force': int(force), 'saved': self.config_path is not None, 'sent': False}
            if path == '/api/settings':
                value = data.get('dry_run')
                if not isinstance(value, bool):
                    raise ValueError('dry_run 必须是布尔值')
                if not value:
                    if not self.allow_motion:
                        raise ValueError('当前为只读或离线演示模式，禁止真实运动')
                    if self.postures.moveit is None:
                        for group in GROUPS:
                            fresh_group(self.runtime.snapshot(), group, self.config['max_state_age_seconds'])
                        self.runtime.check_motion({'topics': {}, 'grippers': {}})
                self.dry_run = value
                self.log('Dry run ' + ('开启' if value else '关闭'))
                return {'ok': True, 'dry_run': value}
            if path == '/api/cameras/start':
                missing = self.runtime.start_cameras()
                self.log('相机订阅结果；未配置或无发布者: ' + (', '.join(missing) or '无'))
                return {'ok': True, 'missing': missing}
            if path == '/api/cameras/stop':
                self.runtime.stop_cameras(); return {'ok': True}
            if path == '/api/poses/save':
                name = data.get('filename') or ('pose_' + time.strftime('%Y%m%d_%H%M%S') + '.json')
                if isinstance(name, str) and not name.endswith('.json'):
                    name += '.json'
                target = pose_path(self.pose_dir, name)
                state = self.runtime.snapshot()
                groups = data.get('groups', list(GROUPS))
                if (not isinstance(groups, list) or not groups or
                    any(not isinstance(g, str) or g not in GROUPS for g in groups) or
                    len(set(groups)) != len(groups)):
                    raise ValueError('录入范围必须为非空、不重复的可用关节组')
                include_grippers = data.get('include_grippers', True)
                if not isinstance(include_grippers, bool):
                    raise ValueError('include_grippers 必须为布尔值')
                pose = {g: fresh_group(state, g, self.config['max_state_age_seconds']) for g in groups}
                if include_grippers:
                    for side, item in state['grippers'].items():
                        if item['age_seconds'] is not None and item['age_seconds'] <= 1:
                            pose[side+'_hand'] = [item['position']]
                with target.open('x', encoding='utf-8') as f:
                    json.dump(pose, f, ensure_ascii=False, indent=2, allow_nan=False)
                self.log('已保存实际反馈位姿 [' + ', '.join(groups) + ']: ' + name)
                return {'ok': True, 'file': name, 'groups': groups}
            if path in ('/api/motion/leg/step', '/api/leg/preview'):
                if not self.runtime.connected:
                    raise ValueError('请先连接反馈订阅')
                current = self.runtime.snapshot()
                plan = self.leg_test.plan(data.get('index'), data.get('direction'), current, self.config, step_deg=data.get('step_deg', 3.))
                preview = path == '/api/leg/preview' or self.dry_run
                self.last_plan = plan
                if preview and not self.demo:
                    # Read-only power/feedback/ownership checks; no publisher
                    # creation and no send, even when the UI is in real mode.
                    self.runtime.check_motion(plan)
                if not preview:
                    if not self.allow_motion:
                        raise ValueError('真实运动未解锁')
                    self.runtime.check_motion(plan)
                    self.postures.prepare_manual(set(plan['topics']))
                    self.runtime.send(plan)
                    self.leg_test.record_sent(plan)
                    self.json_motion = None
                self.last_task = {'title': f'腿部 ID {plan["leg_test"]["requested_id"]} {plan["leg_test"]["step_deg"]:g}° 点动', 'state': 'previewed' if preview else 'sent'}
                self.log(('腿部预览（未发送）' if preview else '腿部小步已发送，等待到位') + f': ID {plan["leg_test"]["requested_id"]}')
                return {'ok': True, 'sent': not preview, 'plan': plan, 'leg_test': self.leg_test.update(current)}
            if path == '/api/motion/joint/step':
                group, index = data.get('group'), data.get('index')
                if group not in GROUPS or isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(GROUPS[group]['joints']):
                    raise ValueError('关节组或索引无效')
                delta = number(data.get('delta_deg'), '点动步长')
                if delta == 0:
                    raise ValueError('点动步长不能为 0')
                current = fresh_group(self.runtime.snapshot(), group, self.config['max_state_age_seconds'])
                target = current[index] + math.radians(delta)
                return self.execute_builder(lambda state: build_joint_target(group, index, target, state, self.config),
                                            f'{GROUPS[group]["title"]} / ID {GROUPS[group]["joints"][index][1]} 单轴点动')
            if path == '/api/motion/joint':
                group = data.get('group')
                if group not in GROUPS:
                    raise ValueError('未知关节组')
                values = vector(data.get('values_deg'), len(GROUPS[group]['joints']), 'values_deg')
                return self.execute({group: [math.radians(v) for v in values]}, GROUPS[group]['title'])
            if path == '/api/motion/gripper':
                side = data.get('side')
                if side not in ('left', 'right'):
                    raise ValueError('夹爪侧别必须是 left/right')
                return self.execute({side+'_hand': [number(data.get('position'), 'position')]}, side + ' 夹爪')
            if path in ('/api/motion/tcp', '/api/tcp/plan'):
                side = data.get('side')
                delta = [number(data.get(axis+'_mm'), axis) for axis in ('dx','dy','dz')]
                frame = data.get('coordinate_frame', 'waist')
                request = self.postures.preview_tcp(side, delta, frame)
                if path == '/api/motion/tcp' and self.dry_run:
                    self.last_plan = request
                    self.last_task = {'title':side+' TCP','state':'previewed'}
                    return {'ok':True,'sent':False,'accepted':False,'plan':request}
                if not self.allow_motion:
                    raise ValueError('离线演示不能连接官方规划服务')
                if self.leg_test.update(self.runtime.snapshot())['pending']:
                    raise ValueError('腿部点动尚未到位')
                job = self.postures.submit_tcp(side, delta, frame, planning_only=path.endswith('/plan'))
                self.last_task = {'title':job['title'],'state':'running'}
                return {'ok':True,'accepted':True,'planning_only':job['planning_only'],
                        'job':job,'plan':job['plan']}
            if path in ('/api/motion/pose', '/api/poses/preview', '/api/postures/preview', '/api/postures/move'):
                explicit_preview = path.endswith('/preview')
                alias = data.get('alias')
                file = data.get('file')
                if explicit_preview or self.dry_run:
                    if self.postures.moveit is not None:
                        current = self.postures.snapshot()
                    else:
                        state = self.runtime.snapshot()
                        current = {g:fresh_group(state, g, self.config['max_state_age_seconds']) for g in GROUPS}
                    plan = self.postures.planner.plan(current, alias=alias, file=file)
                    public = self.postures.planner.preview(plan)
                    self.last_plan = public
                    self.last_task = {'title':alias or file,'state':'previewed'}
                    return {'ok': True, 'sent': False, 'accepted': False, 'plan': public, 'file': plan['file']}
                if not self.allow_motion:
                    raise ValueError('当前处于离线演示模式')
                job = self.postures.submit(alias=alias, file=file)
                self.last_task = {'title': alias or file, 'state': 'running'}
                return {'ok': True, 'accepted': True, 'job': job, 'plan': job['plan']}
            if path == '/api/motion/hold':
                if not self.json_motion:
                    raise ValueError('没有本控制台已发送的 JSON 动作')
                previous = copy.deepcopy(self.json_motion)
                if self.dry_run:
                    return {'sent': False, 'json_motion': previous}
                current = self.runtime.snapshot()
                pose = {g: fresh_group(current, g, self.config['max_state_age_seconds']) for g in previous['groups']}
                result = self.execute(pose, '当前位置保持')
                result['json_motion'] = previous
                return result
            if path == '/api/motion/body':
                raise ValueError('本控制台尚未验收适用于本机的 2.0 身体协调接口，height/pitch 暂不开放')
            raise ValueError('未支持的接口')

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # Avoid logging frequent camera and status requests.

    def send_bytes(self, data, content_type, code=200):
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def json(self, data, code=200):
        # Never emit non-standard JSON for a faulty sensor value.
        def clean(v):
            if isinstance(v, float) and not math.isfinite(v): return None
            if isinstance(v, dict): return {k: clean(x) for k, x in v.items()}
            if isinstance(v, list): return [clean(x) for x in v]
            return v
        self.send_bytes(json.dumps(clean(data), ensure_ascii=False, allow_nan=False).encode(), 'application/json; charset=utf-8', code)

    def do_GET(self):
        path = urlparse(self.path).path
        try:
            if path == '/healthz':
                return self.json({'ok': True, 'model': 'TienYi 2.0 Pro'})
            if path in ('/', '/index.html', '/web.js', '/web.css'):
                file = ROOT / 'static' / ('index.html' if path == '/' else path[1:])
                return self.send_bytes(file.read_bytes(), mimetypes.guess_type(file.name)[0] + '; charset=utf-8')
            service = self.server.service
            if path == '/api/schema':
                return self.json(service.schema())
            if path == '/api/status':
                return self.json(service.status())
            if path == '/api/postures':
                with service.lock:
                    return self.json({**service.postures.settings, 'connected': service.postures.moveit is not None})
            if path == '/api/postures/status':
                with service.postures.lock:
                    return self.json(copy.deepcopy(service.postures.job))
            if path == '/api/poses':
                return self.json({'files': sorted(p.name for p in service.pose_dir.glob('*.json'))})
            if path.startswith('/api/cameras/') and path.endswith('.jpg'):
                key = path.split('/')[-1][:-4]
                with service.runtime.lock:
                    frame = service.runtime.frames.get(key)
                if frame and time.monotonic()-frame[0] < 2:
                    return self.send_bytes(frame[1], 'image/jpeg')
            return self.json({'error': '资源不可用'}, 404)
        except Exception as exc:
            self.json({'error': str(exc)}, 400)

    def do_POST(self):
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= 65536:
                raise ValueError('请求大小必须在 1–65536 字节内')
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError('请求必须为 JSON 对象')
            self.json(self.server.service.post(urlparse(self.path).path, data))
        except Exception as exc:
            self.server.service.log('请求被拒绝: ' + str(exc))
            self.json({'error': str(exc)}, 400)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8020)
    parser.add_argument('--config', type=Path, default=ROOT/'config.json')
    parser.add_argument('--demo', action='store_true', help='Explicit offline simulation; never connects to a robot')
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    service = Service(config, demo=args.demo, config_path=None if args.demo else args.config)
    http = ThreadingHTTPServer((args.host, args.port), Handler)
    http.service = service
    print(f'HTTP listening on {args.host}:{args.port}; use the robot Ethernet or Wi-Fi address.', flush=True)
    print('Dry run ON. Hardware writes ' + ('available after checks.' if service.allow_motion else 'LOCKED.'), flush=True)
    try:
        http.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            service.postures.close()
        finally:
            service.runtime.disconnect()
            http.server_close()

if __name__ == '__main__':
    main()
