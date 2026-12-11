"""ROS 2 and ZMQ transport. Connection creates subscriptions only.

Motor publishers are created only by send(), after the server's motion gates.
No Station constructor, reset, enable, home, serial-port or service-start calls.
"""
import copy
import io
import json
import math
import threading
import time

import zmq

from core import GROUPS, fresh_group, battery_motion_percent, vector
from leg_test import validate_plan

class Runtime:
    def __init__(self, config):
        self.config = config
        self.lock = threading.RLock()
        self.samples = {}
        self.hands = {}
        self.power = {}
        self.battery = {}
        self.frames = {}
        self.camera_subs = []
        self.publishers = {}
        self.stop_event = threading.Event()
        self.connected = False
        self.node = None
        self.transport_error = None

    def connect(self):
        if self.connected:
            return
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from bodyctrl_msgs.msg import MotorStatusMsg, PowerBoardKeyStatus, PowerBatteryStatus
        self.context = Context()
        rclpy.init(context=self.context)
        self.node = rclpy.create_node('tienyi20_web', context=self.context)
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.stop_event.clear()
        for topic in ('head', 'arm', 'waist', 'leg'):
            self.node.create_subscription(MotorStatusMsg, f'/{topic}/status', lambda msg, key=topic: self.motor_callback(key, msg), qos_profile_sensor_data)
        self.node.create_subscription(PowerBoardKeyStatus, '/power/board/key_status', self.power_callback, qos_profile_sensor_data)
        self.node.create_subscription(PowerBatteryStatus, '/power/battery/status', self.battery_callback, qos_profile_sensor_data)
        self.thread = threading.Thread(target=self.spin, daemon=True)
        self.thread.start()
        self.grip_thread = threading.Thread(target=self.gripper_loop, daemon=True)
        self.grip_thread.start()
        self.connected = True

    def spin(self):
        try:
            while not self.stop_event.is_set():
                self.executor.spin_once(timeout_sec=.1)
        except Exception as exc:
            self.transport_error = str(exc)

    def motor_callback(self, topic, msg):
        motors = {int(m.name): {'pos': float(m.pos), 'speed': float(m.speed), 'current': float(m.current), 'temperature': float(m.temperature), 'error': int(m.error)} for m in msg.status}
        with self.lock:
            self.samples[topic] = (time.monotonic(), motors)

    def power_callback(self, msg):
        with self.lock:
            self.power = {'received': time.monotonic(), 'is_estop': bool(msg.is_estop.data), 'is_remote_estop': bool(msg.is_remote_estop.data), 'is_power_on': bool(msg.is_power_on.data)}

    def battery_callback(self, msg):
        with self.lock:
            self.battery = {'received': time.monotonic(), 'working': int(msg.battery_working), 'master_percent': float(msg.master_battery_power), 'little_percent': float(msg.little_battery_power), 'master_voltage': float(msg.master_battery_voltage), 'master_current': float(msg.master_battery_current)}

    def gripper_loop(self):
        context = zmq.Context()
        sockets = {}
        try:
            poller = zmq.Poller()
            for side, cfg in self.config['grippers'].items():
                sock = context.socket(zmq.SUB)
                sock.setsockopt(zmq.LINGER, 0)
                sock.setsockopt(zmq.RCVHWM, 1)
                sock.setsockopt(zmq.SUBSCRIBE, b'')
                sock.connect(f'tcp://{cfg["host"]}:{cfg["get_port"]}')
                sockets[sock] = side
                poller.register(sock, zmq.POLLIN)
            while not self.stop_event.is_set():
                for sock, _ in poller.poll(100):
                    try:
                        feedback = json.loads(sock.recv_multipart()[-1])
                        side = sockets[sock]
                        if not feedback.get('read_ok', True):
                            with self.lock:
                                self.hands.pop(side, None)
                            continue
                        position = float(feedback['position'])
                        current = feedback.get('current_ma')
                        # Older publishers omit current; absent/invalid is never displayed as zero.
                        if isinstance(current, bool) or not isinstance(current, (int, float)) or not math.isfinite(current) or current < 0:
                            current = None
                        if 0 <= position <= 1:
                            with self.lock:
                                self.hands[side] = (time.monotonic(), position, current)
                    except (ValueError, KeyError, TypeError):
                        pass
        except Exception as exc:
            self.transport_error = f'夹爪订阅: {exc}'
        finally:
            for sock in sockets:
                sock.close(0)
            context.term()

    def snapshot(self):
        now = time.monotonic()
        with self.lock:
            samples, hands, power, battery = copy.deepcopy((self.samples, self.hands, self.power, self.battery))
        groups = {}
        for group, spec in GROUPS.items():
            stamp, motors = samples.get(spec['topic'], (None, {}))
            age = now - stamp if stamp else None
            rows = [motors.get(j[1]) for j in spec['joints']]
            complete = all(row is not None for row in rows)
            vals = [r['pos'] for r in rows] if complete else None
            valid = complete and all(math.isfinite(v) for v in vals) and all(r['error'] == 0 for r in rows) and age <= self.config['max_state_age_seconds']
            groups[group] = {'values_rad': vals, 'values_deg': [math.degrees(v) for v in vals] if vals and all(math.isfinite(v) for v in vals) else None,
                             'age_seconds': age, 'valid': valid, 'motors': rows}
        grippers = {}
        for side in ('left', 'right'):
            stamp, position, current = hands.get(side, (None, None, None))
            age = now - stamp if stamp is not None else None
            grippers[side] = {'position': position, 'age_seconds': age, 'sample_time': stamp,
                              'current_ma': current if age is not None and age <= 1 else None}

        for obj in (power, battery):
            if 'received' in obj:
                obj['age_seconds'] = now - obj.pop('received')
        ages = [g['age_seconds'] for g in groups.values() if g['age_seconds'] is not None]
        return {'groups': groups, 'grippers': grippers, 'power': power, 'battery': battery,
                'age_seconds': max(ages) if len(ages) == len(GROUPS) else None, 'body': {}, 'tcp': {}}

    def start_cameras(self):
        if not self.connected:
            raise ValueError('请先连接 ROS 2')
        self.stop_cameras()
        from sensor_msgs.msg import Image, CompressedImage
        from rclpy.qos import qos_profile_sensor_data
        discovered = dict(self.node.get_topic_names_and_types())
        missing = []
        for key, cfg in self.config['cameras'].items():
            topic = cfg['topic']
            if not topic:
                missing.append(key)
                continue
            compressed = cfg['type'] == 'compressed'
            expected = 'sensor_msgs/msg/CompressedImage' if compressed else 'sensor_msgs/msg/Image'
            if expected not in discovered.get(topic, []):
                missing.append(key + ': ' + topic)
                continue
            sub = self.node.create_subscription(CompressedImage if compressed else Image, topic, lambda msg, k=key, c=compressed: self.camera_callback(k, c, msg), qos_profile_sensor_data)
            self.camera_subs.append((key, sub))
        return missing

    def camera_callback(self, key, compressed, msg):
        from PIL import Image
        try:
            with self.lock:
                previous = self.frames.get(key)
            if previous and time.monotonic() - previous[0] < .1:
                return
            if compressed:
                im = Image.open(io.BytesIO(bytes(msg.data))).convert('RGB')
            else:
                encoding = msg.encoding.lower()
                if encoding not in ('rgb8', 'bgr8', 'mono8', 'rgba8', 'bgra8'):
                    return
                mode = 'L' if encoding == 'mono8' else 'RGBA' if 'a8' in encoding else 'RGB'
                raw = {'rgb8': 'RGB', 'bgr8': 'BGR', 'mono8': 'L', 'rgba8': 'RGBA', 'bgra8': 'BGRA'}[encoding]
                im = Image.frombytes(mode, (msg.width, msg.height), bytes(msg.data), 'raw', raw, msg.step).convert('RGB')
            im.thumbnail((1280, 720))
            stream = io.BytesIO(); im.save(stream, 'JPEG', quality=80)
            with self.lock:
                self.frames[key] = (time.monotonic(), stream.getvalue())
        except Exception as exc:
            self.transport_error = f'相机 {key}: {exc}'

    def stop_cameras(self):
        for _, sub in self.camera_subs:
            self.node.destroy_subscription(sub)
        self.camera_subs.clear()
        with self.lock:
            self.frames.clear()

    def camera_status(self):
        with self.lock:
            return {key: {'label': cfg['label'], 'topic': cfg['topic'], 'subscribed': any(k == key for k, _ in self.camera_subs),
                          'available': key in self.frames and time.monotonic()-self.frames[key][0] < 2,
                          'age_seconds': time.monotonic()-self.frames[key][0] if key in self.frames else None} for key, cfg in self.config['cameras'].items()}

    def check_motion(self, plan):
        state = self.snapshot()
        power, battery = state['power'], state['battery']
        if power.get('age_seconds', 999) > 2 or power.get('is_estop') or power.get('is_remote_estop') or not power.get('is_power_on'):
            raise ValueError('急停/电源反馈缺失、超时或不满足运动条件')
        battery_motion_percent(battery)
        if '/leg/cmd_pos' in plan['topics']:
            validate_plan(plan, state, self.config)
        for topic in plan['topics']:
            for group, spec in GROUPS.items():
                if '/' + spec['topic'] + '/cmd_pos' == topic:
                    fresh_group(state, group, self.config['max_state_age_seconds'])
        for side in plan['grippers']:
            age = state['grippers'][side]['age_seconds']
            if age is None or age > 1:
                raise ValueError(f'{side} 夹爪无实时反馈')

    def send_saved_hands(self, hands):
        commands = {}
        for side, values in hands.items():
            position = vector(values,1,'夹爪')[0]
            if not 0 <= position <= 1:
                raise ValueError('夹爪位置须在0至1之间')
            cfg = self.config['grippers'][side]
            commands[side] = {'target_joint':position,'speed':cfg['speed'],'force':cfg['force']}
        self.send({'topics':{},'grippers':commands})

    def send(self, plan):
        from bodyctrl_msgs.msg import CmdSetMotorPosition, SetMotorPosition
        self.check_motion(plan)
        # All payloads are constructed before any publish. Cross-topic delivery
        # cannot be atomic; the web result always means sent, never arrived.
        prepared = []
        for topic, commands in plan['topics'].items():
            msg = CmdSetMotorPosition()
            msg.header.stamp = self.node.get_clock().now().to_msg()
            msg.cmds = [SetMotorPosition(name=c['name'], pos=float(c['pos']), spd=float(c['spd']), cur=float(c['cur'])) for c in commands]
            if topic not in self.publishers:
                self.publishers[topic] = self.node.create_publisher(CmdSetMotorPosition, topic, 10)
            publisher = self.publishers[topic]
            deadline = time.monotonic() + 1
            while publisher.get_subscription_count() == 0 and time.monotonic() < deadline:
                time.sleep(.02)
            if publisher.get_subscription_count() == 0:
                raise ValueError(f'{topic} 没有命令订阅者')
            prepared.append((publisher, msg))
        self.check_motion(plan)
        for publisher, msg in prepared:
            publisher.publish(msg)
        for side, command in plan['grippers'].items():
            cfg = self.config['grippers'][side]
            context = zmq.Context()
            sock = context.socket(zmq.PUSH)
            try:
                sock.setsockopt(zmq.IMMEDIATE, 1)
                sock.setsockopt(zmq.SNDTIMEO, 500)
                sock.setsockopt(zmq.LINGER, 0)
                sock.connect(f'tcp://{cfg["host"]}:{cfg["set_port"]}')
                sock.send_json(command)
            finally:
                sock.close(0); context.term()

    def disconnect(self):
        if not self.connected:
            return
        self.stop_cameras()
        self.stop_event.set()
        for name in ('thread', 'grip_thread'):
            thread = getattr(self, name, None)
            if thread is not None and thread.ident is not None:
                thread.join(2)
        if hasattr(self, 'executor'):
            self.executor.shutdown(timeout_sec=2)
        if self.node is not None:
            self.node.destroy_node()
        if hasattr(self, 'context') and self.context.ok():
            self.context.shutdown()
        with self.lock:
            self.samples.clear(); self.hands.clear(); self.power.clear(); self.battery.clear()
        self.publishers.clear()
        self.connected = False
