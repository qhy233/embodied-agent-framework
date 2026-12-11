"""Fail-closed evidence for the PC simulator + Mock RK Link path.

Identity is checked before using the official SDK. The read-only SDK probe
disables control acquisition; it never calls a motion API.
"""
from __future__ import annotations
import os
from pathlib import Path
import socket
import time
import threading


def compare_joint_feedback(sdk, driver, tolerance=.02):
    import numpy as np
    a, b = np.asarray(sdk, float), np.asarray(driver, float)
    if a.shape != (7,) or b.shape != (7,) or not np.isfinite(np.r_[a, b]).all():
        raise ValueError('SDK/官方仿真右臂反馈维度或数值无效')
    error = float(np.max(np.abs(a - b)))
    if error > tolerance:
        raise ValueError(f'SDK与官方仿真状态不一致：右臂最大差值{error:.3f}rad；禁止取投，请检查Mock RK驱动通道')
    return error


def fresh_driver_joints(timeout=8):
    """Read an arriving official Link frame, never a cached SDK snapshot."""
    if os.getenv('TOUHU_SIM_JOINT_BACKEND') == 'ros':
        if os.getenv('TOUHU_RUNTIME')=='embedded':
            from .deployment_identity import fresh_scene_joints
            return fresh_scene_joints()
        if os.getenv('TOUHU_SCENE_FEEDBACK_URL'):
            import json, urllib.request
            url=os.environ['TOUHU_SCENE_FEEDBACK_URL']
            if url!='http://127.0.0.1:12322/api/state/snapshot':
                raise ValueError('只允许本机官方场景状态入口')
            with urllib.request.urlopen(url,timeout=2) as response:
                state=json.load(response).get('touhu',{})
            f=state.get('official_joint_feedback') or {}
            if (state.get('mode')!='sdk_simulation' or state.get('scene_telemetry_error')
                or f.get('count',0)<2 or f.get('publishers')!=['astribot_hal_robot_commu']
                or not -.1<time.time()-f.get('stamp',0)<.3):
                raise ValueError('常驻官方ROS关节反馈过期、身份不明或尚未就绪')
            validate_local_driver(f['identity'])
            return f['position']
        from .ros_readback import isolated_right_joints
        return isolated_right_joints(timeout)
    from astribot_link import connect
    event = threading.Event(); sample = {}
    # HAL driver service, not a Supervisor Meta. Keep its identity in PARTS.
    client = connect(PARTS[0], timeout=timeout)
    try:
        validate_local_driver(SimulationGuard.metadata(client))
        def receive(value):
            if isinstance(value, dict) and 'position' in value:
                sample['q'] = list(value['position']); event.set()
        client.subscribe('current_state', callback=receive)
        if not event.wait(timeout): raise ValueError('官方仿真未发布新鲜的右臂状态')
        return sample['q']
    finally:
        client.close()

PARTS = ['astribot_arm_right', 'astribot_gripper_right']
# SDK infrastructure service, NOT a Supervisor-managed Meta dependency.
SDK_SERVICE = 'astribot_sdk_server'


def validate_local_driver(metadata, proc_root=Path('/proc'), hostname=None):
    if os.getenv('TOUHU_RUNTIME')=='embedded':
        from .deployment_identity import require_simulation_mode
        require_simulation_mode()
        return {'source':'official_ros_simulation'}

    hostname = hostname or socket.gethostname()
    if not metadata.get('host'):
        raise ValueError('未发现官方仿真驱动：请先启动官方T1仿真并检查Link连接')
    if metadata.get('host') != hostname:
        raise ValueError('仿真校验失败：右手驱动不在当前开发电脑')
    pid = metadata.get('pid')
    if type(pid) is not int or pid <= 0 or not metadata.get('instance_id'):
        raise ValueError('仿真校验失败：驱动身份不完整')
    root = proc_root / str(pid)
    args = (root / 'cmdline').read_bytes().split(b'\0')
    env = dict(item.split(b'=', 1) for item in (root / 'environ').read_bytes().split(b'\0') if b'=' in item)
    if not any(Path(os.fsdecode(a)).name == 'astribot_simulation.py' for a in args):
        raise ValueError('仿真校验失败：驱动不是官方仿真进程')
    expected = os.getenv('TOUHU_SIM_JOINT_BACKEND', 'link')
    if expected not in ('ros', 'link') or b'astribot_t1' not in args or env.get(b'ASTRIBOT_COMMU_BACKEND') != expected.encode():
        raise ValueError(f'仿真校验失败：需要T1的{expected}仿真进程')
    if env.get(b'ASTRIBOT_ON_SIMULATION_MODE') != b'1':
        raise ValueError('仿真校验失败：进程未启用仿真环境')
    # Linux process start tick prevents PID reuse from satisfying a prior check.
    start_tick = (root / 'stat').read_text().rsplit(')', 1)[1].split()[19]
    return {'host': hostname, 'pid': pid, 'start_tick': start_tick,
            'instance_id': metadata['instance_id']}


def read_official_state():
    """Use the public SDK, not raw SDK-server RPCs with different access rules."""
    if os.environ.get('ROBOT_TYPE') != 'T1' or os.environ.get('ASTRIBOT_ON_SIMULATION_MODE'):
        raise ValueError('只读检查需要ROBOT_TYPE=T1，且App不能继承仿真env.sh环境')
    from astribot_sdk import Astribot
    class ReadOnlyProbe(Astribot):
        def acquire_control(self, *args, **kwargs):
            # Official constructor normally requests control. Explicitly decline
            # it here; no authorization checks or credentials are changed.
            return {'granted': False}
    robot = None
    try:
        robot = ReadOnlyProbe(node_name='touhu_simulation_readonly', remote_wbc=True)
        state = robot.get_current_joints_position(PARTS)
        if len(state) != 2 or len(state[0]) != 7 or len(state[1]) != 1:
            raise ValueError('SDK返回的右臂/夹爪数据维度不符合T1')
        from .throwing.throw_core import finite
        for vector in state:
            for value in vector: finite(value, 'SDK joint state')
        compare_joint_feedback(state[0], fresh_driver_joints())
        if not robot.is_robot_alive():
            raise ValueError('SDK报告驱动未就绪；禁止将旧缓存认作仿真连通')
        return state
    finally:
        if robot is not None:
            robot.shutdown()


class SimulationGuard:
    def __init__(self):
        self.identities = None
        self.checked_at = 0.0
        self.clients = {}

    def service_metadata(self, name):
        # A Link close sends a service disconnect for the shared process ZID.
        # Closing a short-lived SDK probe can revoke the real SDK's lease.
        # Keep probes alive and refresh discovery metadata on the same client.
        from astribot_link import connect
        if name not in self.clients:
            self.clients[name] = connect(name, timeout=2)
        else:
            self.clients[name]._transport._fetch_meta()
        client = self.clients[name]
        # Initial discovery may return the method-only placeholder before the
        # service identity arrives. Retry reads only, before any lease exists.
        deadline=time.monotonic()+3
        while not self.metadata(client).get('instance_id') and time.monotonic()<deadline:
            time.sleep(.02)
            client._transport._fetch_meta()
        return self.metadata(client)

    def close(self):
        """Call only after the owning SDK has released control and shut down."""
        for client in self.clients.values():
            client.close()
        self.clients.clear()

    @staticmethod
    def metadata(client):
        # Link 2.x discovery metadata; isolated here because it is not a public
        # SDK API. Missing/incompatible metadata is rejected, never ignored.
        data = getattr(getattr(client, '_transport', None), '_meta', None)
        if not isinstance(data, dict):
            raise ValueError('当前Link版本未提供可核验的服务身份，不能启用仿真运动')
        return data

    def verify(self, read_state=False):
        if os.getenv('TOUHU_RUNTIME')=='embedded':
            from .deployment_identity import require_simulation_mode
            require_simulation_mode()
            result={'drivers':{'source':'official_ros_simulation'}, 'sdk_readable':False}
            if read_state:
                measured=read_official_state()
                result.update(measured_joints=measured,sdk_readable=True)
            self.identities=result['drivers']
            self.checked_at=time.monotonic()
            return result
        from astribot_link import connect
        evidence = {}
        services = ['hal/camera/sim/mujoco'] if os.getenv('TOUHU_SIM_JOINT_BACKEND') == 'ros' else PARTS
        for name in services:
            evidence[name] = validate_local_driver(self.service_metadata(name))
        if len({x['pid'] for x in evidence.values()}) != 1:
            raise ValueError('右臂和右夹爪不属于同一个仿真进程')
        meta = self.service_metadata(SDK_SERVICE)
        if not meta.get('instance_id'):
            raise ValueError('未发现Mock RK的SDK服务或服务身份读取超时')
        if meta.get('host') == socket.gethostname() or not meta.get('instance_id'):
            raise ValueError('需要Mock RK提供的SDK服务；不允许回退到PC本地SDK')
        evidence['sdk'] = {k: meta[k] for k in ('host', 'pid', 'instance_id')}
        if self.identities is not None and self.identities != evidence:
            raise ValueError('仿真或SDK服务已更换，请停止后重新检查连接')
        result = {'drivers': evidence, 'sdk_readable': False}
        if read_state:
            # Raw server RPC can reject calls that the public SDK handles
            # normally. Do not misdiagnose that as a missing SDK license.
            result['measured_joints'] = read_official_state()
            result['sdk_readable'] = True
        self.identities = evidence
        self.checked_at = time.monotonic()
        return result

    def check_live(self):
        if os.getenv('TOUHU_RUNTIME')=='embedded':
            from .deployment_identity import require_simulation_mode
            require_simulation_mode()
            # Official SDK observe()/is_robot_alive() checks runtime liveness.
            # Independent ROS/SDK agreement is checked once before acquire().
            return
        if self.identities is None:
            raise ValueError('尚未完成仿真连接校验')
        for name in (key for key in self.identities if key != 'sdk'):
            previous = self.identities[name]
            current = validate_local_driver(previous)
            if current != previous:
                raise ValueError('仿真进程已经退出或重启')
        # Discovery is a connection/lease preflight, not a robot heartbeat.
        # Motion is tied to this live official PID and the SDK's control lease;
        # SDK driver liveness and fresh ROS/SDK agreement guard every round.
        # Re-querying discovery on every tick can transiently return its method-
        # only placeholder, despite an unchanged live provider.
        for name,client in self.clients.items():
            meta=self.metadata(client)
            expected=self.identities['sdk' if name==SDK_SERVICE else name]
            if meta.get('instance_id') and any(meta.get(k)!=expected[k] for k in ('host','pid','instance_id')):
                raise ValueError('服务身份已变化，请停止后重新检查连接')


def readable_error(error):
    text = str(error)
    if 'No SDK access' in text or 'purchase SDK' in text:
        return '官方SDK访问被拒绝；请保留原始错误并由技术支持核对连接和授权。'
    return text
