"""Fail-closed evidence for the PC simulator + Mock RK Link path.

Identity is checked before using the official SDK. The read-only SDK probe
disables control acquisition; it never calls a motion API.
"""
from __future__ import annotations
import os
from pathlib import Path
import socket
import time

PARTS = ['astribot_arm_right', 'astribot_gripper_right']
# SDK infrastructure service, NOT a Supervisor-managed Meta dependency.
SDK_SERVICE = 'astribot_sdk_server'


def validate_local_driver(metadata, proc_root=Path('/proc'), hostname=None):
    hostname = hostname or socket.gethostname()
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
    if b'astribot_t1' not in args or env.get(b'ASTRIBOT_COMMU_BACKEND') != b'link':
        raise ValueError('仿真校验失败：需要T1的Link仿真进程')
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
        from src.throw_core import finite
        for vector in state:
            for value in vector: finite(value, 'SDK joint state')
        return state
    finally:
        if robot is not None:
            robot.shutdown()


class SimulationGuard:
    def __init__(self):
        self.identities = None
        self.checked_at = 0.0

    @staticmethod
    def metadata(client):
        # Link 2.x discovery metadata; isolated here because it is not a public
        # SDK API. Missing/incompatible metadata is rejected, never ignored.
        data = getattr(getattr(client, '_transport', None), '_meta', None)
        if not isinstance(data, dict):
            raise ValueError('当前Link版本未提供可核验的服务身份，不能启用仿真运动')
        return data

    def verify(self, read_state=False):
        from astribot_link import connect
        evidence = {}
        for name in PARTS:
            client = connect(name, timeout=2)
            try:
                evidence[name] = validate_local_driver(self.metadata(client))
            finally:
                client.close()
        if len({x['pid'] for x in evidence.values()}) != 1:
            raise ValueError('右臂和右夹爪不属于同一个仿真进程')
        sdk = connect(SDK_SERVICE, timeout=2)
        try:
            meta = self.metadata(sdk)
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
        finally:
            sdk.close()
        self.identities = evidence
        self.checked_at = time.monotonic()
        return result

    def check_live(self):
        if self.identities is None:
            raise ValueError('尚未完成仿真连接校验')
        for name in PARTS:
            previous = self.identities[name]
            current = validate_local_driver(previous)
            if current != previous:
                raise ValueError('仿真进程已经退出或重启')
        if time.monotonic() - self.checked_at >= 0.5:
            self.verify()


def readable_error(error):
    text = str(error)
    if 'No SDK access' in text or 'purchase SDK' in text:
        return '官方SDK访问被拒绝；请保留原始错误并由技术支持核对连接和授权。'
    return text
