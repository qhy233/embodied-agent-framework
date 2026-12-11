#!/usr/bin/env python3
"""Local Linux process management. No ROS import and no motion commands.

The only hardware action is vendor gripper activation, explicitly requested by
--activate-grippers. Existing untracked services are reused, never killed.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == 'scripts' else HERE
HOST = '127.0.0.1'
DRIVER = '/home/ubuntu/xRocs/xrocs/entity/hand/RobotiqUSB/robotiq_node_zmq_standalone.py'
CAMERAS = {'head': 'CAMERA_SERIAL_CHANGE_ME', 'left': 'CAMERA_SERIAL_CHANGE_ME', 'right': 'CAMERA_SERIAL_CHANGE_ME'}
HANDS = {'left': ('GRIPPER_SERIAL_CHANGE_ME', 4242, 4243), 'right': ('GRIPPER_SERIAL_CHANGE_ME', 4244, 4245)}


def state_path(name):
    return ROOT / '.service_state' / (name + '.json')


def start_ticks(pid):
    # Linux /proc/stat field 22; comm may contain spaces or parentheses.
    return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]


def process_args(pid):
    return Path(f'/proc/{pid}/cmdline').read_bytes().decode(errors='replace').replace('\0', ' ')


def matches(name, pid):
    try:
        args = process_args(pid)
        if name == 'web':
            return 'server.py' in args.split() and Path(f'/proc/{pid}/cwd').resolve() == ROOT
        if name == 'moveit':
            return 'scripts.moveit_stack' in args.split() and Path(f'/proc/{pid}/cwd').resolve() == ROOT
        if name.startswith('gripper_'):
            serial = HANDS[name.removeprefix('gripper_')][0]
            return DRIVER in args and serial in args
        if name.startswith('camera_'):
            serial = CAMERAS[name.removeprefix('camera_')]
            return 'ros2' in args and 'launch' in args and 'orbbec_camera' in args and serial in args
    except (OSError, ValueError):
        pass
    return False


def find_service(name):
    for p in Path('/proc').iterdir():
        if p.name.isdecimal() and matches(name, int(p.name)):
            return int(p.name)
    return None


def listening(port):
    for filename in ('/proc/net/tcp', '/proc/net/tcp6'):
        for row in Path(filename).read_text().splitlines()[1:]:
            fields = row.split()
            if fields[3] == '0A' and int(fields[1].split(':')[1], 16) == port:
                return True
    return False


def spawn(name, argv, logfile, ports=()):
    existing = find_service(name)
    if existing:
        print(f'{name}: already running, PID {existing}; reused', flush=True)
        return
    for port in ports:
        if listening(port):
            raise RuntimeError(f'{name}: port {port} is occupied by another process')
    folder = ROOT / '.service_state'
    folder.mkdir(mode=0o700, exist_ok=True)
    with open(logfile, 'ab') as log:
        child = subprocess.Popen(argv, cwd=ROOT, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    record = {'pid': child.pid, 'start_ticks': start_ticks(child.pid), 'argv': argv, 'log': str(logfile)}
    path = state_path(name)
    path.write_text(json.dumps(record, indent=2))
    path.chmod(0o600)
    time.sleep(.3)
    if child.poll() is not None:
        raise RuntimeError(f'{name}: exited with {child.returncode}; inspect {logfile}')
    print(f'{name}: started PID {child.pid}; log {logfile}', flush=True)


def stop(name):
    path = state_path(name)
    if not path.exists():
        print(f'{name}: no owned PID record; no process stopped')
        return
    record = json.loads(path.read_text())
    pid = record['pid']
    try:
        same_start = start_ticks(pid) == record['start_ticks']
    except OSError:
        print(f'{name}: recorded process has exited')
        return
    if not same_start or not matches(name, pid) or os.getpgid(pid) != pid:
        raise RuntimeError(f'{name}: PID identity changed; refusing to stop it')
    sig = signal.SIGTERM if name.startswith('gripper_') else signal.SIGINT
    os.killpg(pid, sig)
    for _ in range(100):
        if not matches(name, pid):
            print(f'{name}: stopped PID {pid}')
            return
        time.sleep(.1)
    raise RuntimeError(f'{name}: still shutting down; inspect it manually (no force kill)')


def api(path, payload=None):
    request = urllib.request.Request(f'http://{HOST}:8020{path}',
        headers={'Content-Type': 'application/json'},
        data=None if payload is None else json.dumps(payload).encode())
    try:
        with urllib.request.urlopen(request, timeout=8) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(exc.read().decode()) from exc


def summary():
    d = api('/api/status')
    print(json.dumps({'connected': d['connected'], 'dry_run': d['dry_run'],
        'motion_allowed': d['motion_allowed'],
        'groups': {k: {'valid': v['valid'], 'age_seconds': v['age_seconds']}
                   for k, v in d['state']['groups'].items()},
        'battery': d['state']['battery'], 'power': d['state']['power'],
        'grippers': d['state']['grippers'], 'cameras': d['cameras'],
        'transport_error': d['transport_error']}, ensure_ascii=False, indent=2))


def wait_web(timeout=12):
    deadline = time.monotonic() + timeout
    while True:
        try:
            with urllib.request.urlopen(f'http://{HOST}:8020/healthz', timeout=1) as response:
                if json.load(response).get('ok'):
                    return
        except (OSError, ValueError):
            pass
        if time.monotonic() >= deadline:
            raise RuntimeError('Web did not become ready; inspect web.log')
        time.sleep(.25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['start', 'status', 'stop', 'connect', 'url', 'dry-run', 'real'])
    parser.add_argument('--role', choices=['robot', 'orin'], default='robot')
    parser.add_argument('--activate-grippers', action='store_true', help='Authorize vendor reset/activation (fingers move)')
    parser.add_argument('--no-grippers', action='store_true')
    parser.add_argument('--only', choices=['web', 'moveit', 'gripper_left', 'gripper_right', 'camera_head', 'camera_left', 'camera_right'],
                        help='Limit status/stop to one service; does not adopt untracked processes')
    args = parser.parse_args()
    names = ['camera_'+k for k in CAMERAS] if args.role == 'orin' else ['web', 'moveit', 'gripper_left', 'gripper_right']
    if args.only:
        if args.action not in ('status', 'stop') or args.only not in names:
            raise RuntimeError('--only is valid for status/stop on this host role')
        names = [args.only]
    if args.action == 'status':
        for name in names:
            pid = find_service(name)
            print(f'{name}: ' + (f'PID {pid}' if pid else 'not running'))
        if args.role == 'robot' and find_service('web'):
            summary()
        return
    if args.action == 'stop':
        for name in names:
            stop(name)
        return
    if args.action == 'start':
        if args.role == 'orin':
            for side in CAMERAS:
                spawn('camera_'+side, ['bash', str(ROOT/'run_camera_orin.sh'), side],
                      '/tmp/tienyi20_web_'+side+'_camera.log')
        else:
            if not args.no_grippers:
                if not args.activate_grippers:
                    raise RuntimeError('Choose --activate-grippers (fingers move) or --no-grippers')
                if not Path(DRIVER).is_file():
                    raise RuntimeError('Vendor gripper driver missing: '+DRIVER)
                for side, (serial, set_port, get_port) in HANDS.items():
                    device = '/dev/serial/by-id/usb-FTDI_FT231X_USB_UART_'+serial+'-if00-port0'
                    if not Path(device).exists():
                        raise RuntimeError('Gripper device missing: '+device)
                    spawn('gripper_'+side,
                          ['/home/ubuntu/eai/env/.venv/bin/python', '-u', DRIVER, '--server_ip', HOST,
                           '--server_set_port', str(set_port), '--server_get_port', str(get_port),
                           '--hand_dev_ip', device, '--hand_slave_id', '9', '--state_read_freq', '30'],
                          '/tmp/robotiq_'+side+'.log', [set_port, get_port])
            argv = ['bash', str(ROOT/'run_web.sh')]
            spawn('web', argv, ROOT/'web.log', [8020])
        return
    if args.role != 'robot':
        raise RuntimeError('This action must run on the robot x86 host')
    if args.action == 'url':
        if not find_service('web'):
            raise RuntimeError('Web server is not running')
        for address in subprocess.check_output(['hostname', '-I'], text=True).split():
            if ':' not in address:
                print(f'http://{address}:8020/')
    elif args.action == 'connect':
        wait_web()
        print(api('/api/connect', {}))
        for _ in range(20):
            if all(g['valid'] for g in api('/api/status')['state']['groups'].values()):
                break
            time.sleep(.25)
        print(api('/api/cameras/start', {}))
        summary()
    else:
        print(api('/api/settings', {'dry_run': args.action == 'dry-run'}))
        summary()


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        print('ERROR:', exc, file=sys.stderr)
        sys.exit(1)
