"""Start/reuse Web, grippers and cameras with no required command flags.

Gripper activation can move fingers. This does not send joint/TCP/pose commands,
change Dry run or stop vendor teleoperation. The independent MoveIt client is connected after startup.
"""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

from scripts import service_manager as manager

ROOT = Path(__file__).resolve().parents[1]


def orin_ssh(config):
    return ['ssh', '-o', 'BatchMode=yes', '-o', 'IdentitiesOnly=yes',
            '-o', 'StrictHostKeyChecking=yes',
            '-o', 'ConnectTimeout=' + str(config['ssh_connect_timeout_seconds']),
            '-o', 'UserKnownHostsFile=' + config['ssh_known_hosts_file'],
            '-i', config['ssh_identity_file'], config['orin_ssh']]


def missing_feedback(status, with_grippers, with_cameras):
    missing = [name + ' joint feedback' for name, group in status['state']['groups'].items()
               if not group['valid']]
    if with_grippers:
        for side, hand in status['state']['grippers'].items():
            if hand['position'] is None or hand['age_seconds'] is None or hand['age_seconds'] > 1:
                missing.append(side + ' gripper feedback')
    if with_cameras:
        missing.extend(name + ' camera image' for name, camera in status['cameras'].items()
                       if not camera['available'])
    return missing


def optional(label, operation, warnings):
    try:
        operation()
        return True
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        message = label + ': ' + str(exc)
        warnings.append(message)
        print('WARNING: ' + message, flush=True)
        return False


def planning_services(status):
    planner = status['moveit_planner']
    return all(planner[key] for key in ('planning_scene_service', 'joint_service', 'cartesian_service'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    hands = parser.add_mutually_exclusive_group()
    hands.add_argument('--no-grippers', action='store_true', help='Skip gripper startup')
    hands.add_argument('--activate-grippers', action='store_true', help='Compatibility option; already the default')
    parser.add_argument('--no-cameras', action='store_true', help='Skip camera startup')
    parser.add_argument('--no-moveit', action='store_true', help='Skip formal XARM/MoveIt startup')
    args = parser.parse_args()
    config = json.loads((ROOT / 'startup.json').read_text(encoding='utf-8'))
    remote_manager = shlex.quote(config['orin_tools_dir'] + '/service_manager.py')
    warnings = []
    print('[1/4] Starting/reusing Web...', flush=True)
    subprocess.run([sys.executable, str(ROOT / 'scripts/service_manager.py'), 'start',
                    '--no-grippers'], check=True)
    manager.wait_web()
    manager.api('/api/connect', {})
    print('[2/4] Starting available peripherals (gripper activation may move fingers)...', flush=True)
    if not args.no_grippers:
        optional('gripper startup', lambda: subprocess.run(
            [sys.executable, str(ROOT / 'scripts/service_manager.py'), 'start', '--activate-grippers'],
            check=True), warnings)
    camera_started = False
    if not args.no_cameras:
        def start_cameras():
            subprocess.run(orin_ssh(config) + ['test -f ' + remote_manager + ' && test -f ' +
                           shlex.quote(config['orin_tools_dir'] + '/run_camera_orin.sh')], check=True)
            subprocess.run(orin_ssh(config) + ['python3 ' + remote_manager + ' start --role orin'], check=True)
        camera_started = optional('Orin camera startup', start_cameras, warnings)
        optional('camera subscriptions', lambda: manager.api('/api/cameras/start', {}), warnings)

    print('[3/4] Starting/reusing formal MoveIt...', flush=True)
    if not args.no_moveit:
        if not planning_services(manager.api('/api/status')):
            optional('MoveIt startup', lambda: manager.spawn(
                'moveit', ['bash',str(ROOT/'run_moveit.sh')], ROOT/'moveit.log'), warnings)
        else:
            optional('body trajectory controllers', lambda: subprocess.run(
                [sys.executable, str(ROOT/'scripts/body_controllers.py')], check=True), warnings)

    print('[4/4] Waiting for live feedback/images...', flush=True)
    deadline = time.monotonic() + config['ready_timeout_seconds']
    moveit_connected = False
    connect_attempted = False
    while True:
        status = manager.api('/api/status')
        if not args.no_moveit and not connect_attempted and planning_services(status):
            connect_attempted = True
            moveit_connected = optional('MoveIt client', lambda: manager.api('/api/postures/connect', {}), warnings)
        missing = missing_feedback(status, not args.no_grippers, not args.no_cameras)
        if not args.no_moveit and not status['moveit_planner']['ready']:
            missing.append('formal MoveIt planning services (inspect moveit.log)')
        if not args.no_moveit and not moveit_connected:
            missing.append('MoveIt client connection')
        if not missing:
            break
        if time.monotonic() >= deadline:
            break
        # Driver processes can exist before DDS discovers their image topics.
        # Once all subscriptions exist, wait for frames without recreating them.
        if camera_started and any(not camera['subscribed'] for camera in status['cameras'].values()):
            camera_started = optional('camera subscriptions', lambda: manager.api('/api/cameras/start', {}), warnings)
        time.sleep(config['poll_interval_seconds'])

    if missing or warnings:
        print('WEB AVAILABLE; some modules are unavailable. Motion checks remain enabled.', flush=True)
        for name in missing:
            print('UNAVAILABLE: ' + name, flush=True)
    else:
        print('READY: requested modules have live feedback and services.', flush=True)
    print('Dry run: ' + ('ON' if status['dry_run'] else 'OFF') + ' (existing mode preserved)', flush=True)
    subprocess.run([sys.executable, str(ROOT / 'scripts/service_manager.py'), 'url'], check=True)


if __name__ == '__main__':
    main()
