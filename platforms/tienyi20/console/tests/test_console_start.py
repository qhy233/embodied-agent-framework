"""Startup orchestration with fake processes and feedback, never hardware."""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from scripts import start_console as startup
from scripts import body_controllers


def ready_status():
    return {'dry_run': False, 'moveit_planner':{'planning_scene_service':True,'joint_service':True,'cartesian_service':True,'ready':True}, 'state': {
        'groups': {'left_arm': {'valid': True}},
        'grippers': {side: {'position': 0.0, 'age_seconds': 0.1} for side in ('left', 'right')}},
        'cameras': {name: {'available': True, 'subscribed': True} for name in ('head', 'left', 'right')}}


class ConsoleStartTests(unittest.TestCase):
    def test_full_start_preserves_mode_and_never_sends_motion(self):
        def api(path, payload=None):
            self.assertIn(path, ['/api/connect', '/api/postures/connect', '/api/cameras/start', '/api/status'])
            return ready_status()
        with patch('sys.argv', ['start_console']), patch.object(startup.subprocess, 'run') as run, \
             patch.object(startup.manager, 'wait_web'), patch.object(startup.manager, 'api', side_effect=api), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            startup.main()
        calls = [call.args[0] for call in run.call_args_list]
        self.assertIn('--activate-grippers', calls[1])
        self.assertTrue(any('start --role orin' in call[-1] for call in calls))
        self.assertEqual(calls[-1][-1], 'url')
        self.assertIn('Dry run: OFF', output.getvalue())
        self.assertTrue(all(call.kwargs['check'] for call in run.call_args_list))

    def test_existing_planning_stack_only_loads_missing_body_controllers(self):
        status=ready_status()
        status['moveit_planner']['ready']=False
        states=iter([status, ready_status()])
        def api(path, payload=None):
            return next(states) if path == '/api/status' else {'ok':True}
        with patch('sys.argv', ['start_console']), patch.object(startup.subprocess,'run') as run, \
             patch.object(startup.manager,'api',side_effect=api), patch.object(startup.manager,'wait_web'), \
             patch.object(startup.manager,'spawn') as spawn, contextlib.redirect_stdout(io.StringIO()):
            startup.main()
        spawn.assert_not_called()
        self.assertTrue(any(Path(c.args[0][-1]).name == 'body_controllers.py' for c in run.call_args_list))

    @unittest.skipUnless(os.name == 'posix', 'Linux controller loader uses a shared open temporary file')
    def test_body_loader_keeps_existing_controllers_and_loads_new_inactive(self):
        commands=[]
        def run(argv, **kwargs):
            commands.append(argv)
            if argv[2] == 'list_controllers':
                return subprocess.CompletedProcess(argv,0,stdout='moveit_head_controller JointTrajectoryController active\n')
            self.assertIn('--inactive',argv)
            self.assertNotIn('moveit_head_controller',argv)
            parameters=json.loads(Path(argv[argv.index('-p')+1]).read_text())
            self.assertEqual(parameters['web_waist_controller']['ros__parameters']['joints'],
                             ['waist_pitch_joint','waist_yaw_joint'])
            self.assertEqual(parameters['web_leg_controller']['ros__parameters']['joints'],
                             ['first_leg_pitch_joint','second_leg_pitch_joint'])
            return subprocess.CompletedProcess(argv,0)
        with patch.object(body_controllers.subprocess,'run',side_effect=run):
            body_controllers.main()
        self.assertEqual(len(commands),2)

    def test_body_loader_reuses_all_ready_controllers_without_switching(self):
        listing='\n'.join(name+' JointTrajectoryController inactive' for name in
                          ('moveit_head_controller','web_waist_controller','web_leg_controller'))
        with patch.object(body_controllers.subprocess,'run',return_value=subprocess.CompletedProcess([],0,stdout=listing)) as run:
            body_controllers.main()
        self.assertEqual(run.call_count,1)

    def test_orin_failure_reports_warning_and_keeps_web_and_moveit_available(self):
        def run(argv, **kwargs):
            if argv[0] == 'ssh':
                raise subprocess.CalledProcessError(255, argv)
        with patch('sys.argv', ['start_console']), patch.object(startup.subprocess,'run',side_effect=run) as calls, \
             patch.object(startup.manager,'wait_web'), patch.object(startup.manager,'api',return_value=ready_status()) as api, \
             contextlib.redirect_stdout(io.StringIO()) as output:
            startup.main()
        self.assertEqual(calls.call_args_list[0].args[0][-1], '--no-grippers')
        self.assertIn('WARNING: Orin camera startup', output.getvalue())
        self.assertIn('WEB AVAILABLE',output.getvalue())
        self.assertNotIn('READY:',output.getvalue())
        self.assertIn('/api/postures/connect',[c.args[0] for c in api.call_args_list])

    def test_missing_gripper_is_not_mistaken_for_ready(self):
        status = ready_status()
        status['state']['grippers']['left']['age_seconds'] = 2.0
        self.assertEqual(startup.missing_feedback(status, True, True), ['left gripper feedback'])

    def test_missing_camera_is_not_mistaken_for_ready(self):
        status = ready_status()
        status['cameras']['right']['available'] = False
        self.assertEqual(startup.missing_feedback(status, True, True), ['right camera image'])

    def test_partial_startup_reports_missing_device_without_blocking_moveit(self):
        status=ready_status()
        status['cameras']['left']['available']=False
        with patch('sys.argv',['start_console']), patch.object(startup.subprocess,'run') as run, \
             patch.object(startup.manager,'wait_web'), patch.object(startup.manager,'api',return_value=status) as api, \
             patch.object(startup.time,'monotonic',side_effect=[0,1000]), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            startup.main()
        self.assertIn('UNAVAILABLE: left camera image',output.getvalue())
        self.assertNotIn('READY:',output.getvalue())
        self.assertIn('/api/postures/connect',[c.args[0] for c in api.call_args_list])
        self.assertEqual(run.call_args.args[0][-1],'url')

    def test_web_only_skips_external_drivers(self):
        status = ready_status()
        status['state']['grippers']['left']['age_seconds'] = None
        status['cameras']['head']['available'] = False
        with patch('sys.argv', ['start_console', '--no-grippers', '--no-cameras', '--no-moveit']), \
             patch.object(startup.subprocess, 'run') as run, patch.object(startup.manager, 'wait_web'), \
             patch.object(startup.manager, 'api', return_value=status) as api, \
             contextlib.redirect_stdout(io.StringIO()):
            startup.main()
        self.assertEqual(run.call_count, 2)
        self.assertIn('--no-grippers', run.call_args_list[0].args[0])
        self.assertNotIn('/api/cameras/start', [call.args[0] for call in api.call_args_list])

    def test_late_dds_discovery_resubscribes_before_ready(self):
        early = ready_status()
        early['cameras']['head'] = {'available': False, 'subscribed': False}
        states = iter([ready_status(), early, ready_status()])
        def api(path, payload=None):
            return next(states) if path == '/api/status' else {'ok':True}
        with patch('sys.argv', ['start_console']), patch.object(startup.subprocess, 'run'), \
             patch.object(startup.manager, 'wait_web'), patch.object(startup.manager, 'api', side_effect=api) as call, \
             patch.object(startup.time, 'sleep'), contextlib.redirect_stdout(io.StringIO()):
            startup.main()
        self.assertEqual([c.args[0] for c in call.call_args_list].count('/api/cameras/start'), 2)

    def test_gripper_failure_does_not_block_other_modules(self):
        def run(argv, **kwargs):
            if '--activate-grippers' in argv:
                raise subprocess.CalledProcessError(1, argv)
        with patch('sys.argv',['start_console']), patch.object(startup.subprocess,'run',side_effect=run), \
             patch.object(startup.manager,'wait_web'), patch.object(startup.manager,'api',return_value=ready_status()) as api, \
             contextlib.redirect_stdout(io.StringIO()) as output:
            startup.main()
        self.assertIn('WARNING: gripper startup',output.getvalue())
        self.assertIn('/api/postures/connect',[c.args[0] for c in api.call_args_list])

    def test_missing_moveit_is_not_connected_or_reported_ready(self):
        status=ready_status()
        status['moveit_planner']={key:False for key in status['moveit_planner']}
        with patch('sys.argv',['start_console']), patch.object(startup.subprocess,'run'), \
             patch.object(startup.manager,'wait_web'), patch.object(startup.manager,'api',return_value=status) as api, \
             patch.object(startup.manager,'spawn'), patch.object(startup.time,'monotonic',side_effect=[0,1000]), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            startup.main()
        self.assertNotIn('/api/postures/connect',[c.args[0] for c in api.call_args_list])
        self.assertIn('UNAVAILABLE: formal MoveIt',output.getvalue())
        self.assertNotIn('READY:',output.getvalue())

    def test_web_start_failure_still_propagates(self):
        with patch('sys.argv',['start_console']), \
             patch.object(startup.subprocess,'run',side_effect=subprocess.CalledProcessError(1,'web')), \
             patch.object(startup.manager,'api') as api, contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(subprocess.CalledProcessError):
                startup.main()
        api.assert_not_called()

    @unittest.skipUnless(os.name == 'posix' and shutil.which('bash'), 'requires POSIX Bash')
    def test_moveit_shell_preserves_explicit_ros_domain(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'bin').mkdir()
            (root/'vendor.bash').write_text('export ROS_DOMAIN_ID=0\n')
            (root/'startup.json').write_text(json.dumps({'moveit':{'environment':[str(root/'vendor.bash')]}}))
            shutil.copy2(Path(startup.ROOT)/'run_moveit.sh',root/'run_moveit.sh')
            python=root/'bin/python3'
            python.write_text('#!'+sys.executable+'\nimport os,sys\nif sys.argv[1]=="-c":exec(sys.argv[2])\nelse: print("DOMAIN="+os.environ["ROS_DOMAIN_ID"])\n')
            python.chmod(0o755)
            result=subprocess.run(['bash',str(root/'run_moveit.sh')],check=True,capture_output=True,text=True,
                env={**os.environ,'PATH':str(root/'bin')+os.pathsep+os.environ['PATH'],
                     'ROS_DOMAIN_ID':'89','ROS_LOG_DIR':str(root/'logs')})
            self.assertIn('DOMAIN=89',result.stdout)

    def test_ssh_uses_dedicated_key_and_verified_hosts_without_password(self):
        config = json.loads((Path(startup.ROOT) / 'startup.json').read_text())
        command = startup.orin_ssh(config)
        self.assertIn('BatchMode=yes', command)
        self.assertIn('StrictHostKeyChecking=yes', command)
        self.assertIn(config['ssh_identity_file'], command)
        self.assertNotIn('sshpass', command)


if __name__ == '__main__':
    unittest.main()
