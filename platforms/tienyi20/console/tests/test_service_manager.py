import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

path = Path(__file__).resolve().parents[1] / 'scripts' / 'service_manager.py'
spec = importlib.util.spec_from_file_location('service_manager', path)
manager = importlib.util.module_from_spec(spec)
spec.loader.exec_module(manager)


class ServiceManagerTests(unittest.TestCase):
    def test_wait_web_retries_connection_refused_before_ready(self):
        response = unittest.mock.MagicMock()
        response.__enter__.return_value.read.return_value = b'{"ok": true}'
        with patch.object(manager.urllib.request, 'urlopen', side_effect=[OSError('refused'), response]) as opening, patch.object(manager.time, 'sleep') as sleeping:
            manager.wait_web()
        self.assertEqual(opening.call_count, 2)
        sleeping.assert_called_once_with(.25)

    def test_wait_web_reports_timeout(self):
        with patch.object(manager.urllib.request, 'urlopen', side_effect=OSError('refused')), patch.object(manager.time, 'monotonic', side_effect=[0, 13]), self.assertRaisesRegex(RuntimeError, 'did not become ready'):
            manager.wait_web(timeout=12)

    def test_gripper_start_requires_explicit_activation(self):
        with patch('sys.argv', ['service_manager.py', 'start']), self.assertRaisesRegex(RuntimeError, 'activate-grippers'):
            manager.main()

    def test_real_mode_does_not_probe_or_stop_other_publishers(self):
        with patch('sys.argv', ['service_manager.py', 'real']), patch.object(manager, 'api') as api, patch.object(manager, 'summary'), patch.object(manager.subprocess, 'run') as run, patch('builtins.print'):
            manager.main()
        api.assert_called_once_with('/api/settings', {'dry_run': False})
        run.assert_not_called()

    def test_web_start_needs_no_permission_flags(self):
        with patch('sys.argv', ['service_manager.py', 'start', '--no-grippers']), patch.object(manager, 'spawn') as spawn:
            manager.main()
        name, argv, *_ = spawn.call_args.args
        self.assertEqual(name, 'web')
        self.assertNotIn('--allow-motion', argv)
        self.assertNotIn('--confirmed-master-battery', argv)

    def test_reused_process_is_not_spawned_again(self):
        with patch.object(manager, 'find_service', return_value=123), patch.object(manager.subprocess, 'Popen') as popen:
            with contextlib.redirect_stdout(io.StringIO()):
                manager.spawn('web', ['unused'], 'unused')
        popen.assert_not_called()

    def test_pid_reuse_cannot_stop_another_process(self):
        with tempfile.TemporaryDirectory() as directory:
            record = Path(directory) / 'web.json'
            record.write_text(json.dumps({'pid': 123, 'start_ticks': 'old'}))
            with patch.object(manager, 'state_path', return_value=record), patch.object(manager, 'start_ticks', return_value='new'), patch.object(manager.os, 'killpg', create=True) as kill:
                with self.assertRaisesRegex(RuntimeError, 'identity changed'):
                    manager.stop('web')
                kill.assert_not_called()

    def test_stop_only_web_keeps_grippers(self):
        with patch('sys.argv', ['service_manager.py', 'stop', '--only', 'web']), patch.object(manager, 'stop') as stop:
            manager.main()
        stop.assert_called_once_with('web')

    def test_only_cannot_cross_host_role(self):
        with patch('sys.argv', ['service_manager.py', 'stop', '--role', 'orin', '--only', 'web']), self.assertRaises(RuntimeError):
            manager.main()


if __name__ == '__main__':
    unittest.main()
