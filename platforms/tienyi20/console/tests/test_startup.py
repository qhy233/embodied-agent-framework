"""Startup configuration tests: no sockets, ROS nodes or hardware commands."""
import unittest
from unittest.mock import patch

import server
from server import DemoRuntime, Runtime


class StartupTests(unittest.TestCase):
    def test_normal_start_exposes_controls_without_flags_or_hardware_calls(self):
        with patch("sys.argv", ["server.py"]), patch.object(server, "ThreadingHTTPServer") as http_type, patch.object(Runtime, "connect") as connect, patch.object(Runtime, "send") as send, patch("builtins.print"):
            server.main()
        service = http_type.return_value.service
        self.assertTrue(service.allow_motion)
        self.assertTrue(service.leg_test.enabled)
        self.assertTrue(service.dry_run)
        self.assertFalse(service.runtime.connected)
        connect.assert_not_called()
        send.assert_not_called()
        http_type.assert_called_once_with(("0.0.0.0", 8020), server.Handler)

    def test_demo_stays_offline_and_cannot_enable_motion(self):
        with patch("sys.argv", ["server.py", "--demo"]), patch.object(server, "ThreadingHTTPServer") as http_type, patch("builtins.print"):
            server.main()
        service = http_type.return_value.service
        self.assertIsInstance(service.runtime, DemoRuntime)
        self.assertFalse(service.allow_motion)
        self.assertTrue(service.dry_run)
        with self.assertRaisesRegex(ValueError, "离线演示"):
            service.post("/api/settings", {"dry_run": False})


if __name__ == "__main__":
    unittest.main()
