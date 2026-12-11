"""HTTP access regression using an offline service and loopback socket only."""
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

from server import Handler, Service
from scripts import service_manager as manager


class HttpAccessTests(unittest.TestCase):
    def setUp(self):
        config = json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text())
        self.service = Service(config, demo=True)
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.service = self.service
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.http.server_port}"

    def tearDown(self):
        self.http.shutdown()
        self.thread.join()
        self.http.server_close()
        self.service.runtime.disconnect()

    def test_page_status_schema_and_camera_without_token(self):
        for path in ("/", "/web.js", "/api/status", "/api/schema", "/api/poses"):
            with self.subTest(path=path), urllib.request.urlopen(self.base + path) as response:
                self.assertEqual(response.status, 200)
                self.assertTrue(response.read())
        self.service.runtime.frames["head"] = (time.monotonic(), b"offline-camera-fixture")
        with urllib.request.urlopen(self.base + "/api/cameras/head.jpg?t=1") as response:
            self.assertEqual(response.headers["Content-Type"], "image/jpeg")
            self.assertEqual(response.read(), b"offline-camera-fixture")

    def test_joint_speed_update_and_preview_without_hardware(self):
        payload = {"default_speed_rad_s": .15, "max_speed_rad_s": .3}
        request = urllib.request.Request(self.base + "/api/settings/joint-speed",
            data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request) as response:
            result = json.load(response)
        self.assertFalse(result["sent"])
        self.assertFalse(result["saved"])
        with urllib.request.urlopen(self.base + "/api/status") as response:
            status = json.load(response)
        self.assertEqual(status["joint_speed_settings"], payload)
        self.assertFalse(status["connected"])
        self.service.runtime.connect()
        request = urllib.request.Request(self.base + "/api/motion/joint/step",
            data=b'{"group":"head","index":0,"delta_deg":1}', headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(request) as response:
            result = json.load(response)
        self.assertFalse(result["sent"])
        self.assertEqual(result["plan"]["topics"]["/head/cmd_pos"][0]["spd"], .15)
        with urllib.request.urlopen(self.base + "/") as response:
            self.assertIn(b'id="save-joint-speed-button"', response.read())

    def test_gripper_force_update_without_token_or_motion(self):
        request = urllib.request.Request(self.base + "/api/settings/gripper",
            data=b'{"side":"left","force":110}', headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(request) as response:
            result=json.load(response)
        self.assertFalse(result["sent"])
        self.assertFalse(result["saved"])
        with urllib.request.urlopen(self.base + "/api/status") as response:
            status=json.load(response)
        self.assertEqual(status["gripper_settings"]["left"]["force"],110)
        self.assertFalse(status["connected"])

    def test_post_without_token_keeps_motion_locked(self):
        request = urllib.request.Request(self.base + "/api/settings",
            data=b'{"dry_run":false}', headers={"Content-Type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(request)
        self.assertEqual(caught.exception.code, 400)
        self.assertIn("离线演示模式", caught.exception.read().decode())
        request = urllib.request.Request(self.base + "/api/settings",
            data=b'{"dry_run":true}', headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request) as response:
            self.assertTrue(json.load(response)["dry_run"])

    def test_service_manager_does_not_read_token_file(self):
        with patch.object(manager.urllib.request, "urlopen") as opening, patch.object(Path, "read_text", side_effect=AssertionError("No token file read")):
            opening.return_value.__enter__.return_value.read.return_value = b'{"ok":true}'
            self.assertTrue(manager.api("/api/status")["ok"])
            request = opening.call_args.args[0]
            self.assertNotIn("x-tienyi-token", {key.lower() for key in request.headers})

    def test_service_manager_start_and_url_need_no_token(self):
        with patch("sys.argv", ["service_manager.py", "start", "--no-grippers"]), patch.object(manager, "spawn") as spawn:
            manager.main()
        self.assertEqual(spawn.call_args.args[1], ["bash", str(manager.ROOT / "run_web.sh")])
        with patch("sys.argv", ["service_manager.py", "url"]), patch.object(manager, "find_service", return_value=123), patch.object(manager.subprocess, "check_output", return_value="127.0.0.1 127.0.0.1 fe80::1 "), patch("builtins.print") as output:
            manager.main()
        self.assertEqual([call.args[0] for call in output.call_args_list],
                         ["http://127.0.0.1:8020/", "http://127.0.0.1:8020/"])


if __name__ == "__main__":
    unittest.main()
