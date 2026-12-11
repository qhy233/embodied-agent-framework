"""Hot joint speed settings: temporary config and offline transport only."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from server import Service, ROOT


class JointSpeedTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "config.json"
        self.config = json.loads((ROOT / "config.json").read_text())
        self.path.write_text(json.dumps(self.config))
        self.service = Service(self.config, demo=True, config_path=self.path)
        self.service.runtime.send = Mock()
        self.service.pose_dir = Path(self.temp.name)
        self.service.postures.pose_dir = self.service.pose_dir
        self.service.postures.planner.pose_dir = self.service.pose_dir

    def test_persistence_preserves_other_tuning_and_does_not_send(self):
        edited = copy.deepcopy(self.config)
        edited["grippers"]["left"]["force"] = 123
        self.path.write_text(json.dumps(edited))
        settings = {"default_speed_rad_s": .3, "max_speed_rad_s": .4}
        result = self.service.post("/api/settings/joint-speed", settings)
        self.assertEqual(result, {"ok": True, **settings, "saved": True, "sent": False})
        edited.update(settings)
        self.assertEqual(json.loads(self.path.read_text()), edited)
        self.assertEqual(self.service.status()["joint_speed_settings"], settings)
        self.assertEqual(self.service.runtime.config["default_speed_rad_s"], .3)
        self.assertFalse(self.service.runtime.connected)
        self.service.runtime.send.assert_not_called()

    def test_next_commands_use_speed_without_rewriting_last_command(self):
        self.service.runtime.connected = True
        before = self.service.post("/api/motion/joint/step",
                                   {"group": "head", "index": 0, "delta_deg": 1})
        old_plan = copy.deepcopy(before["plan"])
        self.service.post("/api/settings/joint-speed",
                          {"default_speed_rad_s": .15, "max_speed_rad_s": .3})
        self.assertEqual(self.service.last_plan, old_plan)
        for path, payload in [
            ("/api/motion/joint/step", {"group": "head", "index": 0, "delta_deg": 1}),
            ("/api/motion/joint", {"group": "waist", "values_deg": [0, 0]}),
        ]:
            with self.subTest(path=path):
                result = self.service.post(path, payload)
                self.assertFalse(result["sent"])
                for commands in result["plan"]["topics"].values():
                    self.assertTrue(all(c["spd"] == .15 for c in commands))
        self.service.runtime.send.assert_not_called()

    def test_preset_timing_ignores_file_and_manual_speed(self):
        self.service.runtime.connected = True
        path = self.service.pose_dir/"head.json"
        path.write_text(json.dumps({"head":[.1,.2,.3],"speed":{"head":.3}}))
        first=self.service.post("/api/poses/preview",{"file":"head.json"})["plan"]
        self.service.post("/api/settings/joint-speed",{"default_speed_rad_s":.15,"max_speed_rad_s":.4})
        path.write_text(json.dumps({"head":[.1,.2,.3],"speed":{"head":.5}}))
        second=self.service.post("/api/poses/preview",{"file":"head.json"})["plan"]
        self.assertEqual(first,second)
        self.service.runtime.send.assert_not_called()

    def test_invalid_or_failed_save_does_not_change_runtime_or_disk(self):
        before = self.path.read_bytes()
        for default, maximum in [(0, .2), (-.1, .2), (.3, .2), (.1, 0),
                                  (True, .2), (None, .2), (float("nan"), .2), (.1, float("inf"))]:
            with self.subTest(default=default, maximum=maximum), self.assertRaises(ValueError):
                self.service.post("/api/settings/joint-speed",
                    {"default_speed_rad_s": default, "max_speed_rad_s": maximum})
        with patch.object(Path, "replace", side_effect=PermissionError("read-only")), self.assertRaises(PermissionError):
            self.service.post("/api/settings/joint-speed",
                              {"default_speed_rad_s": .1, "max_speed_rad_s": .2})
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(self.service.config["default_speed_rad_s"], self.config["default_speed_rad_s"])
        self.assertEqual(self.service.config["max_speed_rad_s"], self.config["max_speed_rad_s"])
        self.service.runtime.send.assert_not_called()


if __name__ == "__main__":
    unittest.main()
