"""Runtime gripper force settings with fake transport; no robot writes."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from server import Service, ROOT


class GripperForceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/"config.json"
        self.config = json.loads((ROOT/"config.json").read_text())
        self.path.write_text(json.dumps(self.config))
        self.service = Service(self.config, demo=True, config_path=self.path)
        self.service.runtime.send = Mock()
        self.service.runtime.connect = Mock()

    def test_save_persists_only_selected_force_without_motion(self):
        result = self.service.post("/api/settings/gripper", {"side":"left", "force":120})
        self.assertEqual(result, {"ok":True,"side":"left","force":120,"saved":True,"sent":False})
        expected = copy.deepcopy(self.config)
        expected["grippers"]["left"]["force"] = 120
        self.assertEqual(json.loads(self.path.read_text()), expected)
        self.assertEqual(self.service.status()["gripper_settings"]["left"]["force"], 120)
        self.service.runtime.send.assert_not_called()
        self.service.runtime.connect.assert_not_called()
        reloaded = Service(json.loads(self.path.read_text()), demo=True)
        self.assertEqual(reloaded.config["grippers"]["left"]["force"], 120)

    def test_manual_force_and_preset_station_hand_target(self):
        self.service.runtime.connected = True
        self.service.post("/api/settings/gripper", {"side":"right","force":200})
        self.service.allow_motion = True
        self.service.dry_run = False
        result = self.service.post("/api/motion/gripper", {"side":"right","position":.6})
        self.assertTrue(result["sent"])
        self.assertEqual(self.service.runtime.send.call_args.args[0]["grippers"]["right"],
                         {"target_joint":.6,"speed":self.config["grippers"]["right"]["speed"],"force":200})
        self.service.post("/api/settings/gripper", {"side":"right","force":90})
        self.service.pose_dir = Path(self.temp.name)
        self.service.postures.pose_dir = self.service.pose_dir
        self.service.postures.planner.pose_dir = self.service.pose_dir
        (self.service.pose_dir/"grip.json").write_text('{"right_hand":[1.0]}')
        result=self.service.post("/api/poses/preview", {"file":"grip.json"})
        self.assertEqual(result["plan"]["hands"],{"right":[1.0]})

    def test_dry_run_previews_updated_force_without_send(self):
        self.service.runtime.connected = True
        self.service.post("/api/settings/gripper", {"side":"left","force":0})
        result = self.service.post("/api/motion/gripper", {"side":"left","position":1})
        self.assertFalse(result["sent"])
        self.assertEqual(result["plan"]["grippers"]["left"]["force"],0)
        self.service.runtime.send.assert_not_called()

    def test_invalid_protocol_byte_does_not_change_config(self):
        initial = self.path.read_bytes()
        for force in (-1,256,1.5,True,None,float("nan")):
            with self.subTest(force=force), self.assertRaises(ValueError):
                self.service.post("/api/settings/gripper", {"side":"left","force":force})
        with self.assertRaises(ValueError):
            self.service.post("/api/settings/gripper", {"side":"other","force":100})
        self.assertEqual(self.path.read_bytes(),initial)
        self.assertEqual(self.service.config["grippers"],self.config["grippers"])

    def test_force_save_preserves_joint_speed_edits_on_disk(self):
        edited=copy.deepcopy(self.config)
        edited["default_speed_rad_s"]=.1
        self.path.write_text(json.dumps(edited))
        self.service.post("/api/settings/gripper", {"side":"left","force":140})
        edited["grippers"]["left"]["force"]=140
        self.assertEqual(json.loads(self.path.read_text()),edited)
        self.assertEqual(self.service.config["default_speed_rad_s"],self.config["default_speed_rad_s"])

    def test_failed_save_leaves_runtime_force_unchanged(self):
        with patch.object(Path,"replace",side_effect=PermissionError("read-only config")), self.assertRaises(PermissionError):
            self.service.post("/api/settings/gripper", {"side":"left","force":100})
        self.assertEqual(self.service.config["grippers"],self.config["grippers"])
        self.assertEqual(json.loads(self.path.read_text()),self.config)
        self.service.runtime.send.assert_not_called()


if __name__ == "__main__":
    unittest.main()
