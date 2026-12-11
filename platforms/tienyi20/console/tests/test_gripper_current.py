"""Gripper telemetry: fake Modbus and loopback PUB only; no hardware commands."""
import copy
import json
from pathlib import Path
import runpy
import threading
import time
import unittest
from unittest.mock import Mock, patch

import zmq

from runtime import Runtime
from server import ROOT, Service

DRIVER_PATH = Path("/home/ubuntu/xRocs/xrocs/entity/hand/RobotiqUSB/robotiq_node_zmq_standalone.py")
DRIVER = runpy.run_path(str(DRIVER_PATH))
Gripper = DRIVER["RobotiqGripper"]
GripperServer = DRIVER["RobotiqGripperUSBServer"]


class DriverCurrentTests(unittest.TestCase):
    def test_register_current_published_from_same_position_read(self):
        gripper = object.__new__(Gripper)
        gripper.read_registers = Mock(return_value=[0, 0, (128 << 8) | 23])
        server = object.__new__(GripperServer)
        server.gripper = gripper
        server.device_lock = threading.Lock()
        server.get_socket = Mock()
        server.state_read_freq = 30
        server._last_val = 0
        with patch.object(DRIVER["time"], "sleep", side_effect=StopIteration), self.assertRaises(StopIteration):
            server._update_and_publish_state()
        payload = json.loads(server.get_socket.send_multipart.call_args.args[0][0])
        self.assertEqual(payload, {"position": 128/255, "current_ma": 230, "read_ok": True})
        gripper.read_registers.assert_called_once_with(2000, 3)

    def test_read_failure_never_republishes_old_current_as_fresh(self):
        server = object.__new__(GripperServer)
        server.gripper = Mock()
        server.gripper.getPosition.side_effect = DRIVER["minimalmodbus"].InvalidResponseError("bad CRC")
        server.device_lock = threading.Lock()
        server.get_socket = Mock()
        server.state_read_freq = 30
        server._last_val = 128
        with patch.object(DRIVER["time"], "sleep", side_effect=StopIteration), self.assertRaises(StopIteration):
            server._update_and_publish_state()
        payload = json.loads(server.get_socket.send_multipart.call_args.args[0][0])
        self.assertIsNone(payload["current_ma"])
        self.assertFalse(payload["read_ok"])

    def test_skip_activation_does_not_reset_or_move(self):
        init_globals = GripperServer.__init__.__globals__
        for skip in (True, False):
            with self.subTest(skip=skip), patch.dict(init_globals, {"RobotiqGripper": Mock()}) as namespace,                  patch.object(DRIVER["zmq"], "Context"), patch.object(DRIVER["threading"], "Thread"),                  patch.object(DRIVER["tqdm"], "tqdm", return_value=[]):
                GripperServer("127.0.0.1", "4242", "4243", "/fake", "9", 60, 30, skip_activation=skip)
                gripper = namespace["RobotiqGripper"].return_value
                self.assertEqual(gripper.resetActivate.call_count, 0 if skip else 1)
                gripper.goTo.assert_not_called()


class WebCurrentTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "config.json").read_text())

    def test_stale_and_zero_current_are_distinct_in_status(self):
        service = Service(self.config, demo=True)
        service.runtime.hands["left"] = (time.monotonic(), .5, 0)
        service.runtime.hands["right"] = (time.monotonic() - 2, .6, 230)
        hands = service.status()["state"]["grippers"]
        self.assertEqual(hands["left"]["current_ma"], 0)
        self.assertIsNone(hands["right"]["current_ma"])
        self.assertIsNotNone(hands["left"]["sample_time"])

    def test_loopback_live_legacy_and_failed_feedback(self):
        context = zmq.Context()
        publisher = context.socket(zmq.PUB)
        publisher.setsockopt(zmq.LINGER, 0)
        port = publisher.bind_to_random_port("tcp://127.0.0.1")
        config = copy.deepcopy(self.config)
        config["grippers"] = {"left": {"host": "127.0.0.1", "get_port": port}}
        runtime = Runtime(config)
        thread = threading.Thread(target=runtime.gripper_loop)
        thread.start()
        try:
            for payload, position, current in [
                ({"position": .4, "current_ma": 230, "read_ok": True}, .4, 230),
                ({"position": .5, "current_ma": 0, "read_ok": True}, .5, 0),
                ({"position": .6}, .6, None),
                ({"position": .7, "current_ma": -10}, .7, None),
                ({"position": .8, "current_ma": 250, "read_ok": False}, None, None),
            ]:
                with self.subTest(payload=payload):
                    deadline = time.monotonic() + 2
                    while time.monotonic() < deadline:
                        publisher.send_json(payload)
                        time.sleep(.02)
                        hand = runtime.snapshot()["grippers"]["left"]
                        if hand["position"] == position and hand["current_ma"] == current:
                            break
                    else:
                        self.fail(f"feedback not received: {payload}")
            self.assertIsNone(runtime.transport_error)
        finally:
            runtime.stop_event.set()
            thread.join(2)
            publisher.close()
            context.term()
        self.assertFalse(thread.is_alive())


if __name__ == "__main__":
    unittest.main()
