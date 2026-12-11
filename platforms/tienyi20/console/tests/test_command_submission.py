"""Offline checks for single-pass command construction."""
import json
from pathlib import Path
import unittest
from unittest.mock import Mock

from server import Service


class CommandSubmissionTests(unittest.TestCase):
    def test_live_submission_builds_and_sends_once(self):
        config=json.loads((Path(__file__).resolve().parents[1]/"config.json").read_text())
        service=Service(config,demo=True)
        service.allow_motion=True
        service.dry_run=False
        service.runtime=Mock(connected=True)
        service.leg_test.update=Mock(return_value={"pending":False})
        plan={"topics":{},"grippers":{"left":{"target_joint":0.5}}}
        builder=Mock(return_value=plan)
        result=service.execute_builder(builder,"offline command")
        builder.assert_called_once()
        service.runtime.send.assert_called_once_with(plan)
        self.assertTrue(result["sent"])
        self.assertEqual(service.last_task["state"],"sent")

    def test_invalid_plan_sends_nothing(self):
        config=json.loads((Path(__file__).resolve().parents[1]/"config.json").read_text())
        service=Service(config,demo=True)
        service.allow_motion=True
        service.dry_run=False
        service.runtime=Mock(connected=True)
        service.leg_test.update=Mock(return_value={"pending":False})
        builder=Mock(side_effect=ValueError("invalid command"))
        with self.assertRaises(ValueError):
            service.execute_builder(builder,"offline command")
        service.runtime.send.assert_not_called()


if __name__=="__main__":
    unittest.main()
