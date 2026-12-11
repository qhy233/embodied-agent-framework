from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "agent/navigation/tools/interactive_navigation_points.py"


class InteractivePointsTest(unittest.TestCase):
    def run_tool(self, output: Path, user_input: str, *poses: str) -> subprocess.CompletedProcess[str]:
        command = [sys.executable, str(SCRIPT), str(output), "--dry-run"]
        for pose in poses:
            command.extend(("--pose", pose))
        return subprocess.run(
            command,
            input=user_input,
            text=True,
            capture_output=True,
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
            check=False,
        )

    def test_origin_relative_points_and_demo_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "hotel.json"
            result = self.run_tool(
                output,
                "o\np\nlobby.lift\nc\nstart_point\nlobby.lift\nl\nq\n",
                "10,20,1.5707963267948966",
                "10,21,3.141592653589793",
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            scene = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(
                [node["name"] for node in scene["robots"]],
                ["start_point", "lobby.lift"],
            )
            self.assertAlmostEqual(scene["robots"][1]["x"], 1.0)
            self.assertAlmostEqual(scene["robots"][1]["y"], 0.0)
            self.assertAlmostEqual(scene["robots"][1]["angle"], 90.0)
            self.assertEqual(scene["connections"], [{"fromId": 1, "toId": 2}])

            records = json.loads(
                output.with_name("hotel.points.json").read_text(encoding="utf-8")
            )
            self.assertEqual(records["origin_slam_pose"]["x_m"], 10.0)
            self.assertEqual(records["points"]["lobby.lift"]["slam_pose"]["y_m"], 21.0)

            from agent.navigation.scene_adapter import convert_scene

            route, graph = convert_scene(output, initial_node="start_point")
            self.assertTrue(route.is_file())
            self.assertTrue(graph.is_file())

    def test_explicit_connect_delete_and_pose_view(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "hotel.json"
            result = self.run_tool(
                output,
                "o\np\nlobby.a\nc\nstart_point\nlobby.a\nv\nd\nstart_point\nlobby.a\nq\n",
                "0,0,0",
                "1,0,0",
                "0.5,0,0",
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("逻辑 pose：x=0.500", result.stdout)
            scene = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(scene["connections"], [])


if __name__ == "__main__":
    unittest.main()
