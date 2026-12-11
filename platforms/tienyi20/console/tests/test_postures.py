"""Offline trajectory, alias and xrocs execution tests. No nodes or hardware."""
import copy
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.request
from unittest.mock import Mock, patch

import numpy as np

from core import GROUPS
from postures import PosturePlanner, quintic
from posture_session import PostureSession
from server import Service, ROOT, Handler, ThreadingHTTPServer


class PostureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.current = {g:[0.]*len(s["joints"]) for g,s in GROUPS.items()}
        self.settings = {"speed_scale":.2,"control_hz":30,"path_samples":15,"compact_path":True,
                         "stage_order":["arms","body"],"moveit_timeout_s":60,"station_config":"/unused",
                         "aliases":{"准备":{"file":"target.json","description":"准备姿态"},
                                    "收拢":{"file":"fold.json","description":"收臂"}}}
        self.target = {"head":[.01,.02,.03],"waist":[.02,.03],"leg":[-.04,.02],
                       "left_arm":[.1,.2,0.,-.4,0.,0.,0.],
                       "right_arm":[.2,-.1,0.,-.2,0.,0.,0.]}
        (self.root/"target.json").write_text(json.dumps(self.target))
        (self.root/"fold.json").write_text(json.dumps({"left_arm":[0.]*7,"right_arm":[0.]*7}))
        (self.root/"postures.json").write_text(json.dumps(self.settings))
        self.planner = PosturePlanner(self.settings,self.root)

    def test_quintic_endpoints_and_monotonicity(self):
        self.assertEqual(quintic(0),(0,0,0))
        self.assertEqual(quintic(1),(1,0,0))
        self.assertTrue(all(quintic(float(t))[1]>=0 for t in np.linspace(0,1,101)))
        self.assertAlmostEqual(quintic(.5)[1],1.875)

    def test_alias_resolves_file_and_saved_speed_is_ignored(self):
        first = self.planner.plan(self.current,alias="准备")
        p={**self.target,"speed":{"head":999,"left_arm":0.00001}}
        (self.root/"target.json").write_text(json.dumps(p))
        self.assertEqual(first,self.planner.plan(self.current,alias="准备"))
        self.settings["aliases"]["新名称"]=self.settings["aliases"].pop("准备")
        self.assertEqual(self.planner.plan(self.current,alias="新名称")["file"],"target.json")

    def test_body_joints_share_phase_and_exact_final_positions(self):
        plan = self.planner.plan(self.current,alias="准备")
        body = next(s for s in plan["stages"] if s["kind"]=="body")
        for frame in body["frames"]:
            ratios = [q/end for g,a in frame["action"].items()
                      for q,end in zip(a["position"],self.target[g]) if end]
            self.assertLess(max(ratios)-min(ratios),1e-12)
            self.assertFalse("arm" in frame["action"])
        for g in ("head","waist","leg"):
            np.testing.assert_allclose(body["frames"][-1]["action"][g]["position"],self.target[g],atol=1e-14)
        self.assertEqual(body["frames"][-1]["action"]["leg"]["position"],[-.04,.02])

    def test_scale_changes_computed_timing_and_moveit_scales(self):
        slow=self.planner.plan(self.current,alias="准备")
        self.settings["speed_scale"]*=2
        fast=self.planner.plan(self.current,alias="准备")
        self.assertAlmostEqual(slow["estimated_duration_s"],2*fast["estimated_duration_s"])
        arm=next(s for s in fast["stages"] if s["kind"]=="arms")["moveit"]
        self.assertEqual(arm["vel_scale"],.4)
        self.assertAlmostEqual(arm["acc_scale"],.16)

    def test_explicit_via_cannot_be_bypassed_by_envelope_scoring(self):
        self.settings["aliases"]["准备"]["via"]=["收拢"]
        current=copy.deepcopy(self.current)
        current["left_arm"]=[.3]*7
        plan=self.planner.plan(current,alias="准备")
        arms=[s for s in plan["stages"] if s["kind"]=="arms"]
        self.assertEqual(len(arms),2)
        self.assertEqual(arms[0]["moveit"]["left_target_joints"],[0.]*7)
        self.assertEqual(arms[1]["moveit"]["left_target_joints"],self.target["left_arm"])
        self.assertNotIn("geometry",plan)
        self.assertFalse(plan["planning_checked"])

    def test_body_first_is_explicit_in_configuration(self):
        self.settings["stage_order"]=["body","arms"]
        plan=self.planner.plan(self.current,alias="准备")
        self.assertEqual([s["kind"] for s in plan["stages"]],["body","arms"])

    def test_no_change_has_no_motion_stage(self):
        (self.root/"target.json").write_text(json.dumps(self.current))
        self.assertEqual(self.planner.plan(self.current,alias="准备")["stages"],[])

    def test_unknown_alias_and_missing_file_fail_before_execution(self):
        with self.assertRaises(KeyError):self.planner.plan(self.current,alias="missing")
        (self.root/"target.json").unlink()
        with self.assertRaises(FileNotFoundError):self.planner.plan(self.current,alias="准备")

    def fake_session(self):
        session=PostureSession(self.root/"postures.json",self.root)
        station=Mock()
        station.config={"max_state_age_seconds":1.}
        station.snapshot.return_value={'groups':{g:{'values_rad':q,'valid':True,'age_seconds':0.} for g,q in self.current.items()}}
        activation=patch('posture_session.activate_controllers')
        activation.start();self.addCleanup(activation.stop)
        output=patch('posture_session.hardware_output');output.start();self.addCleanup(output.stop)
        session.settings['arm_controllers']=json.loads((ROOT/'postures.json').read_text())['arm_controllers']
        session.runtime=station
        session.moveit=Mock()
        session.moveit.reach_joints_and_wait.return_value=True
        session.planner_status=Mock(return_value={'planning_scene_service':True})
        body=patch('posture_session.execute_body',side_effect=lambda owner,stage:station.body_stage(stage))
        body.start();self.addCleanup(body.stop)
        self.addCleanup(session.close)
        return session,station

    def test_executor_uses_moveit_for_both_arms_and_station_for_body(self):
        session,station=self.fake_session()
        with patch.object(session.cancel,"wait",return_value=False):
            submitted=session.submit(alias="准备")
            session.thread.join(3)
        self.assertEqual(session.job["state"],"completed")
        moveit=session.moveit
        moveit.reach_joints_and_wait.assert_called_once()
        kw=moveit.reach_joints_and_wait.call_args.kwargs
        self.assertEqual(kw["motion_mode"],"dual_arm")
        np.testing.assert_allclose(kw["left_target_joints"].get_radian_ndarray(),self.target["left_arm"])
        self.assertTrue(station.body_stage.called)
        self.assertTrue(all(not (set(c.args[0]["groups"]) & {"left_arm","right_arm"}) for c in station.body_stage.call_args_list))
        self.assertEqual(submitted["id"],session.job["id"])

    def test_failure_exposes_traceback_and_stops_later_stages(self):
        session,station=self.fake_session()
        session.moveit.reach_joints_and_wait.return_value=False
        # Force arms first so body actions can be checked after a failed arm task.
        session.planner.settings["stage_order"]=["arms","body"]
        with patch("posture_session.traceback.print_exc"):
            session.submit(alias="准备")
            session.thread.join(3)
        self.assertEqual(session.job["state"],"failed")
        self.assertIn("MoveIt",session.job["traceback"])
        station.body_stage.assert_not_called()

    def test_cancellation_and_single_task_ownership(self):
        session,station=self.fake_session()
        entered,release=threading.Event(),threading.Event()
        def wait(**kwargs):
            entered.set();release.wait(3);return True
        session.planner.settings["stage_order"]=["arms","body"]
        session.moveit.reach_joints_and_wait.side_effect=wait
        session.submit(alias="准备")
        self.assertTrue(entered.wait(2))
        with self.assertRaises(RuntimeError):session.submit(alias="准备")
        session.cancel.set();release.set();session.thread.join(3)
        self.assertEqual(session.job["state"],"cancelled")
        station.body_stage.assert_not_called()

    def test_preview_and_capture_include_leg_without_motion(self):
        cfg=json.loads((ROOT/"config.json").read_text())
        cfg["postures_file"]=str(self.root/"postures.json")
        service=Service(cfg,demo=True)
        service.pose_dir=self.root
        service.postures.planner.pose_dir=self.root
        service.runtime.connect()
        service.runtime.send=Mock(side_effect=AssertionError("hardware send"))
        service.postures.submit=Mock(side_effect=AssertionError("job submit"))
        service.dry_run=False
        response=service.post("/api/postures/preview",{"alias":"准备"})
        self.assertFalse(response["accepted"])
        service.post("/api/poses/save",{"filename":"captured","groups":["waist","leg"],"include_grippers":False})
        saved=json.loads((self.root/"captured.json").read_text())
        self.assertEqual(set(saved),{"waist","leg"})
        service.runtime.send.assert_not_called()
        service.postures.submit.assert_not_called()

    def test_speed_setting_only_changes_posture_config(self):
        cfg=json.loads((ROOT/"config.json").read_text())
        cfg["postures_file"]=str(self.root/"postures.json")
        service=Service(cfg,demo=True)
        service.runtime.send=Mock()
        before=copy.deepcopy(service.config)
        service.post("/api/postures/speed",{"speed_scale":.3})
        self.assertEqual(service.config,before)
        self.assertEqual(json.loads((self.root/"postures.json").read_text())["speed_scale"],.3)
        service.runtime.send.assert_not_called()

    def test_http_alias_preview_is_readonly_and_page_has_controls(self):
        cfg=json.loads((ROOT/"config.json").read_text())
        cfg["postures_file"]=str(self.root/"postures.json")
        service=Service(cfg,demo=True)
        service.postures.planner.pose_dir=self.root
        service.runtime.connect()
        service.runtime.send=Mock(side_effect=AssertionError("hardware"))
        service.postures.submit=Mock(side_effect=AssertionError("execute"))
        http=ThreadingHTTPServer(("127.0.0.1",0),Handler);http.service=service
        thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start()
        try:
            base=f"http://127.0.0.1:{http.server_port}"
            with urllib.request.urlopen(base+"/") as r:
                page=r.read().decode()
            for element in ("posture-alias","posture-scale","posture-preview","posture-move"):
                self.assertIn('id="'+element+'"',page)
            request=urllib.request.Request(base+"/api/postures/preview",
                data=json.dumps({"alias":"准备"}).encode(),headers={"Content-Type":"application/json"})
            with urllib.request.urlopen(request) as r:
                result=json.load(r)
            self.assertFalse(result["accepted"])
            self.assertEqual(result["plan"]["alias"],"准备")
            service.runtime.send.assert_not_called()
            service.postures.submit.assert_not_called()
        finally:
            http.shutdown();http.server_close();thread.join()


if __name__=="__main__":
    unittest.main()
