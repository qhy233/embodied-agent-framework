"""Pick two water bottles with wrist YOLO alignment and Direct TCP motion."""
from __future__ import annotations
from .common import Action, run_actions
from grasp.vision.yolo_based_object.water_bottle import detect_water_bottle_alignment
from grasp.vision.yolo_based_object.direct_aligner import apply_water_alignment
from .runtime_delta import invalidate, record_from_first_water

LEFT_PRE=(Action("pose","1_start"),Action("pose","2_first_bottle"))
LEFT_POST=(Action("gripper","close","left"),Action("tcp",hand="left",axis="z",meters=.20))
RIGHT_PRE=(Action("pose","2_second_bottle"),Action("tcp",hand="right",axis="x",meters=.15))
RIGHT_POST=(Action("gripper","close","right"),Action("tcp",hand="right",axis="z",meters=.20))
FINAL=(Action("pose","3_body_0"),Action("pose","4_back"),Action("pose","tuoxie_prepare"),Action("pose","5_arm_prepare"),Action("pose","3_body_0"))

def run(*,station=None,execute=False,allow_blind=False,confidence=.15,desired_depth_m=.142)->int:
    for hand,pre,post in (("left",LEFT_PRE,LEFT_POST),("right",RIGHT_PRE,RIGHT_POST)):
        run_actions(pre,station=station,execute=execute,settle_seconds=1.)
        if execute and not allow_blind:
            try:
                alignment=detect_water_bottle_alignment(hand,confidence=confidence,desired_depth_m=desired_depth_m)
                print(f"water alignment {hand}: X={alignment.move_x_m:+.3f}m Y={alignment.move_y_m:+.3f}m")
                apply_water_alignment(station,alignment,settle_seconds=1.)
            except Exception:
                if hand=="left": invalidate("first-water vision alignment failed")
                raise
            if hand=="left": record_from_first_water(station)
        elif execute:
            if hand=="left": invalidate("first-water vision alignment skipped")
            print(f"警告：{hand}水瓶已显式允许盲抓",flush=True)
        else: print(f"dry-run: {hand} wrist YOLO alignment",flush=True)
        run_actions(post,station=station,execute=execute,settle_seconds=1.)
    run_actions(FINAL,station=station,execute=execute,settle_seconds=1.)
    return 0
