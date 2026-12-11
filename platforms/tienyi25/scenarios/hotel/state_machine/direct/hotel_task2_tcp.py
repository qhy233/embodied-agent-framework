#!/usr/bin/env python3
"""Task 2 navigation state machine using packaged Direct TCP pipelines."""
from pathlib import Path
import sys

AGENT_ROOT=Path(__file__).resolve().parents[2]
if str(AGENT_ROOT) not in sys.path: sys.path.insert(0,str(AGENT_ROOT))

from grasp.grasp_pipeline.direct.task2 import pick_slippers,pick_towel,pick_water_bottles,put_water_bottles
from state_machine.direct import hotel_task_2 as base

def _adapter(pipeline,*,supports_delta:bool=False):
    def run(argv:list[str],*,station)->int:
        kwargs={"station":station,"execute":"--execute" in argv}
        if supports_delta: kwargs["use_delta"]="--use-delta-align" in argv
        return pipeline(**kwargs)
    return run

base.GRASP_PIPELINES.update({"task2_pick_water":_adapter(pick_water_bottles),"task2_put_water":_adapter(put_water_bottles),"task2_pick_slippers":_adapter(pick_slippers,supports_delta=True),"task2_pick_towel":_adapter(pick_towel,supports_delta=True)})
Step=base.Step
TASK=(
 Step("json-pose","task2",name="all_prepare_low"),Step("json-pose","task2",name="all_prepare_high"),Step("gripper","open",hand="both"),
 Step("navigate","center_1"),Step("navigate","left_water_1"),Step("grasp","task2_pick_water"),Step("navigate","center_1"),Step("navigate","start_point"),
 Step("navigate","put_maojin_1"),Step("navigate","put_water_1"),Step("navigate","put_water_2"),Step("grasp","task2_put_water"),Step("navigate","put_water_1"),Step("navigate","start_point"),
 Step("navigate","center_3"),Step("navigate","left_tuoxie"),Step("grasp","task2_pick_slippers",use_delta_align=True),Step("navigate","center_3"),Step("navigate","start_point"),
 Step("navigate","center_4"),Step("navigate","left_maojin_1"),Step("grasp","task2_pick_towel",use_delta_align=True),Step("navigate","center_4"),Step("navigate","start_point"),
)
def main()->int:
    old=base.TASK; base.TASK=TASK
    try: return base.main()
    finally: base.TASK=old
if __name__=="__main__": raise SystemExit(main())
