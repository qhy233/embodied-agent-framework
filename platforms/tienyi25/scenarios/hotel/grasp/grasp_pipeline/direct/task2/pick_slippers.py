"""Pick left and right slippers using coarse poses plus TCP down/up."""
from .common import Action, run_actions
from .runtime_delta import apply as apply_delta
LEFT_PRE=(Action("pose","tuoxie_prepare"),Action("pose","9_tuoxie_leftarm"),Action("pose","10_tuoxie_wrist"))
LEFT_POST=(Action("gripper","set","left",ratio=.3),Action("tcp",hand="left",axis="z",meters=-.09),Action("gripper","close","left"),Action("tcp",hand="left",axis="z",meters=.10),Action("pose","11_body_0"))
RIGHT_PRE=(Action("pose","tuoxie_prepare"),Action("pose","12_tuoxie_rightarm"),Action("pose","13_tuoxie_wrist2"))
RIGHT_POST=(Action("gripper","set","right",ratio=.3),Action("tcp",hand="right",axis="z",meters=-.09),Action("gripper","close","right"),Action("tcp",hand="right",axis="z",meters=.09),Action("pose","14_body_0"),Action("pose","tuoxie_prepare"),Action("pose","1_start"))
def run(*,station=None,execute=False,use_delta=False)->int:
    for hand,mode,pre,post in (("left","left_slipper",LEFT_PRE,LEFT_POST),("right","right_slipper",RIGHT_PRE,RIGHT_POST)):
        run_actions(pre,station=station,execute=execute,settle_seconds=1.)
        if execute and use_delta: apply_delta(station,hand,mode)
        else: print(f"delta alignment disabled for {hand}/{mode}" if execute else f"dry-run: {hand} delta alignment mode={mode} enabled={use_delta}",flush=True)
        run_actions(post,station=station,execute=execute,settle_seconds=1.)
    return 0
