"""Pick the towel with the original No.24 right-hand sequence."""
from .common import Action, run_actions
from .runtime_delta import apply as apply_delta
PRE=(Action("pose","tuoxie_prepare"),Action("pose","15_tolwer_arm"),Action("pose","6_forward"))
POST=(Action("tcp",hand="right",axis="z",meters=-.12),Action("gripper","close","right"),Action("tcp",hand="right",axis="z",meters=.15),Action("pose","3_body_0"),Action("pose","tuoxie_prepare"),Action("pose","1_start"))
def run(*,station=None,execute=False,use_delta=False)->int:
    run_actions(PRE,station=station,execute=execute,settle_seconds=1.)
    if execute and use_delta: apply_delta(station,"right","front")
    else: print("delta alignment disabled for right/front" if execute else f"dry-run: right towel delta alignment mode=front enabled={use_delta}",flush=True)
    run_actions(POST,station=station,execute=execute,settle_seconds=1.); return 0
