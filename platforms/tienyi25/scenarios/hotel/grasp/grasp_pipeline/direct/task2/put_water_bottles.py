"""Put two held water bottles with the original No.24 Task 2 sequence."""
from .common import Action, run_actions
ACTIONS=(Action("pose","6_forward"),Action("tcp",hand="left",axis="x",meters=.42),Action("tcp",hand="left",axis="z",meters=-.02),Action("tcp",hand="left",axis="x",meters=-.50),Action("pose","7_second_bottle"),Action("tcp",hand="right",axis="x",meters=.40),Action("tcp",hand="right",axis="z",meters=-.02),Action("tcp",hand="right",axis="x",meters=-.40),Action("pose","8_body_0"))
def run(*,station=None,execute=False)->int:
    run_actions(ACTIONS,station=station,execute=execute,settle_seconds=1.); return 0
