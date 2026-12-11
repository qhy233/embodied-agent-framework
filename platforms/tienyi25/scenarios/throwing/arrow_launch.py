"""投出右手里的箭：握紧 -> 进投掷预备位 -> 交出臂控制权甩臂 -> 收回控制权。

与 arrow_throw.py 分工：那个是底层甩臂本身，按控制周期流式下发关节位置，只依赖
settings 和 numpy；这里是它外面的一层序列，负责投掷前后的手型、预备位与控制权交接。
主流程里这一段只有一处，收成函数是为了让 touhu_typro 的任务 2/3 段落读起来是
"准备 -> 投 -> 收"三步，而不是四十行控制权与 sleep 混在一起。

控制权交接是这段的要点：甩臂走 xrocs 位置流式接口，必须先 deactivate 掉所有控制器
并 disable_arm 交出手臂，投完再切回位置环高刚度（set_arm_mode(3)）并重新使能，
否则后续的 QP / MoveIt 动作会拿不到手臂。
"""

from __future__ import annotations

import time

import settings
from arm_motion import direct_act_joints
from arrow_throw import throw_arrow

# 出手时刻，归一化到 swing_s 之前的秒数；标定见 AIM_CALIBRATION.md，
# 想按实测距离现算就用 aim.solve() 的结果覆盖这个默认值
_DEFAULT_RELEASE_TIME_S = 0.215
# 投前再确认握紧：灵巧手一次下发偶尔不到位，重复这么多次、每次间隔这么久
_GRIP_REPEAT = 10
_GRIP_INTERVAL_S = 0.1


def prepare_and_throw(
    station, *, release_time_s: float = _DEFAULT_RELEASE_TIME_S, warn=None
) -> bool:
    """右手握紧、进投掷预备位、甩臂投出，再把手臂控制权收回来。

    调用前提是右手已经握着箭、腰已转到面向壶、底盘已在投掷点。
    warn 传入时按 (succeeded, step_desc) 回调；不传则失败只打印。
    返回是否成功进入投掷预备位——甩臂本身是流式下发，没有成败回报。
    """
    robot = station.get_robot_handle().get("robot")

    # 1 进入携箭安全姿态前再确认抓紧，多次下发防止松脱
    for _ in range(_GRIP_REPEAT):
        station.execute_action({"hand": {"position": {"right": settings.HANDS["grip"]}}})
        time.sleep(_GRIP_INTERVAL_S)

    # 2 后摆与甩臂交给 throw_arrow 流式下发，这里只把右臂带到 PRE。
    #   先回 ready 再进预备位，避免直接过去时蹭到身体。
    # direct_act_joints(station, "right", settings.PRESETS["ready"]["right_arm"])
    prepared = direct_act_joints(
        station, "right", settings.PRESETS["throw_ready"]["right_arm"]
    )
    if warn is not None:
        warn(prepared, "进入投掷预备位")
    elif not prepared:
        print("进入投掷预备位未成功", flush=True)
    time.sleep(1.0)

    # 3 交出手臂控制权，甩臂投掷；灵巧手在预设释放时刻松开箭
    robot.mc.deactivate_all_controllers(via_http=True, timeout_sec=3.0)
    robot.mc.disable_arm()
    time.sleep(0.5)
    throw_arrow(station, release_time=release_time_s)
    time.sleep(2.0)

    # 4 投完切回位置环高刚度并重新使能，把手臂交还给 QP / MoveIt
    robot.mc.set_arm_mode(3, timeout_sec=3.0)
    robot.mc.enable_arm(timeout_sec=3.0)
    time.sleep(0.5)
    return prepared
