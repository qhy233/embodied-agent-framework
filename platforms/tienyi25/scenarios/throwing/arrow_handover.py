"""胸前换手：用 MoveIt 关节空间逐点回放录制的双臂+双手节点。

节点尚未录制，config/presets.json 里 handover_nodes 为空表，此时 handover()
直接返回 True 不动手臂。录制后每个节点形如：

    {
      "name": "left_0",
      "left_arm":   [7 个关节角，单位弧度],
      "right_arm":  [7 个关节角，单位弧度],
      "left_hand":  [6 个 BrainCo 原始位置，0-1000],
      "right_hand": [6 个 BrainCo 原始位置，0-1000]
    }

顺序按动作分组：左手持箭移到胸前 → 右手两阶段靠近并闭合接箭 → 左手松开撤离
→ 右臂携箭进入过渡位。
"""

from __future__ import annotations

import time
from typing import Any

import settings
from arm_motion import moveit_joints


def handover_nodes() -> list[dict]:
    """读取录制的换手节点；未录制时返回空表。"""
    return list(settings.PRESETS.get("handover_nodes") or [])


def handover(station: Any) -> bool:
    """逐节点回放换手序列，每个节点到位后下发录制的双手手型。"""
    nodes = handover_nodes()
    if not nodes:
        print("换手节点尚未录制，跳过换手", flush=True)
        return True
    hand_settle_s = float(settings.TASK["handover"]["hand_settle_s"])
    previous_arms = None
    for node in nodes:
        print(f"换手节点 {node['name']}", flush=True)
        arms = (node["left_arm"], node["right_arm"])
        # 与上一节点双臂目标相同的节点只切手型，不重复规划
        if arms != previous_arms and not moveit_joints(
            station, left=node["left_arm"], right=node["right_arm"]
        ):
            print(f"换手节点 {node['name']} 未完成", flush=True)
            return False
        previous_arms = arms
        station.execute_action(
            {
                "hand": {
                    "position": {
                        "left": [float(value) for value in node["left_hand"]],
                        "right": [float(value) for value in node["right_hand"]],
                    }
                }
            }
        )
        time.sleep(hand_settle_s)
    return True
