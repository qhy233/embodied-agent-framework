import math
import time

def publish_body_joint_command(robot_station, target) -> None:
    """向 body topic 发布 [腿1, 腿2, 腰俯仰, 腰偏航] 四关节目标（rad）。"""
    command = [float(value) for value in target]
    if len(command) != 4:
        raise ValueError(f"body 关节目标必须为 4 维，实际为 {len(command)} 维")
    if not all(math.isfinite(value) for value in command):
        raise ValueError(f"body 关节目标必须均为有限数值：{command}")
    robot = robot_station.get_robot_handle().get("robot")
    robot.mc.direct_ctrler.act_jointspace_body_controller(command)
    time.sleep(0.2)
    
def publish_body_height_command(
    robot_station,
    *,
    height: float,
    yaw: float,
    pitch: float = 0.0,
) -> None:
    """按现有身高语义换算关节角，并通过 body topic 一次性下发腰腿目标。"""
    height = robot_station._MIN_LEG_HEIGHT_M + (robot_station._MAX_LEG_HEIGHT_M - robot_station._MIN_LEG_HEIGHT_M) * height
    waist_pitch, rad_51, rad_52 = robot_station.leg_height_to_joint_radians(height)
    waist_pitch += float(pitch)
    publish_body_joint_command(
        robot_station,
        [rad_52, rad_51, waist_pitch, yaw],
    )
