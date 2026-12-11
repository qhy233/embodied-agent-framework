#!/usr/bin/env python3
"""
Stage 5 fixed-course controller using the reference sideways-slope strategy.

Start pose is expected from launchgazebo_stage5.sh:
  x=3.086, y=7.318, z=0.60, yaw ~= 1.577

Strategy:
  bridge forward (+Y) -> side-walk south slope (-X) -> turn east
  -> side-walk west slope (+Y) -> turn south -> side-walk north slope (+X)
  -> flat south walk -> turn west -> jump down -> walk toward stage-6 entry.
"""

import math
import argparse
import time
import rclpy

from utils.cyberdog_api import CyberDogAPI, Pose2D, clamp, wrap_to_pi


CONFIG = {
    "tag": "stage5-sidewalk",
    "initial_recovery_height": 0.255,
    "bridge_yaw": math.radians(90.0),
    "east_yaw": 0.0,
    "south_yaw": math.radians(-90.0),
    "west_yaw": math.pi,
    "bridge_center_x": 3.13,
    "bridge_exit_y": 12.30,
    "south_slope_center_y": 12.42,
    "south_slope_exit_x": -0.15,
    "west_slope_center_x": -0.35,
    "west_slope_exit_y": 15.20,
    "north_slope_center_y": 15.40,
    "north_slope_exit_x": 3.00,
    "east_flat_center_x": 3.13,
    "east_flat_exit_y": 13.60,
    "stage6_entry_x": 1.50,
    "stage6_entry_y": 13.50,
    "stage6_entry_tol": 0.18,
    "bridge_speed": 0.10,
    "slope_side_speed": 0.08,
    "flat_speed": 0.12,
    "final_speed": 0.10,
    "yaw_kp": 2.5,
    "yaw_limit": 0.60,
    "turn_kp": 2.0,
    "turn_limit": 0.50,
    "turn_tol": math.radians(5.0),
    "lateral_kp": 1.0,
    "bridge_lateral_limit": 0.12,
    "slope_forward_limit": 0.15,
    "flat_lateral_limit": 0.16,
    "bridge_gait": 26,
    "slope_gait": 26,
    "flat_gait": 27,
    "bridge_body_height": 0.25,
    "slope_body_height": 0.23,
    "flat_body_height": 0.245,
    "bridge_step_height": (0.06, 0.06),
    "slope_step_height": (0.04, 0.04),
    "flat_step_height": (0.06, 0.06),
    "control_dt": 0.05,
    "roll_limit": math.radians(12.0),
    "pitch_limit": math.radians(26.0),
    "straight_cross_track_abort": 0.18,
    "sidewalk_center_abort": 0.22,
    "sidewalk_yaw_abort": math.radians(12.0),
}


def log(message: str) -> None:
    print(f"[{CONFIG['tag']}] {message}", flush=True)


def check_tilt(pose: Pose2D, phase_name: str) -> bool:
    upright_roll = abs(wrap_to_pi(pose.roll))
    upright_pitch = abs(wrap_to_pi(pose.pitch))
    if upright_roll > CONFIG["roll_limit"] or upright_pitch > CONFIG["pitch_limit"]:
        log(
            f"excessive tilt during {phase_name}: "
            f"rpy=({pose.roll:.2f},{pose.pitch:.2f},{pose.yaw:.2f}) "
            f"upright=({upright_roll:.2f},{upright_pitch:.2f})"
        )
        return False
    return True


def effective_planar_yaw(pose: Pose2D) -> float:
    roll_mag = abs(wrap_to_pi(pose.roll))
    pitch_mag = abs(wrap_to_pi(pose.pitch))
    yaw = pose.yaw
    if roll_mag > (math.pi / 2.0) and pitch_mag > (math.pi / 2.0):
        yaw = wrap_to_pi(yaw + math.pi)
    return yaw


def yaw_error(target_yaw: float, pose: Pose2D) -> float:
    return wrap_to_pi(target_yaw - effective_planar_yaw(pose))


def body_error_to_point(pose: Pose2D, target_x: float, target_y: float, target_yaw: float):
    dx = target_x - pose.x
    dy = target_y - pose.y
    return (
        math.cos(target_yaw) * dx + math.sin(target_yaw) * dy,
        -math.sin(target_yaw) * dx + math.cos(target_yaw) * dy,
    )


def setup_slope_params() -> None:
    log("physical robot: keep factory controller parameters unchanged")


def hold_zero(dog: CyberDogAPI, duration_s: float, gait_id: int = 26, body_height: float = 0.245) -> None:
    end = time.time() + duration_s
    while time.time() < end:
        dog.locomotion_command(
            vx=0.0,
            vy=0.0,
            wz=0.0,
            gait_id=gait_id,
            body_height=body_height,
            step_height=CONFIG["slope_step_height"],
        )
        dog.wait(CONFIG["control_dt"])


def walk_axis_phase(
    dog: CyberDogAPI,
    *,
    name: str,
    speed: float,
    target_yaw: float,
    center_x,
    center_y,
    exit_fn,
    timeout_s: float,
    gait_id: int,
    body_height: float,
    step_height,
    lateral_limit: float,
) -> bool:
    log(f"{name} start")
    start = time.time()
    last_log = 0.0
    while time.time() - start < timeout_s:
        pose = dog.get_pose()
        if not check_tilt(pose, name):
            return False

        ye = yaw_error(target_yaw, pose)
        wz = clamp(CONFIG["yaw_kp"] * ye, -CONFIG["yaw_limit"], CONFIG["yaw_limit"])

        vy = 0.0
        if center_x is not None or center_y is not None:
            tx = pose.x if center_x is None else center_x
            ty = pose.y if center_y is None else center_y
            _body_x, body_y = body_error_to_point(pose, tx, ty, target_yaw)
            if abs(body_y) > CONFIG["straight_cross_track_abort"]:
                log(f"{name} abort: cross-track error {body_y:.3f}m")
                return False
            vy = clamp(CONFIG["lateral_kp"] * body_y, -lateral_limit, lateral_limit)

        dog.locomotion_command(
            vx=speed,
            vy=vy,
            wz=wz,
            gait_id=gait_id,
            body_height=body_height,
            step_height=step_height,
        )

        now = time.time()
        if now - last_log >= 1.0:
            planar_yaw = effective_planar_yaw(pose)
            log(f"{name} pose=({pose.x:.2f},{pose.y:.2f},{planar_yaw:.2f}) cmd=({speed:.2f},{vy:.2f},{wz:.2f})")
            last_log = now

        if exit_fn(pose):
            hold_zero(dog, 0.7, gait_id=gait_id, body_height=body_height)
            log(f"{name} complete")
            return True
        dog.wait(CONFIG["control_dt"])

    log(f"{name} timeout")
    return False


def sidewalk_phase(
    dog: CyberDogAPI,
    *,
    name: str,
    target_yaw: float,
    center_x,
    center_y,
    exit_fn,
    timeout_s: float,
) -> bool:
    log(f"{name} start")
    start = time.time()
    last_log = 0.0
    while time.time() - start < timeout_s:
        pose = dog.get_pose()
        if not check_tilt(pose, name):
            return False

        tx = pose.x if center_x is None else center_x
        ty = pose.y if center_y is None else center_y
        body_x, _body_y = body_error_to_point(pose, tx, ty, target_yaw)
        if abs(body_x) > CONFIG["sidewalk_center_abort"]:
            log(f"{name} abort: slope-center error {body_x:.3f}m")
            return False
        forward = clamp(CONFIG["lateral_kp"] * body_x, -CONFIG["slope_forward_limit"], CONFIG["slope_forward_limit"])
        ye = yaw_error(target_yaw, pose)
        if abs(ye) > CONFIG["sidewalk_yaw_abort"]:
            log(f"{name} abort: yaw error {math.degrees(ye):.1f}deg")
            return False
        wz = clamp(CONFIG["yaw_kp"] * ye, -CONFIG["yaw_limit"], CONFIG["yaw_limit"])

        dog.locomotion_command(
            vx=forward,
            vy=CONFIG["slope_side_speed"],
            wz=wz,
            gait_id=CONFIG["slope_gait"],
            body_height=CONFIG["slope_body_height"],
            step_height=CONFIG["slope_step_height"],
        )

        now = time.time()
        if now - last_log >= 1.0:
            log(
                f"{name} pose=({pose.x:.2f},{pose.y:.2f},{effective_planar_yaw(pose):.2f}) "
                f"body_x={body_x:.2f} cmd=({forward:.2f},{CONFIG['slope_side_speed']:.2f},{wz:.2f})"
            )
            last_log = now

        if exit_fn(pose):
            hold_zero(dog, 0.8, gait_id=CONFIG["slope_gait"], body_height=CONFIG["slope_body_height"])
            log(f"{name} complete")
            return True
        dog.wait(CONFIG["control_dt"])

    log(f"{name} timeout")
    return False


def turn_to_yaw(dog: CyberDogAPI, target_yaw: float, name: str, timeout_s: float = 15.0) -> bool:
    log(f"{name} start target={target_yaw:.2f}")
    start = time.time()
    last_log = 0.0
    while time.time() - start < timeout_s:
        pose = dog.get_pose()
        if not check_tilt(pose, name):
            return False
        err = yaw_error(target_yaw, pose)
        if abs(err) <= CONFIG["turn_tol"]:
            hold_zero(dog, 0.5, gait_id=CONFIG["slope_gait"], body_height=CONFIG["slope_body_height"])
            log(f"{name} complete yaw={effective_planar_yaw(pose):.2f}")
            return True
        wz = clamp(CONFIG["turn_kp"] * err, -CONFIG["turn_limit"], CONFIG["turn_limit"])
        dog.locomotion_command(
            vx=0.0,
            vy=0.0,
            wz=wz,
            gait_id=CONFIG["slope_gait"],
            body_height=CONFIG["slope_body_height"],
            step_height=CONFIG["slope_step_height"],
        )
        now = time.time()
        if now - last_log >= 0.8:
            log(f"{name} yaw={effective_planar_yaw(pose):.2f} raw_yaw={pose.yaw:.2f} err={err:.2f} wz={wz:.2f}")
            last_log = now
        dog.wait(CONFIG["control_dt"])
    log(f"{name} timeout")
    return False


def jump_down(dog: CyberDogAPI, motion_id: int) -> bool:
    log("jump_down start")
    return dog.official_motion(motion_id, timeout_s=20.0)


def walk_to_stage6_entry(dog: CyberDogAPI) -> bool:
    def arrived(pose: Pose2D) -> bool:
        return math.hypot(pose.x - CONFIG["stage6_entry_x"], pose.y - CONFIG["stage6_entry_y"]) <= CONFIG["stage6_entry_tol"]

    log("walk_to_stage6_entry start")
    start = time.time()
    last_log = 0.0
    while time.time() - start < 35.0:
        pose = dog.get_pose()
        if not check_tilt(pose, "walk_to_stage6_entry"):
            return False
        dx = CONFIG["stage6_entry_x"] - pose.x
        dy = CONFIG["stage6_entry_y"] - pose.y
        dist = math.hypot(dx, dy)
        if dist <= CONFIG["stage6_entry_tol"]:
            hold_zero(dog, 0.6, gait_id=CONFIG["flat_gait"], body_height=CONFIG["flat_body_height"])
            log(f"stage6 entry reached pose=({pose.x:.2f},{pose.y:.2f},{effective_planar_yaw(pose):.2f})")
            return True
        target_yaw = math.atan2(dy, dx)
        ye = yaw_error(target_yaw, pose)
        vx = clamp(CONFIG["final_speed"] * max(0.35, 1.0 - 0.45 * abs(ye)), 0.06, CONFIG["final_speed"])
        wz = clamp(1.2 * ye, -0.35, 0.35)
        dog.locomotion_command(
            vx=vx,
            vy=0.0,
            wz=wz,
            gait_id=CONFIG["flat_gait"],
            body_height=CONFIG["flat_body_height"],
            step_height=CONFIG["flat_step_height"],
        )
        now = time.time()
        if now - last_log >= 1.0:
            log(
                f"final walk pose=({pose.x:.2f},{pose.y:.2f},{effective_planar_yaw(pose):.2f}) "
                f"dist={dist:.2f} cmd=({vx:.2f},{wz:.2f})"
            )
            last_log = now
        dog.wait(CONFIG["control_dt"])
    log("walk_to_stage6_entry timeout")
    return False


def run(start_phase: int = 1, namespace: str = "/mi_desktop_48_b0_2d_7a_ff_fe",
        minimum_soc: int = 40, authorize_jump: bool = False,
        jump_motion_id: int = 0, end_phase: int = 10) -> bool:
    if start_phase != 1:
        raise RuntimeError("physical version currently requires --start-phase 1")
    if end_phase < start_phase:
        raise RuntimeError("--end-phase must be >= --start-phase")
    rclpy.init()
    dog = CyberDogAPI(namespace=namespace, minimum_soc=minimum_soc)
    dog.start()
    xy_span, yaw_span = dog.stabilize_and_reset_anchor()
    log(f"odom stable: span={xy_span:.4f}m yaw={math.degrees(yaw_span):.3f}deg")
    log(f"start pose: {dog.format_pose()} start_phase={start_phase}")

    try:
        dog.recovery_stand(body_height=CONFIG["initial_recovery_height"], settle_s=3.5)

        if start_phase <= 1 and not walk_axis_phase(
            dog,
            name="phase1_bridge_forward",
            speed=CONFIG["bridge_speed"],
            target_yaw=CONFIG["bridge_yaw"],
            center_x=CONFIG["bridge_center_x"],
            center_y=None,
            exit_fn=lambda p: p.y >= CONFIG["bridge_exit_y"],
            timeout_s=90.0,
            gait_id=CONFIG["bridge_gait"],
            body_height=CONFIG["bridge_body_height"],
            step_height=CONFIG["bridge_step_height"],
            lateral_limit=CONFIG["bridge_lateral_limit"],
        ):
            return False
        if end_phase == 1:
            return True

        if start_phase <= 6:
            setup_slope_params()

        if start_phase <= 2 and not sidewalk_phase(
            dog,
            name="phase2_south_slope_sidewalk",
            target_yaw=CONFIG["bridge_yaw"],
            center_x=None,
            center_y=CONFIG["south_slope_center_y"],
            exit_fn=lambda p: p.x <= CONFIG["south_slope_exit_x"],
            timeout_s=120.0,
        ):
            return False
        if end_phase == 2:
            return True

        if start_phase <= 3 and not turn_to_yaw(dog, CONFIG["east_yaw"], "phase3_turn_east", timeout_s=20.0):
            return False
        if end_phase == 3:
            return True

        if start_phase <= 4 and not sidewalk_phase(
            dog,
            name="phase4_west_slope_sidewalk",
            target_yaw=CONFIG["east_yaw"],
            center_x=CONFIG["west_slope_center_x"],
            center_y=None,
            exit_fn=lambda p: p.y >= CONFIG["west_slope_exit_y"],
            timeout_s=120.0,
        ):
            return False
        if end_phase == 4:
            return True

        if start_phase <= 5 and not turn_to_yaw(dog, CONFIG["south_yaw"], "phase5_turn_south", timeout_s=20.0):
            return False
        if end_phase == 5:
            return True

        if start_phase <= 6 and not sidewalk_phase(
            dog,
            name="phase6_north_slope_sidewalk",
            target_yaw=CONFIG["south_yaw"],
            center_x=None,
            center_y=CONFIG["north_slope_center_y"],
            exit_fn=lambda p: p.x >= CONFIG["north_slope_exit_x"],
            timeout_s=120.0,
        ):
            return False
        if end_phase == 6:
            return True

        if start_phase <= 7 and not turn_to_yaw(dog, CONFIG["south_yaw"], "phase7_confirm_south", timeout_s=8.0):
            return False
        if end_phase == 7:
            return True

        if start_phase <= 8 and not walk_axis_phase(
            dog,
            name="phase8_east_flat_south",
            speed=CONFIG["flat_speed"],
            target_yaw=CONFIG["south_yaw"],
            center_x=CONFIG["east_flat_center_x"],
            center_y=None,
            exit_fn=lambda p: p.y <= CONFIG["east_flat_exit_y"],
            timeout_s=45.0,
            gait_id=CONFIG["flat_gait"],
            body_height=CONFIG["flat_body_height"],
            step_height=CONFIG["flat_step_height"],
            lateral_limit=CONFIG["flat_lateral_limit"],
        ):
            return False
        if end_phase == 8:
            return True

        if start_phase <= 9 and not turn_to_yaw(dog, CONFIG["west_yaw"], "phase9_turn_west", timeout_s=15.0):
            return False

        if start_phase <= 9:
            if not authorize_jump or jump_motion_id <= 0:
                raise RuntimeError(
                    "stopped before jump: pass verified --jump-motion-id and "
                    "--authorization AUTHORIZE-STAGE5-REAL-JUMP")
            jump_down(dog, jump_motion_id)
            dog.recovery_stand(body_height=CONFIG["initial_recovery_height"], settle_s=5.5)
        if end_phase == 9:
            return True

        if start_phase <= 10 and not walk_to_stage6_entry(dog):
            return False

        log(f"stage5 sidewalk fixed complete: {dog.format_pose()}")
        return True
    finally:
        dog.stop()
        dog.shutdown()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run fixed Stage 5 sidewalk strategy.")
    parser.add_argument("--start-phase", type=int, default=1, choices=range(1, 11))
    parser.add_argument("--end-phase", type=int, default=10, choices=range(1, 11))
    parser.add_argument("--namespace", default="/mi_desktop_48_b0_2d_7a_ff_fe")
    parser.add_argument("--minimum-soc", type=int, default=40)
    parser.add_argument("--jump-motion-id", type=int, default=0)
    parser.add_argument("--authorization", default="")
    args = parser.parse_args()
    ok = run(start_phase=args.start_phase, namespace=args.namespace,
             minimum_soc=args.minimum_soc,
             authorize_jump=args.authorization == "AUTHORIZE-STAGE5-REAL-JUMP",
             jump_motion_id=args.jump_motion_id, end_phase=args.end_phase)
    raise SystemExit(0 if ok else 2)
