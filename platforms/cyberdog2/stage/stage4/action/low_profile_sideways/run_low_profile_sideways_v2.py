#!/usr/bin/env python3
"""Smooth low-profile lateral wave gait using Xiaomi Motion.run_sequence.

Version 2 removes the moonwalk airborne transitions and fore/aft foot sweep
used by v1.  It is validation-only unless both --confirm and the exact
authorization token are supplied.
"""

import argparse
import os
import signal
import subprocess
import sys
import time

import rclpy


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
COMMON_FALLBACK = "/home/mi/codex_work/8_9_qhy_low_profile_success"
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
if COMMON_FALLBACK not in sys.path:
    sys.path.append(COMMON_FALLBACK)

from robot_motion_common import DEFAULT_NS, MOTOR_NORMAL, RobotMotionNode, validate_bms


RECOVERY_STAND = 111
AUTHORIZATION = "RUN-LOW-SIDEWAYS-V2"

PROFILES = {
    # First hardware check for the new always-supported wave sequence.
    "micro": {
        "cycles": 1,
        "lateral_speed": 0.020,
        "body_offset_z": -0.040,
        "stride": 0.008,
        "swing_height": 0.020,
        "forward_compensation": 0.0,
    },
    # Visually useful short direction and drift test.
    "calibration": {
        "cycles": 2,
        "lateral_speed": 0.025,
        "body_offset_z": -0.040,
        "stride": 0.010,
        "swing_height": 0.020,
        "forward_compensation": 0.0,
    },
    # Lower, but still leaves more leg authority than v1's -0.060 m setting.
    "low": {
        "cycles": 4,
        "lateral_speed": 0.030,
        "body_offset_z": -0.050,
        "stride": 0.012,
        "swing_height": 0.020,
        "forward_compensation": 0.0,
    },
    # Smooth bounded travel after a successful short v2 calibration.
    "continuous": {
        "cycles": 8,
        "lateral_speed": 0.035,
        "body_offset_z": -0.050,
        "stride": 0.012,
        "swing_height": 0.020,
        "forward_compensation": 0.0,
    },
}


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Validate or run a bounded low-profile lateral sequence")
    parser.add_argument("--namespace", default=DEFAULT_NS)
    parser.add_argument(
        "--profile", choices=sorted(PROFILES), default="calibration")
    parser.add_argument(
        "--direction", choices=("left", "right"), default="left",
        help="ROS base_link convention: left=+Y, right=-Y")
    parser.add_argument("--cycles", type=int, default=None)
    parser.add_argument("--lateral-speed", type=float, default=None)
    parser.add_argument(
        "--distance", type=float, default=None,
        help="target lateral travel in metres; automatically chooses cycles "
             "and speed (command-space estimate, not odometry)")
    parser.add_argument("--body-offset-z", type=float, default=None)
    parser.add_argument("--stride", type=float, default=None)
    parser.add_argument("--swing-height", type=float, default=None)
    parser.add_argument(
        "--forward-compensation", type=float, default=None,
        help="fore/aft landing offset in metres; default 0 removes v1's "
             "rearward-producing foot sweep")
    parser.add_argument("--minimum-soc", type=int, default=30)
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--authorization", default="")
    parser.add_argument(
        "--sequence-worker", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def resolve_profile(args):
    profile = PROFILES[args.profile]
    cycles_was_explicit = args.cycles is not None
    speed_was_explicit = args.lateral_speed is not None
    for name in (
            "cycles", "lateral_speed", "body_offset_z", "stride",
            "swing_height", "forward_compensation"):
        if getattr(args, name) is None:
            setattr(args, name, profile[name])

    if args.distance is not None:
        if cycles_was_explicit or speed_was_explicit:
            raise ValueError(
                "--distance cannot be combined with --cycles or "
                "--lateral-speed")
        if args.distance < 0.02 or args.distance > 0.30:
            raise ValueError("--distance must be in [0.02, 0.30] m")
        # Pick a bounded cycle count whose exact target speed is closest to the
        # selected profile's proven base speed. The acceleration/deceleration
        # factors are included, so the printed estimate equals the request.
        candidates = []
        for cycles in range(2, 21):
            factor_sum = sequence_speed_factor_sum(cycles)
            required_speed = args.distance / (0.180 * factor_sum)
            if 0.015 <= required_speed <= 0.040:
                candidates.append((
                    abs(required_speed - profile["lateral_speed"]),
                    cycles,
                    required_speed,
                ))
        if not candidates:
            raise ValueError(
                "target distance cannot be represented inside speed/cycle "
                "safety limits")
        _, args.cycles, args.lateral_speed = min(candidates)

    args.lateral_speed = abs(args.lateral_speed)
    args.signed_lateral_speed = (
        args.lateral_speed if args.direction == "left"
        else -args.lateral_speed)
    return args


def validate_args(args):
    if args.cycles < 1 or args.cycles > 20:
        raise ValueError("--cycles must be in [1, 20]")
    if args.lateral_speed < 0.015 or args.lateral_speed > 0.040:
        raise ValueError("--lateral-speed must be in [0.015, 0.040] m/s")
    if args.body_offset_z < -0.080 or args.body_offset_z > -0.030:
        raise ValueError("--body-offset-z must be in [-0.080, -0.030] m")
    if args.stride < 0.006 or args.stride > 0.018:
        raise ValueError("--stride must be in [0.006, 0.018] m")
    if args.swing_height < 0.012 or args.swing_height > 0.025:
        raise ValueError("--swing-height must be in [0.012, 0.025] m")
    if (args.forward_compensation < -0.010 or
            args.forward_compensation > 0.010):
        raise ValueError(
            "--forward-compensation must be in [-0.010, 0.010] m")
    if args.minimum_soc < 20 or args.minimum_soc > 100:
        raise ValueError("--minimum-soc must be in [20, 100]")
    if args.profile in ("micro", "calibration") and args.distance is None:
        expected = PROFILES[args.profile]
        for key, value in expected.items():
            if abs(getattr(args, key) - value) > 1e-9:
                raise ValueError(
                    "%s profile parameters cannot be overridden; "
                    "select --profile low only after the first test" %
                    args.profile)


def append_gait(sequence, contact, duration):
    from mi.cyberdog_vp.abilityset import MotionSequenceGait

    gait = MotionSequenceGait()
    gait.right_forefoot = bool(contact[0])
    gait.left_forefoot = bool(contact[1])
    gait.right_hindfoot = bool(contact[2])
    gait.left_hindfoot = bool(contact[3])
    gait.duration = int(duration)
    sequence.gait_list.push_back(gait)


def append_pace(sequence, lateral_speed, body_z, foot_x, foot_y, foot_height,
                duration, weights=None, friction=0.0, landing_gain=0.0,
                use_mpc_track=True):
    from mi.cyberdog_vp.abilityset import MotionSequencePace

    pace = MotionSequencePace()
    pace.twist.linear.x = 0.0
    pace.twist.linear.y = float(lateral_speed)
    pace.twist.linear.z = 0.0
    pace.centroid.position.x = 0.0
    pace.centroid.position.y = 0.0
    pace.centroid.position.z = float(body_z)
    pace.centroid.orientation.x = 0.0
    pace.centroid.orientation.y = 0.0
    pace.centroid.orientation.z = 0.0

    weights = weights or [0.0] * 6
    pace.weight.linear.x = float(weights[0])
    pace.weight.linear.y = float(weights[1])
    pace.weight.linear.z = float(weights[2])
    pace.weight.angular.x = float(weights[3])
    pace.weight.angular.y = float(weights[4])
    pace.weight.angular.z = float(weights[5])

    feet = (
        pace.right_forefoot,
        pace.left_forefoot,
        pace.right_hindfoot,
        pace.left_hindfoot,
    )
    for foot, x_value, y_value, height in zip(
            feet, foot_x, foot_y, foot_height):
        foot.x = float(x_value)
        foot.y = float(y_value)
        foot.z = 0.0
        foot.w = float(height)
    pace.friction_coefficient = float(friction)
    pace.landing_gain = float(landing_gain)
    pace.use_mpc_track = bool(use_mpc_track)
    pace.duration = int(duration)
    sequence.pace_list.push_back(pace)


def speed_factor(cycles, cycle_index, step_index):
    if cycles == 1:
        return (0.40, 0.60, 0.60, 0.40)[step_index]
    factor = 1.0
    if cycle_index == 0:
        factor = (0.40, 0.65, 0.85, 1.00)[step_index]
    if cycle_index == cycles - 1:
        factor = min(factor, (1.00, 0.85, 0.65, 0.40)[step_index])
    return factor


def sequence_speed_factor_sum(cycles):
    return sum(
        speed_factor(cycles, cycle_index, step_index)
        for cycle_index in range(cycles)
        for step_index in range(4))


def body_factor(cycle_index, step_index):
    if cycle_index != 0:
        return 1.0
    return (0.50, 0.75, 1.00, 1.00)[step_index]


def build_sequence(args):
    from mi.cyberdog_vp.abilityset import MotionSequence

    sequence = MotionSequence()
    sequence.name = "codex_low_profile_sideways_v2"
    sequence.describe = "smooth supported low profile lateral wave"

    # Xiaomi's installed Walk wave order (RR, FR, RL, FL). Unlike v1's
    # moonwalk-derived pattern, every section retains three support feet and
    # there are no [0,0,0,0] airborne transitions.
    gait_body = [
        ([1, 1, 0, 1], 6),
        ([0, 1, 1, 1], 6),
        ([1, 1, 1, 0], 6),
        ([1, 0, 1, 1], 6),
    ]
    for contact, duration in gait_body * args.cycles:
        append_gait(sequence, contact, duration)
    append_gait(sequence, [1, 1, 1, 1], 8)

    # Known neutral head from Xiaomi's moonwalk template.
    append_pace(
        sequence, 0.0, 0.0, [0.0] * 4, [0.0] * 4, [0.0] * 4,
        500, landing_gain=1.5)

    swing = args.swing_height
    lateral_step = args.signed_lateral_speed / args.lateral_speed * args.stride
    forward = args.forward_compensation
    # Stronger x/yaw holding than v1 rejects rearward and heading drift while
    # leaving lateral tracking compliant. Values remain far below Xiaomi's
    # official moonwalk x/pitch weights.
    weights = [60.0, 25.0, 20.0, 70.0, 70.0, 50.0]
    zero = 0.0
    pace_body = [
        # foot order: FR, FL, RR, RL. Only the currently swinging foot gets a
        # lateral landing target; all x targets are zero by default.
        ([zero, zero, forward, zero], [zero, zero, lateral_step, zero],
         [zero, zero, swing, zero]),
        ([forward, zero, zero, zero], [lateral_step, zero, zero, zero],
         [swing, zero, zero, zero]),
        ([zero, zero, zero, forward], [zero, zero, zero, lateral_step],
         [zero, zero, zero, swing]),
        ([zero, forward, zero, zero], [zero, lateral_step, zero, zero],
         [zero, swing, zero, zero]),
    ]
    for cycle_index in range(args.cycles):
        for step_index, (foot_x, foot_y, foot_height) in enumerate(pace_body):
            append_pace(
                sequence,
                args.signed_lateral_speed * speed_factor(
                    args.cycles, cycle_index, step_index),
                args.body_offset_z * body_factor(cycle_index, step_index),
                foot_x,
                foot_y,
                foot_height,
                180,
                weights=weights,
                friction=0.4,
                landing_gain=1.25,
                use_mpc_track=True,
            )

    # Stop while low, then raise smoothly. These are only tail transitions and
    # do not interrupt the continuous body phases above.
    append_pace(
        sequence, 0.0, args.body_offset_z, [0.0] * 4, [0.0] * 4,
        [0.0] * 4, 360, weights=weights, friction=0.4, landing_gain=1.5)
    append_pace(
        sequence, 0.0, args.body_offset_z * 0.5,
        [0.0] * 4, [0.0] * 4, [0.0] * 4, 450,
        weights=weights, friction=0.4, landing_gain=1.5)
    append_pace(
        sequence, 0.0, 0.0, [0.0] * 4, [0.0] * 4, [0.0] * 4, 600,
        weights=weights, friction=0.4, landing_gain=1.5)
    return sequence


def print_plan(args, sequence):
    total_ms = 1910 + 720 * args.cycles
    # Ramp factors make the first/last cycles slower. This is a command-space
    # estimate, not odometry and not a promise of physical displacement.
    estimated = (
        args.lateral_speed * 0.180 *
        sequence_speed_factor_sum(args.cycles))
    print(
        "[side-v2] VALIDATION profile=%s direction=%s(%sY) cycles=%d" % (
            args.profile, args.direction,
            "+" if args.signed_lateral_speed > 0 else "-", args.cycles),
        flush=True)
    print(
        "[side-v2] z=%.3fm lateral_speed=%.3fm/s lateral_step=%.3fm "
        "swing=%.3fm x_comp=%+.3fm" % (
            args.body_offset_z, args.lateral_speed, args.stride,
            args.swing_height, args.forward_compensation), flush=True)
    print(
        "[side-v2] gait=%d pace=%d duration=%.2fs estimated_lateral=%.3fm" % (
            sequence.gait_list.size(), sequence.pace_list.size(),
            total_ms / 1000.0, estimated), flush=True)
    if args.distance is not None:
        print(
            "[side-v2] requested_distance=%.3fm planning_error=%+.4fm" % (
                args.distance, estimated - args.distance), flush=True)
    print(
        "[side-v2] executor=Xiaomi abilityset Motion.run_sequence; "
        "three-foot support; body_x=0 yaw=0; no airborne phases", flush=True)
    return total_ms


def run_sequence_worker(args, sequence):
    if args.authorization != AUTHORIZATION:
        print("[side-v2-worker] authorization rejected", file=sys.stderr,
              flush=True)
        return 2

    from mi.cyberdog_vp.abilityset import Cyberdog

    cyberdog = Cyberdog(
        "codex_low_profile_sideways_v2", args.namespace.rstrip("/"), True, "")
    cyberdog.set_log(False)
    print("[side-v2] dispatching official run_sequence exactly once", flush=True)
    result = cyberdog.motion.run_sequence(sequence)
    response = result.response
    print(
        "[side-v2] state=%s result=%s code=%d describe=%s motion_id=%d" % (
            result.state.code, response.result, response.code,
            response.describe, response.motion_id), flush=True)
    if response.result:
        return 0
    # Do not automatically stand when lifted protection is active.
    return 24 if response.code == 3024 else 1


def worker_command(args):
    command = [
        sys.executable,
        os.path.abspath(__file__),
        "--sequence-worker",
        "--namespace", args.namespace,
        "--profile", args.profile,
        "--direction", args.direction,
        "--body-offset-z", str(args.body_offset_z),
        "--stride", str(args.stride),
        "--swing-height", str(args.swing_height),
        "--forward-compensation", str(args.forward_compensation),
        "--minimum-soc", str(args.minimum_soc),
        "--authorization", AUTHORIZATION,
    ]
    if args.distance is None:
        command.extend([
            "--cycles", str(args.cycles),
            "--lateral-speed", str(args.lateral_speed),
        ])
    else:
        command.extend(["--distance", str(args.distance)])
    return command


def terminate_worker(worker):
    if worker is None or worker.poll() is not None:
        return
    try:
        os.kill(worker.pid, signal.SIGCONT)
    except ProcessLookupError:
        return
    worker.terminate()
    try:
        worker.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        worker.kill()
        worker.wait(timeout=2.0)


def active_fault(status):
    if status is None:
        return None
    if status.ori_error != 0:
        return "orientation error=%d" % status.ori_error
    if status.footpos_error != 0:
        return "foot-position error=%d" % status.footpos_error
    faults = [
        value for value in status.motor_error
        if value not in (0, MOTOR_NORMAL)]
    if faults:
        return "motor error=%s" % faults
    return None


def main(argv=None):
    try:
        args = resolve_profile(
            parse_args(sys.argv[1:] if argv is None else argv))
        validate_args(args)
        sequence = build_sequence(args)
        print_plan(args, sequence)
        if sequence.gait_list.size() != 4 * args.cycles + 1:
            raise ValueError("official sequence gait count mismatch")
        if sequence.pace_list.size() != 4 * args.cycles + 4:
            raise ValueError("official sequence pace count mismatch")
    except (ValueError, ImportError) as error:
        print("[side-v2] invalid configuration: %s" % error, file=sys.stderr)
        return 2

    if args.sequence_worker:
        return run_sequence_worker(args, sequence)
    if not args.confirm:
        print("[side-v2] validation only; NO MOTION SENT", flush=True)
        return 0
    if args.authorization != AUTHORIZATION:
        print(
            "[side-v2] physical execution requires --authorization %s" %
            AUTHORIZATION, file=sys.stderr)
        return 2

    rclpy.init()
    node = RobotMotionNode("low_profile_sideways_v2", args.namespace)
    worker = None
    suppress_recovery = False
    try:
        node.wait_core_services()
        validate_bms(node.read_bms(), args.minimum_soc)
        status = node.wait_first_status()
        node.validate_status(status)
        print("[preflight] " + node.status_line(status), flush=True)

        stand_response = node.send_motion(RECOVERY_STAND, 25.0)
        if stand_response is None:
            raise RuntimeError("recovery stand response timed out")
        node.wait_motion_complete(RECOVERY_STAND, 8.0)

        worker = subprocess.Popen(worker_command(args))
        last_status_print = 0.0
        while worker.poll() is None:
            rclpy.spin_once(node, timeout_sec=0.1)
            fault = active_fault(node.last_status)
            if fault:
                terminate_worker(worker)
                raise RuntimeError("immediate stop: " + fault)
            now = time.monotonic()
            if now - last_status_print >= 1.0:
                print("[status] " + node.status_line(), flush=True)
                last_status_print = now

        if worker.returncode == 24:
            suppress_recovery = True
            print(
                "[side-v2] controller code 3024 (lifted protection); "
                "automatic stand suppressed", file=sys.stderr, flush=True)
            return 24
        if worker.returncode != 0:
            raise RuntimeError(
                "official run_sequence worker exited with code %d" %
                worker.returncode)

        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        print("[side-v2] final " + node.status_line(), flush=True)
        node.send_motion(RECOVERY_STAND, 25.0)
        return 0
    except KeyboardInterrupt:
        print("[side-v2] Ctrl+C received", flush=True)
        terminate_worker(worker)
        if not suppress_recovery:
            try:
                node.send_motion(RECOVERY_STAND, 8.0)
            except RuntimeError as error:
                print("[side-v2] recovery failed: %s" % error,
                      file=sys.stderr, flush=True)
        return 130
    except RuntimeError as error:
        print("[side-v2] stopped: %s" % error, file=sys.stderr, flush=True)
        terminate_worker(worker)
        if not suppress_recovery:
            try:
                node.send_motion(RECOVERY_STAND, 8.0)
            except RuntimeError as recovery_error:
                print("[side-v2] recovery failed: %s" % recovery_error,
                      file=sys.stderr, flush=True)
        return 1
    finally:
        terminate_worker(worker)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
