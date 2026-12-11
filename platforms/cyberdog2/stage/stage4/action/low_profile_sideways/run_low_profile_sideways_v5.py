#!/usr/bin/env python3
"""Larger, faster lateral wave gait with an explicit official level-stand.

Version 5 keeps three-foot support, increases foot displacement and cadence,
then explicitly requests Xiaomi motion 112 (post-walk stand). Motion 113 is
only the registered gait-31 status and is not treated as a leveling command.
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
AUTHORIZATION = "RUN-LOW-SIDEWAYS-V5"
STAND_MOTION_IDS = (111, 112, 113)
POST_WALK_STAND = 112
SWITCH_NORMAL = 0
SWITCH_TRANSITIONING = 1

PROFILES = {
    # First hardware check for the v5 larger/faster sequence and motion 112.
    "micro": {
        "cycles": 1,
        "lateral_speed": 0.020,
        "body_offset_z": -0.040,
        "stride": 0.012,
        "swing_height": 0.022,
        "forward_compensation": 0.0,
        "brake_offset": 0.003,
    },
    # Visually useful short direction and drift test.
    "calibration": {
        "cycles": 2,
        "lateral_speed": 0.035,
        "body_offset_z": -0.040,
        "stride": 0.020,
        "swing_height": 0.024,
        "forward_compensation": 0.0,
        "brake_offset": 0.003,
    },
    # Lower, but still leaves more leg authority than v1's -0.060 m setting.
    "low": {
        "cycles": 4,
        "lateral_speed": 0.045,
        "body_offset_z": -0.045,
        "stride": 0.025,
        "swing_height": 0.024,
        "forward_compensation": 0.0,
        "brake_offset": 0.004,
    },
    # Full larger/faster profile after a successful short v5 calibration.
    "continuous": {
        "cycles": 8,
        "lateral_speed": 0.050,
        "body_offset_z": -0.045,
        "stride": 0.028,
        "swing_height": 0.025,
        "forward_compensation": 0.0,
        "brake_offset": 0.004,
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
    parser.add_argument(
        "--brake-offset", type=float, default=None,
        help="small opposite-direction body offset used only after all feet "
             "have been recentered")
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
            "swing_height", "forward_compensation", "brake_offset"):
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
        for cycles in range(2, 17):
            factor_sum = sequence_speed_factor_sum(cycles)
            required_speed = args.distance / (0.150 * factor_sum)
            if 0.020 <= required_speed <= 0.050:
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
    if args.cycles < 1 or args.cycles > 16:
        raise ValueError("--cycles must be in [1, 16]")
    if args.lateral_speed < 0.020 or args.lateral_speed > 0.050:
        raise ValueError("--lateral-speed must be in [0.020, 0.050] m/s")
    if args.body_offset_z < -0.080 or args.body_offset_z > -0.030:
        raise ValueError("--body-offset-z must be in [-0.080, -0.030] m")
    if args.stride < 0.010 or args.stride > 0.032:
        raise ValueError("--stride must be in [0.010, 0.032] m")
    if args.swing_height < 0.018 or args.swing_height > 0.032:
        raise ValueError("--swing-height must be in [0.018, 0.032] m")
    if (args.forward_compensation < -0.010 or
            args.forward_compensation > 0.010):
        raise ValueError(
            "--forward-compensation must be in [-0.010, 0.010] m")
    if args.brake_offset < 0.0 or args.brake_offset > 0.008:
        raise ValueError("--brake-offset must be in [0.000, 0.008] m")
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
                use_mpc_track=True, body_y=0.0):
    from mi.cyberdog_vp.abilityset import MotionSequencePace

    pace = MotionSequencePace()
    pace.twist.linear.x = 0.0
    pace.twist.linear.y = float(lateral_speed)
    pace.twist.linear.z = 0.0
    pace.centroid.position.x = 0.0
    pace.centroid.position.y = float(body_y)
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
        return (0.25, 0.50, 0.50, 0.25)[step_index]
    factor = 1.0
    if cycle_index == 0:
        factor = (0.35, 0.65, 0.85, 1.00)[step_index]
    if cycle_index == cycles - 1:
        factor = min(factor, (1.00, 0.65, 0.35, 0.15)[step_index])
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
    sequence.name = "codex_low_profile_sideways_v5"
    sequence.describe = "larger faster lateral wave with persistent low tail"

    # Xiaomi's installed Walk wave order (RR, FR, RL, FL). Unlike v1's
    # moonwalk-derived pattern, every section retains three support feet and
    # there are no [0,0,0,0] airborne transitions.
    gait_body = [
        ([1, 1, 0, 1], 5),
        ([0, 1, 1, 1], 5),
        ([1, 1, 1, 0], 5),
        ([1, 0, 1, 1], 5),
    ]
    for contact, duration in gait_body * args.cycles:
        append_gait(sequence, contact, duration)
    # Four more wave phases recenter RR, FR, RL, FL under their hips while the
    # body remains low and has zero commanded lateral velocity.
    for contact, _ in gait_body:
        append_gait(sequence, contact, 6)
    # 72 ticks = 2160 ms and exactly matches the six all-foot tail paces.
    append_gait(sequence, [1, 1, 1, 1], 72)
    # Keep the custom controller at the same low centroid for three seconds.
    append_gait(sequence, [1, 1, 1, 1], 100)

    # Keep the serializer head low so renewing or changing direction cannot
    # insert a 500 ms normal-height pose.
    append_pace(
        sequence, 0.0, args.body_offset_z,
        [0.0] * 4, [0.0] * 4, [0.0] * 4,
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
        # foot order: FR, FL, RR, RL. Unit-y is scaled during acceleration and
        # especially during the last cycle; v2 incorrectly used a full lateral
        # landing step even on its final, slowest FL phase.
        ([zero, zero, forward, zero], [zero, zero, 1.0, zero],
         [zero, zero, swing, zero]),
        ([forward, zero, zero, zero], [1.0, zero, zero, zero],
         [swing, zero, zero, zero]),
        ([zero, zero, zero, forward], [zero, zero, zero, 1.0],
         [zero, zero, zero, swing]),
        ([zero, forward, zero, zero], [zero, 1.0, zero, zero],
         [zero, swing, zero, zero]),
    ]
    for cycle_index in range(args.cycles):
        for step_index, (foot_x, foot_y_unit, foot_height) in enumerate(
                pace_body):
            factor = speed_factor(args.cycles, cycle_index, step_index)
            foot_y = [lateral_step * factor * value
                      for value in foot_y_unit]
            append_pace(
                sequence,
                args.signed_lateral_speed * factor,
                args.body_offset_z * body_factor(cycle_index, step_index),
                foot_x,
                foot_y,
                foot_height,
                150,
                weights=weights,
                friction=0.4,
                landing_gain=1.25,
                use_mpc_track=True,
            )

    # Sequentially put all feet back under their hips before changing body
    # height. This is the main fix for v2's left-lean/stumble at the finish.
    recenter_height = [
        [zero, zero, swing, zero],
        [swing, zero, zero, zero],
        [zero, zero, zero, swing],
        [zero, swing, zero, zero],
    ]
    for foot_height in recenter_height:
        append_pace(
            sequence, 0.0, args.body_offset_z,
            [zero] * 4, [zero] * 4, foot_height, 180,
            weights=weights, friction=0.4, landing_gain=1.25,
            use_mpc_track=True)

    # Use only a 2 mm counter-bias and decay it while retaining the requested
    # low centroid.  The old 0.75/0.50/0.25/0.0 height tail deliberately stood
    # the dog up at the end of every sequence.
    direction_sign = 1.0 if args.signed_lateral_speed > 0.0 else -1.0
    counter_brace_y = -direction_sign * args.brake_offset
    append_pace(
        sequence, 0.0, args.body_offset_z, [0.0] * 4, [0.0] * 4,
        [0.0] * 4, 300, weights=weights, friction=0.4, landing_gain=1.5,
        body_y=counter_brace_y)
    append_pace(
        sequence, 0.0, args.body_offset_z,
        [0.0] * 4, [0.0] * 4, [0.0] * 4, 300,
        weights=weights, friction=0.4, landing_gain=1.5,
        body_y=counter_brace_y * 0.75)
    append_pace(
        sequence, 0.0, args.body_offset_z,
        [0.0] * 4, [0.0] * 4, [0.0] * 4, 330,
        weights=weights, friction=0.4, landing_gain=1.5,
        body_y=counter_brace_y * 0.50)
    append_pace(
        sequence, 0.0, args.body_offset_z,
        [0.0] * 4, [0.0] * 4, [0.0] * 4, 360,
        weights=weights, friction=0.4, landing_gain=1.5,
        body_y=counter_brace_y * 0.25)
    append_pace(
        sequence, 0.0, args.body_offset_z,
        [0.0] * 4, [0.0] * 4, [0.0] * 4, 420,
        weights=weights, friction=0.4, landing_gain=1.5,
        body_y=0.0)
    append_pace(
        sequence, 0.0, args.body_offset_z,
        [0.0] * 4, [0.0] * 4, [0.0] * 4, 450,
        weights=weights, friction=0.4, landing_gain=1.5,
        body_y=0.0)
    append_pace(
        sequence, 0.0, args.body_offset_z,
        [0.0] * 4, [0.0] * 4, [0.0] * 4, 3000,
        weights=weights, friction=0.4, landing_gain=1.5,
        body_y=0.0)
    return sequence


def print_plan(args, sequence):
    total_ms = 6380 + 600 * args.cycles
    # Ramp factors make the first/last cycles slower. This is a command-space
    # estimate, not odometry and not a promise of physical displacement.
    estimated = (
        args.lateral_speed * 0.150 *
        sequence_speed_factor_sum(args.cycles))
    print(
        "[side-v5] VALIDATION profile=%s direction=%s(%sY) cycles=%d" % (
            args.profile, args.direction,
            "+" if args.signed_lateral_speed > 0 else "-", args.cycles),
        flush=True)
    print(
        "[side-v5] z=%.3fm lateral_speed=%.3fm/s lateral_step=%.3fm "
        "swing=%.3fm x_comp=%+.3fm brake=%.3fm" % (
            args.body_offset_z, args.lateral_speed, args.stride,
            args.swing_height, args.forward_compensation,
            args.brake_offset), flush=True)
    print(
        "[side-v5] gait=%d pace=%d sequence_duration=%.2fs movement=%.2fs "
        "move_steps=%d recenter_steps=4 low_hold_stages=7 "
        "estimated_lateral=%.3fm" % (
            sequence.gait_list.size(), sequence.pace_list.size(),
            total_ms / 1000.0, 0.600 * args.cycles,
            4 * args.cycles, estimated), flush=True)
    if args.distance is not None:
        print(
            "[side-v5] requested_distance=%.3fm planning_error=%+.4fm" % (
                args.distance, estimated - args.distance), flush=True)
    print(
        "[side-v5] executor=run_sequence; three-foot support; "
        "persistent low tail; no success-path 111/112",
        flush=True)
    return total_ms


def run_sequence_worker(args, sequence):
    if args.authorization != AUTHORIZATION:
        print("[side-v5-worker] authorization rejected", file=sys.stderr,
              flush=True)
        return 2

    from mi.cyberdog_vp.abilityset import Cyberdog

    cyberdog = Cyberdog(
        "codex_low_profile_sideways_v5", args.namespace.rstrip("/"), True, "")
    cyberdog.set_log(False)
    print("[side-v5] dispatching official run_sequence exactly once", flush=True)
    result = cyberdog.motion.run_sequence(sequence)
    response = result.response
    print(
        "[side-v5] state=%s result=%s code=%d describe=%s motion_id=%d" % (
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
        "--brake-offset", str(args.brake_offset),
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


def wait_preflight_normal(node, timeout=6.0, stable_time=0.4):
    """Wait out a transient command switch without accepting unsafe states."""
    deadline = time.monotonic() + timeout
    stable_since = None
    last_print = 0.0
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        status = node.last_status
        if status is None:
            continue
        fault = active_fault(status)
        if fault:
            raise RuntimeError("preflight fault: " + fault)
        if status.switch_status not in (
                SWITCH_NORMAL, SWITCH_TRANSITIONING):
            raise RuntimeError(
                "unsafe switch_status=%d" % status.switch_status)
        now = time.monotonic()
        if status.switch_status == SWITCH_TRANSITIONING:
            stable_since = None
            if now - last_print >= 1.0:
                print(
                    "[preflight] controller transitioning; waiting: " +
                    node.status_line(status), flush=True)
                last_print = now
            continue
        if stable_since is None:
            stable_since = now
        elif now - stable_since >= stable_time:
            return status
    raise RuntimeError(
        "switch_status remained transitioning for %.1fs: %s" % (
            timeout, node.status_line()))


def wait_post_sequence_stable(
        node, timeout=4.0, stable_time=1.2, minimum_wait=0.0):
    """Require a fully supported stand for a continuous time window."""
    start = time.monotonic()
    deadline = start + timeout
    stable_since = None
    last_print = 0.0
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        status = node.last_status
        if status is None:
            continue
        fault = active_fault(status)
        if fault:
            raise RuntimeError("post-sequence fault: " + fault)
        contact = getattr(status, "contact", 15)
        is_stable = (
            status.motion_id in STAND_MOTION_IDS
            and status.switch_status == 0
            and contact == 15
        )
        now = time.monotonic()
        if now - last_print >= 1.0:
            print(
                "[post-stand] %s contact=%d stable=%s" % (
                    node.status_line(status), contact, is_stable),
                flush=True)
            last_print = now
        if is_stable:
            if stable_since is None:
                stable_since = now
            elif (
                    now - stable_since >= stable_time
                    and now - start >= minimum_wait):
                return status
        else:
            stable_since = None
    raise RuntimeError(
        "walk-stand did not remain stable for %.1fs: %s" % (
            stable_time, node.status_line()))


def main(argv=None):
    try:
        args = resolve_profile(
            parse_args(sys.argv[1:] if argv is None else argv))
        validate_args(args)
        sequence = build_sequence(args)
        print_plan(args, sequence)
        if sequence.gait_list.size() != 4 * args.cycles + 6:
            raise ValueError("official sequence gait count mismatch")
        if sequence.pace_list.size() != 4 * args.cycles + 12:
            raise ValueError("official sequence pace count mismatch")
    except (ValueError, ImportError) as error:
        print("[side-v5] invalid configuration: %s" % error, file=sys.stderr)
        return 2

    if args.sequence_worker:
        return run_sequence_worker(args, sequence)
    if not args.confirm:
        print("[side-v5] validation only; NO MOTION SENT", flush=True)
        return 0
    if args.authorization != AUTHORIZATION:
        print(
            "[side-v5] physical execution requires --authorization %s" %
            AUTHORIZATION, file=sys.stderr)
        return 2

    rclpy.init()
    node = RobotMotionNode("low_profile_sideways_v5", args.namespace)
    worker = None
    suppress_recovery = False
    motion_command_sent = False
    try:
        node.wait_core_services()
        validate_bms(node.read_bms(), args.minimum_soc)
        node.wait_first_status()
        status = wait_preflight_normal(node)
        node.validate_status(status)
        print("[preflight] " + node.status_line(status), flush=True)

        motion_command_sent = True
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
                "[side-v5] controller code 3024 (lifted protection); "
                "automatic stand suppressed", file=sys.stderr, flush=True)
            return 24
        if worker.returncode != 0:
            raise RuntimeError(
                "official run_sequence worker exited with code %d" %
                worker.returncode)

        pre_level_status = wait_post_sequence_stable(
            node, timeout=4.0, stable_time=0.4)
        print(
            "[side-v5] custom sequence supported; requesting official "
            "post-walk stand 112: " + node.status_line(pre_level_status),
            flush=True)
        walk_stand_response = node.send_motion(POST_WALK_STAND, 10.0)
        if walk_stand_response is None:
            raise RuntimeError("post-walk stand 112 response timed out")
        stable_status = wait_post_sequence_stable(
            node, timeout=6.0, stable_time=1.2, minimum_wait=0.8)
        print(
            "[side-v5] final level stand stable; motion 112 completed; "
            "no recovery 111 sent: " + node.status_line(stable_status),
            flush=True)
        return 0
    except KeyboardInterrupt:
        print("[side-v5] Ctrl+C received", flush=True)
        terminate_worker(worker)
        if motion_command_sent and not suppress_recovery:
            try:
                node.send_motion(RECOVERY_STAND, 8.0)
            except RuntimeError as error:
                print("[side-v5] recovery failed: %s" % error,
                      file=sys.stderr, flush=True)
        return 130
    except RuntimeError as error:
        print("[side-v5] stopped: %s" % error, file=sys.stderr, flush=True)
        terminate_worker(worker)
        if motion_command_sent and not suppress_recovery:
            try:
                node.send_motion(RECOVERY_STAND, 8.0)
            except RuntimeError as recovery_error:
                print("[side-v5] recovery failed: %s" % recovery_error,
                      file=sys.stderr, flush=True)
        return 1
    finally:
        terminate_worker(worker)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
