#!/usr/bin/env python3
"""Conservative low-centroid diagonal gait through Xiaomi Motion.run_sequence."""

import argparse
import os
import signal
import subprocess
import sys
import time

import rclpy

from robot_motion_common import DEFAULT_NS, RobotMotionNode, validate_bms


RECOVERY_STAND = 111
AUTHORIZATION = "RUN-LOW-PROFILE-V4"


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Validate or run a corrected low-profile custom sequence")
    parser.add_argument("--namespace", default=DEFAULT_NS)
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--speed", type=float, default=0.04)
    parser.add_argument(
        "--body-offset-z",
        type=float,
        default=-0.06,
        help="relative body-height offset in metres; negative lowers the body",
    )
    parser.add_argument("--stride", type=float, default=0.025)
    parser.add_argument("--swing-height", type=float, default=0.020)
    parser.add_argument("--minimum-soc", type=int, default=30)
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--authorization", default="")
    parser.add_argument(
        "--sequence-worker", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def validate_args(args):
    if args.cycles < 1 or args.cycles > 32:
        raise ValueError("--cycles must be in [1, 32]")
    if args.speed < 0.01 or args.speed > 5:
        raise ValueError("--speed must be in [0.01, 5] m/s")
    if args.body_offset_z < -0.12 or args.body_offset_z > -0.02:
        raise ValueError("--body-offset-z must be in [-0.12, -0.02] m")
    if args.stride < 0.01 or args.stride > 0.04:
        raise ValueError("--stride must be in [0.01, 0.04] m")
    if args.swing_height < 0.01 or args.swing_height > 0.04:
        raise ValueError("--swing-height must be in [0.01, 0.04] m")


def phase(name, contact, duration_ms, vx, z, foot_x, foot_lift):
    if duration_ms % 30 != 0:
        raise ValueError("%s duration is not a multiple of 30 ms" % name)
    return {
        "name": name,
        "contact": contact,
        "duration_ms": duration_ms,
        "vx": vx,
        "z": z,
        "foot_x": foot_x,
        "foot_lift": foot_lift,
    }


def build_phases(args):
    zero = [0.0, 0.0, 0.0, 0.0]
    support_lift = 0.01
    phases = [
        phase(
            "lower_body",
            [True, True, True, True],
            600,
            0.0,
            args.body_offset_z,
            zero,
            [support_lift] * 4,
        )
    ]
    for index in range(args.cycles):
        phases.append(phase(
            "swing_rf_lh_%02d" % (index + 1),
            [False, True, True, False],
            300,
            args.speed,
            args.body_offset_z,
            [args.stride, 0.0, 0.0, args.stride],
            [args.swing_height, support_lift, support_lift, args.swing_height],
        ))
        phases.append(phase(
            "settle_a_%02d" % (index + 1),
            [True, True, True, True],
            120,
            0.0,
            args.body_offset_z,
            zero,
            [support_lift] * 4,
        ))
        phases.append(phase(
            "swing_lf_rh_%02d" % (index + 1),
            [True, False, False, True],
            300,
            args.speed,
            args.body_offset_z,
            [0.0, args.stride, args.stride, 0.0],
            [support_lift, args.swing_height, args.swing_height, support_lift],
        ))
        phases.append(phase(
            "settle_b_%02d" % (index + 1),
            [True, True, True, True],
            120,
            0.0,
            args.body_offset_z,
            zero,
            [support_lift] * 4,
        ))
    phases.extend([
        phase(
            "hold_low",
            [True, True, True, True],
            300,
            0.0,
            args.body_offset_z,
            zero,
            [support_lift] * 4,
        ),
        phase(
            "raise_body",
            [True, True, True, True],
            600,
            0.0,
            0.0,
            zero,
            [support_lift] * 4,
        ),
    ])
    return phases


def _number(value):
    """Render a controller-safe TOML number without scientific notation."""
    if isinstance(value, int):
        return str(value)
    return ("%.6f" % float(value)).rstrip("0").rstrip(".") + (
        ".0" if float(value).is_integer() else "")


def _array(values):
    return "[ " + ", ".join(_number(value) for value in values) + ",]"


def build_gait_toml(cycles):
    """Expand Xiaomi's installed moonwalk gait skeleton for the requested cycles."""
    body = [
        ([1, 1, 1, 1], 8),
        ([0, 0, 0, 0], 2),
        ([0, 1, 1, 0], 6),
        ([0, 0, 0, 0], 2),
        ([1, 1, 1, 1], 8),
        ([0, 0, 0, 0], 2),
        ([1, 0, 0, 1], 6),
        ([0, 0, 0, 0], 2),
    ]
    sections = body * cycles + [([1, 1, 1, 1], 8)]
    lines = [
        "# Low-profile diagonal gait; derived from installed moonwalk_gait.toml",
        "[info]",
        "head = 0",
        "body = %d" % (8 * cycles),
        "tail = 1",
        "",
    ]
    for contact, duration in sections:
        lines.extend([
            "[[section]]",
            "contact = " + _array(contact),
            "duration = %d" % duration,
            "",
        ])
    return "\n".join(lines)


def _pace_step(mode, gait_id, contact, velocity, body_z, foot_x,
               foot_height, duration, weights=None, friction=0.0):
    weights = weights or [0.0] * 6
    rf_x, lf_x, rh_x, lh_x = foot_x
    rf_h, lf_h, rh_h, lh_h = foot_height
    # The controller packs two foot lift heights into each float exactly as the
    # installed Xiaomi choreographer does: first*1e6 + second*1e3.
    front_height = rf_h * 1000000.0 + lf_h * 1000.0
    hind_height = rh_h * 1000000.0 + lh_h * 1000.0
    fields = [
        ("mode", mode),
        ("gait_id", gait_id),
        ("contact", contact),
        ("life_count", 0),
        ("vel_des", velocity),
        ("rpy_des", [0.0, 0.0, 0.0]),
        ("pos_des", [0.0, 0.0, body_z]),
        ("acc_des", weights),
        # ctrl_point[0:2] carries left-hind foot x/y; [2] is friction.
        ("ctrl_point", [lh_x, 0.0, friction]),
        ("foot_pose", [rf_x, 0.0, lf_x, 0.0, rh_x, 0.0]),
        ("step_height", [front_height, hind_height]),
        ("value", 0),
        ("duration", duration),
    ]
    lines = ["[[step]]"]
    for key, value in fields:
        lines.append("%s = %s" % (
            key, _array(value) if isinstance(value, list) else _number(value)))
    lines.append("")
    return lines


def build_pace_toml(args):
    """Build the exact full TOML consumed by motion_action for motion 400."""
    support = 0.010
    swing = args.swing_height
    stride = args.stride
    weights = [10.0, 10.0, 10.0, 50.0, 50.0, 10.0]
    lines = [
        "# Low-profile pace; derived from installed moonwalk_pace.toml",
        "[info]",
        "head = 1",
        "body = %d" % (4 * args.cycles),
        "tail = 2",
        "",
    ]
    lines.extend(_pace_step(
        3, 3, 15, [0.0, 0.0, 0.0], 0.0,
        [0.0] * 4, [0.0] * 4, 500))

    body = [
        ([stride, 0.0, 0.0, stride],
         [support, swing, swing, support], 300),
        ([stride, -stride, -stride, stride],
         [support, swing, swing, support], 240),
        ([0.0, stride, stride, 0.0],
         [swing, support, support, swing], 300),
        ([-stride, stride, stride, -stride],
         [swing, support, support, swing], 240),
    ]
    for _ in range(args.cycles):
        for foot_x, foot_height, duration in body:
            lines.extend(_pace_step(
                11, 110, 10, [args.speed, 0.0, 0.0], args.body_offset_z,
                foot_x, foot_height, duration, weights, 0.4))

    lines.extend(_pace_step(
        11, 31, 0, [0.0, 0.0, 0.0], 0.0,
        [0.0] * 4, [0.0] * 4, 1000))
    lines.extend(_pace_step(
        0, 0, 0, [0.0, 0.0, 0.0], 0.0,
        [0.0] * 4, [0.0] * 4, 1000))
    return "\n".join(lines)


def build_official_sequence(args):
    """Build a sequence for Xiaomi's installed abilityset serializer."""
    from mi.cyberdog_vp.abilityset import (
        MotionSequence,
        MotionSequenceGait,
        MotionSequencePace,
    )

    sequence = MotionSequence()
    sequence.name = "codex_low_profile_v4"
    sequence.describe = "conservative low profile diagonal gait"

    gait_body = [
        # The installed moonwalk template uses 8 ticks for both all-foot
        # support phases. Six ticks keeps a conservative support window while
        # removing 120 ms of visible hesitation from every complete cycle.
        ([1, 1, 1, 1], 6),
        ([0, 0, 0, 0], 2),
        ([0, 1, 1, 0], 6),
        ([0, 0, 0, 0], 2),
        ([1, 1, 1, 1], 6),
        ([0, 0, 0, 0], 2),
        ([1, 0, 0, 1], 6),
        ([0, 0, 0, 0], 2),
    ]
    for contact, duration in (
            gait_body * args.cycles +
            [([1, 1, 1, 1], 8), ([1, 1, 1, 1], 100)]):
        gait = MotionSequenceGait()
        gait.right_forefoot = bool(contact[0])
        gait.left_forefoot = bool(contact[1])
        gait.right_hindfoot = bool(contact[2])
        gait.left_hindfoot = bool(contact[3])
        gait.duration = int(duration)
        sequence.gait_list.push_back(gait)

    def append_pace(vx, body_z, foot_x, foot_height, duration,
                    weights=None, friction=0.0, landing_gain=0.0):
        pace = MotionSequencePace()
        pace.twist.linear.x = float(vx)
        pace.centroid.position.z = float(body_z)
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
        for foot, x_value, height in zip(feet, foot_x, foot_height):
            foot.x = float(x_value)
            foot.y = 0.0
            foot.z = 0.0
            foot.w = float(height)
        pace.friction_coefficient = float(friction)
        pace.landing_gain = float(landing_gain)
        pace.use_mpc_track = False
        pace.duration = int(duration)
        sequence.pace_list.push_back(pace)

    # Keep the required serializer head at the same low centroid.  A neutral
    # z=0 head causes a visible rise whenever the finite sequence is renewed.
    append_pace(
        0.0, args.body_offset_z, [0.0] * 4, [0.0] * 4, 500,
        landing_gain=1.5)
    support = 0.010
    swing = args.swing_height
    stride = args.stride
    weights = [10.0, 10.0, 10.0, 50.0, 50.0, 10.0]
    body = [
        ([stride, 0.0, 0.0, stride],
         [support, swing, swing, support], 240),
        ([stride, -stride, -stride, stride],
         [support, swing, swing, support], 240),
        ([0.0, stride, stride, 0.0],
         [swing, support, support, swing], 240),
        ([-stride, stride, stride, -stride],
         [swing, support, support, swing], 240),
    ]
    for cycle_index in range(args.cycles):
        for step_index, (foot_x, foot_height, duration) in enumerate(body):
            # Bleed off speed during the final diagonal cycle. Jumping from
            # full speed to the old zero-speed/raised-body tail could unload
            # the front feet and trigger controller code 3024 (lifted guard).
            speed_factor = 1.0
            if cycle_index == args.cycles - 1:
                speed_factor = (1.0, 0.75, 0.50, 0.25)[step_index]
            append_pace(
                args.speed * speed_factor, args.body_offset_z,
                foot_x, foot_height, duration,
                weights=weights, friction=0.4, landing_gain=1.0)

    # Stop while still low and keep every fully-supported tail pace at the
    # same centroid for handoff to the stationary low-pose controller.
    append_pace(
        0.0, args.body_offset_z, [0.0] * 4, [0.0] * 4, 600,
        weights=weights, friction=0.4, landing_gain=1.5)
    append_pace(
        0.0, args.body_offset_z, [0.0] * 4, [0.0] * 4, 600,
        weights=weights, friction=0.4, landing_gain=1.5)
    append_pace(
        0.0, args.body_offset_z, [0.0] * 4, [0.0] * 4, 900,
        weights=weights, friction=0.4, landing_gain=1.5)
    # Route 1: remain inside the custom low-profile controller for three
    # seconds after safe recentering.  All feet support, velocity and foot
    # offsets are zero, and the movement's own centroid height is retained.
    append_pace(
        0.0, args.body_offset_z, [0.0] * 4, [0.0] * 4, 3000,
        weights=weights, friction=0.4, landing_gain=1.5)
    return sequence


def print_plan(args, phases):
    # Continuous profile: 500 ms head + 960 ms per body cycle +
    # 2100 ms deceleration/stationary-low tail.
    total_ms = 5600 + 960 * args.cycles
    estimated = args.speed * 0.6 * (args.cycles - 0.375)
    print(
        "[low-v4] cycles=%d gait_sections=%d pace_steps=%d duration=%.2fs "
        "estimated_speed_distance=%.3fm" % (
            args.cycles, 8 * args.cycles + 2, 4 * args.cycles + 5,
            total_ms / 1000.0, estimated),
        flush=True,
    )
    print(
        "[low-v4] relative_z=%.3fm speed=%.3fm/s stride=%.3fm swing=%.3fm" % (
            args.body_offset_z, args.speed, args.stride, args.swing_height),
        flush=True,
    )
    print("[low-v4] executor=Xiaomi abilityset Motion.run_sequence", flush=True)
    print("[low-v4] cadence=continuous-uniform-240ms", flush=True)
    print("[low-v4] gait durations=ticks; pace durations=milliseconds", flush=True)
    return total_ms


def run_sequence_worker(args, sequence):
    """Run the blocking AbilitySet call outside the interruptible parent."""
    if args.authorization != AUTHORIZATION:
        print("[low-v4-worker] authorization rejected", file=sys.stderr, flush=True)
        return 2

    from mi.cyberdog_vp.abilityset import Cyberdog

    cyberdog = Cyberdog(
        "codex_low_profile_v4", args.namespace.rstrip("/"), True, "")
    cyberdog.set_log(False)
    print("[low-v4] dispatching official run_sequence exactly once", flush=True)
    result = cyberdog.motion.run_sequence(sequence)
    response = result.response
    print(
        "[low-v4] state=%s result=%s code=%d describe=%s motion_id=%d" % (
            result.state.code,
            response.result,
            response.code,
            response.describe,
            response.motion_id,
        ),
        flush=True,
    )
    if response.result:
        return 0
    # Preserve 3024 across the subprocess boundary. The parent must not send
    # an immediate recovery-stand command while lifted protection is active.
    return 24 if response.code == 3024 else 1


def worker_command(args):
    return [
        sys.executable,
        os.path.abspath(__file__),
        "--sequence-worker",
        "--namespace", args.namespace,
        "--cycles", str(args.cycles),
        "--speed", str(args.speed),
        "--body-offset-z", str(args.body_offset_z),
        "--stride", str(args.stride),
        "--swing-height", str(args.swing_height),
        "--minimum-soc", str(args.minimum_soc),
        "--authorization", AUTHORIZATION,
    ]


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


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        validate_args(args)
        phases = build_phases(args)
        total_ms = print_plan(args, phases)
        sequence = build_official_sequence(args)
        gait_count = sequence.gait_list.size()
        pace_count = sequence.pace_list.size()
        if gait_count != 8 * args.cycles + 2:
            raise ValueError("official sequence gait count mismatch")
        if pace_count != 4 * args.cycles + 5:
            raise ValueError("official sequence pace count mismatch")
        print(
            "[low-v4] official sequence object gait=%d pace=%d" % (
                gait_count, pace_count),
            flush=True,
        )
    except ValueError as error:
        print("[low-v4] invalid configuration: %s" % error, file=sys.stderr)
        return 2

    if args.sequence_worker:
        return run_sequence_worker(args, sequence)

    if not args.confirm:
        print("[low-v4] validation only; no motion sent", flush=True)
        return 0
    if args.authorization != AUTHORIZATION:
        print(
            "[low-v4] physical execution requires --authorization %s" % AUTHORIZATION,
            file=sys.stderr,
        )
        return 2

    rclpy.init()
    node = RobotMotionNode("low_profile_sequence_v4", args.namespace)
    worker = None
    try:
        node.wait_core_services()
        validate_bms(node.read_bms(), args.minimum_soc)
        status = node.wait_first_status()
        node.validate_status(status)
        print("[preflight] " + node.status_line(status), flush=True)

        # Put the controller in a known stable state before defining motion 400.
        stand_response = node.send_motion(RECOVERY_STAND, 25.0)
        if stand_response is None:
            raise RuntimeError("recovery stand response timed out")
        node.wait_motion_complete(RECOVERY_STAND, 8.0)

        # AbilitySet blocks inside C++, so execute it in a child process. The
        # parent remains responsive to Ctrl+C and can interrupt motion with 111.
        worker = subprocess.Popen(worker_command(args))
        while worker.poll() is None:
            rclpy.spin_once(node, timeout_sec=0.1)
        if worker.returncode == 24:
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.1)
            print("[low-v4] protected " + node.status_line(), flush=True)
            print(
                "[low-v4] controller reported 3024 (lifted protection); "
                "automatic motion 111 is intentionally suppressed",
                file=sys.stderr,
                flush=True,
            )
            print(
                "[low-v4] keep the robot supported; recover manually only "
                "after all four feet are firmly on the ground",
                file=sys.stderr,
                flush=True,
            )
            return 24
        if worker.returncode != 0:
            # Give the controller a short settling window before recovery.
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.1)
            node.send_motion(RECOVERY_STAND, 8.0)
            raise RuntimeError(
                "official run_sequence worker exited with code %d" %
                worker.returncode)

        # Allow status output to settle, then return to the normal stance.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        print("[low-v4] final " + node.status_line(), flush=True)
        node.send_motion(RECOVERY_STAND, 25.0)
        return 0
    except KeyboardInterrupt:
        print("[low-v4] Ctrl+C received; requesting recovery stand", flush=True)
        try:
            node.send_motion(RECOVERY_STAND, 8.0)
        except RuntimeError as error:
            print("[low-v4] recovery stand failed: %s" % error,
                  file=sys.stderr, flush=True)
        terminate_worker(worker)
        print("[low-v4] interrupted", flush=True)
        return 130
    except RuntimeError as error:
        print("[low-v4] stopped: %s" % error, file=sys.stderr, flush=True)
        print(
            "[low-v4] run stop_motion_now_v2.py --recover-stand if motion continues",
            file=sys.stderr,
            flush=True,
        )
        return 1
    finally:
        terminate_worker(worker)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
