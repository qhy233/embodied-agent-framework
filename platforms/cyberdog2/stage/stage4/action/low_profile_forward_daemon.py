#!/usr/bin/env python3
"""Stage 4 copy of the frontend's persistent verified low-profile dispatcher.

The browser server owns all safety gates and sends JSON commands on stdin.
This process deliberately creates Cyberdog only once, so a held key never pays
the several-second Python/ROS/AbilitySet startup cost that made the old
spawn-per-key design unusable.

This file does not publish a motion while it is starting or while running with
--validate-only.  A sequence is dispatched only after an explicit MOVE command
is received from the already-armed frontend.
"""

from __future__ import print_function

import argparse
import importlib.util
import json
import math
import os
import signal
import sys
import threading


ROOT = "/home/mi/codex_work"
DEFAULT_NS = "/mi_desktop_48_b0_2d_7a_ff_fe"
AUTHORIZATION = "RUN-LOW-KEYBOARD-DAEMON-V1"

SOURCES = {
    "forward": ROOT + "/stage4/action/low_profile_forward/run_low_profile_sequence_v4.py",
    "sideways": ROOT + "/stage4/action/low_profile_sideways/run_low_profile_sideways_v5.py",
    "backward": ROOT + "/low_profile_backward/run_low_profile_backward_v1.py",
    "turn": ROOT + "/turning_actions/run_low_profile_turn_v5.py",
    "arc": ROOT + "/low_profile_arc_v1/run_low_profile_arc_v1.py",
}

DIRECTIONS = (
    "forward", "backward", "left", "right", "turn_left", "turn_right")
ARC_PROFILES = ("calibration", "large")
ARC_DIRECTIONS = tuple(
    "arc_%s_%s_%s" % (profile, travel, turn)
    for profile in ARC_PROFILES
    for travel in ("forward", "backward")
    for turn in ("left", "right"))


def emit(event, **fields):
    message = {"event": event}
    message.update(fields)
    print("[low-keyboard] " + json.dumps(
        message, ensure_ascii=False, separators=(",", ":")), flush=True)


def load_source(name, path):
    if not os.path.isfile(path):
        raise RuntimeError("missing source: " + path)
    directory = os.path.dirname(path)
    sys.path.insert(0, directory)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        try:
            sys.path.remove(directory)
        except ValueError:
            pass


def build_sequences(namespace, backward_profile, turn_profile,
                    include_precision_builder=False,
                    include_timed_builder=False):
    """Build only the already hardware-tested trajectory families."""
    sideways = load_source("low_keyboard_sideways_v5", SOURCES["sideways"])
    backward = load_source("low_keyboard_backward_v1", SOURCES["backward"])
    turn = load_source("low_keyboard_turn_v5", SOURCES["turn"])
    arc = load_source("low_keyboard_arc_v1", SOURCES["arc"])

    # The old forward V4 used diagonal-pair swings separated by no-contact
    # transitions and was visibly hesitant.  The operator-confirmed rapid
    # backward V1 is a smooth RR->FR->RL->FL wave with one swing foot, three
    # support feet, 150 ms phases, MPC tracking and staged acceleration. Build
    # a second independent V1 object and mirror only its X quantities. This
    # preserves all support, cadence, height and recovery constraints.
    forward_args = backward.resolve_profile(backward.parse_args([
        "--namespace", namespace, "--profile", "rapid",
    ]))
    backward.validate_args(forward_args)

    def keep_sequence_low(source, body_offset_z):
        """Clone a trajectory while keeping its head/tail at low height."""
        from mi.cyberdog_vp.abilityset import (
            MotionSequence, MotionSequenceGait, MotionSequencePace)
        sequence = MotionSequence()
        sequence.name = str(source.name) + "_persistent_low"
        sequence.describe = str(source.describe) + "; persistent low stance"

        for index in range(source.gait_list.size()):
            old = source.gait_list.at(index)
            gait = MotionSequenceGait()
            gait.right_forefoot = bool(old.right_forefoot)
            gait.left_forefoot = bool(old.left_forefoot)
            gait.right_hindfoot = bool(old.right_hindfoot)
            gait.left_hindfoot = bool(old.left_hindfoot)
            gait.duration = int(old.duration)
            sequence.gait_list.push_back(gait)

        def copy_xyz(old, new):
            new.x = float(old.x)
            new.y = float(old.y)
            new.z = float(old.z)

        low_z = float(body_offset_z)
        for index in range(source.pace_list.size()):
            old = source.pace_list.at(index)
            pace = MotionSequencePace()
            copy_xyz(old.twist.linear, pace.twist.linear)
            copy_xyz(old.twist.angular, pace.twist.angular)
            copy_xyz(old.centroid.position, pace.centroid.position)
            pace.centroid.position.z = min(
                float(old.centroid.position.z), low_z)
            pace.centroid.orientation.x = float(old.centroid.orientation.x)
            pace.centroid.orientation.y = float(old.centroid.orientation.y)
            pace.centroid.orientation.z = float(old.centroid.orientation.z)
            pace.centroid.orientation.w = float(old.centroid.orientation.w)
            copy_xyz(old.weight.linear, pace.weight.linear)
            copy_xyz(old.weight.angular, pace.weight.angular)
            for old_foot, new_foot in zip(
                    (old.right_forefoot, old.left_forefoot,
                     old.right_hindfoot, old.left_hindfoot),
                    (pace.right_forefoot, pace.left_forefoot,
                     pace.right_hindfoot, pace.left_hindfoot)):
                copy_xyz(old_foot, new_foot)
                new_foot.w = float(old_foot.w)
            pace.friction_coefficient = float(old.friction_coefficient)
            pace.landing_gain = float(old.landing_gain)
            pace.use_mpc_track = bool(old.use_mpc_track)
            pace.duration = int(old.duration)
            sequence.pace_list.push_back(pace)
        return sequence

    def mirror_forward(source, args):
        # Vector.at() returns a value copy in the installed AbilitySet binding,
        # so nested fields cannot be mirrored in place. Rebuild every gait and
        # pace explicitly and push the completed object into a new sequence.
        from mi.cyberdog_vp.abilityset import (
            MotionSequence, MotionSequenceGait, MotionSequencePace)
        sequence = MotionSequence()
        sequence.name = "codex_low_profile_forward_wave_v1"
        sequence.describe = "forward mirror of verified rapid backward wave"

        for index in range(source.gait_list.size()):
            old = source.gait_list.at(index)
            gait = MotionSequenceGait()
            gait.right_forefoot = bool(old.right_forefoot)
            gait.left_forefoot = bool(old.left_forefoot)
            gait.right_hindfoot = bool(old.right_hindfoot)
            gait.left_hindfoot = bool(old.left_hindfoot)
            gait.duration = int(old.duration)
            sequence.gait_list.push_back(gait)

        def copy_xyz(old, new, mirror_x=False):
            new.x = -float(old.x) if mirror_x else float(old.x)
            new.y = float(old.y)
            new.z = float(old.z)

        for index in range(source.pace_list.size()):
            old = source.pace_list.at(index)
            pace = MotionSequencePace()
            copy_xyz(old.twist.linear, pace.twist.linear, mirror_x=True)
            copy_xyz(old.twist.angular, pace.twist.angular)
            copy_xyz(old.centroid.position, pace.centroid.position, mirror_x=True)
            pace.centroid.orientation.x = float(old.centroid.orientation.x)
            pace.centroid.orientation.y = float(old.centroid.orientation.y)
            pace.centroid.orientation.z = float(old.centroid.orientation.z)
            pace.centroid.orientation.w = float(old.centroid.orientation.w)
            copy_xyz(old.weight.linear, pace.weight.linear)
            copy_xyz(old.weight.angular, pace.weight.angular)
            for old_foot, new_foot in zip(
                    (old.right_forefoot, old.left_forefoot,
                     old.right_hindfoot, old.left_hindfoot),
                    (pace.right_forefoot, pace.left_forefoot,
                     pace.right_hindfoot, pace.left_hindfoot)):
                copy_xyz(old_foot, new_foot, mirror_x=True)
                new_foot.w = float(old_foot.w)
            pace.friction_coefficient = float(old.friction_coefficient)
            pace.landing_gain = float(old.landing_gain)
            pace.use_mpc_track = bool(old.use_mpc_track)
            pace.duration = int(old.duration)
            sequence.pace_list.push_back(pace)

        movement_steps = 4 * args.cycles
        for index in range(movement_steps):
            gait = sequence.gait_list.at(index)
            pace = sequence.pace_list.at(index + 1)
            contacts = (
                gait.right_forefoot, gait.left_forefoot,
                gait.right_hindfoot, gait.left_hindfoot)
            if sum(int(value) for value in contacts) != 3:
                raise ValueError("forward phase %d is not three-foot support" % index)
            if pace.twist.linear.x <= 0.0:
                raise ValueError("forward phase %d is not +X" % index)
        return sequence

    left_args = sideways.resolve_profile(sideways.parse_args([
        "--namespace", namespace, "--profile", "continuous",
        "--direction", "left", "--cycles", "16",
        "--lateral-speed", "0.050",
    ]))
    right_args = sideways.resolve_profile(sideways.parse_args([
        "--namespace", namespace, "--profile", "continuous",
        "--direction", "right", "--cycles", "16",
        "--lateral-speed", "0.050",
    ]))
    sideways.validate_args(left_args)
    sideways.validate_args(right_args)

    backward_args = backward.resolve_profile(backward.parse_args([
        "--namespace", namespace, "--profile", backward_profile,
    ]))
    backward.validate_args(backward_args)

    def turn_args(direction):
        result = turn.runner.resolve_profile(turn.runner.parse_args([
            "--namespace", namespace, "--profile", turn_profile,
            "--direction", direction,
        ]))
        turn.runner.validate_args(result)
        return result

    turn_left_args = turn_args("left")
    turn_right_args = turn_args("right")
    sequences = {
        "forward": mirror_forward(keep_sequence_low(
            backward.build_sequence(forward_args),
            forward_args.body_offset_z), forward_args),
        "left": keep_sequence_low(
            sideways.build_sequence(left_args), left_args.body_offset_z),
        "right": keep_sequence_low(
            sideways.build_sequence(right_args), right_args.body_offset_z),
        "backward": keep_sequence_low(
            backward.build_sequence(backward_args), backward_args.body_offset_z),
        "turn_left": keep_sequence_low(
            turn.build_sequence(turn_left_args), turn_left_args.body_offset_z),
        "turn_right": keep_sequence_low(
            turn.build_sequence(turn_right_args), turn_right_args.body_offset_z),
    }

    # Bounded low-profile arcs are one-shot sequences, not held-key segments.
    # Importing arc is side-effect free: it does not replace the shared V5
    # turn runner hooks used by parameterized in-place turns.
    for profile in ARC_PROFILES:
        for travel in ("forward", "backward"):
            for side in ("left", "right"):
                arc_args = arc.resolve_profile(arc.parse_args([
                    "--namespace", namespace,
                    "--profile", profile,
                    "--travel", travel,
                    "--turn", side,
                    "--minimum-soc", "20",
                ]))
                arc.validate_args(arc_args)
                arc_sequence = arc.build_sequence(arc_args)
                arc.validate_sequence_invariants(arc_args, arc_sequence)
                key = "arc_%s_%s_%s" % (profile, travel, side)
                sequences[key] = keep_sequence_low(
                    arc_sequence, arc_args.body_offset_z)

    def build_precision(direction, value):
        """Build an unrestricted positive parameterized sequence.

        Translation values are metres and turn values are degrees.  This is
        deliberately trajectory-based rather than wall-clock based so the
        low-profile action retains the verified acceleration, support and
        recovery phases.
        """
        value = float(value)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("distance/angle must be a finite positive number")

        def translation_plan(target, seconds_per_factor, preferred_speed):
            # speed_factor_sum(n) is 1.5 for n=1 and 4*n-3 for n>=2.
            # Pick an unbounded cycle count so velocity never exceeds the
            # original tested profile speed.  Tiny positive requests use one
            # cycle with a proportionally smaller velocity.
            cycles = max(1, int(math.ceil(
                (target / (seconds_per_factor * preferred_speed) + 3.0) /
                4.0)))
            if cycles == 2:
                cycles = 3
            factor_sum = (1.5 if cycles <= 2 else 4.0 * cycles - 3.0)
            speed = target / (seconds_per_factor * factor_sum)
            while speed > preferred_speed:
                cycles += 1
                factor_sum = 4.0 * cycles - 3.0
                speed = target / (seconds_per_factor * factor_sum)
            return cycles, speed

        if direction in ("left", "right"):
            cycles, speed = translation_plan(value, 0.150, 0.050)
            args = sideways.resolve_profile(sideways.parse_args([
                "--namespace", namespace, "--profile", "continuous",
                "--direction", direction, "--cycles", str(cycles),
                "--lateral-speed", "%.12f" % speed,
                "--minimum-soc", "20",
            ]))
            return keep_sequence_low(
                sideways.build_sequence(args), args.body_offset_z)

        if direction in ("forward", "backward"):
            cycles, speed = translation_plan(value, 0.150, 0.085)
            args = backward.resolve_profile(backward.parse_args([
                "--namespace", namespace, "--profile", "rapid",
                "--cycles", str(cycles), "--speed", "%.8f" % speed,
                "--minimum-soc", "20",
            ]))
            source = keep_sequence_low(
                backward.build_sequence(args), args.body_offset_z)
            return mirror_forward(source, args) if direction == "forward" else source

        if direction in ("turn_left", "turn_right"):
            # Use as many complete diagonal cycles as necessary while keeping
            # yaw rate at or below the original 0.27 rad/s profile.  There is
            # deliberately no angle or cycle-count ceiling.
            target_rad = math.radians(value)
            cycles = max(2, int(math.ceil(
                target_rad / (0.480 * 0.27) + 1.9)))
            def turn_factor_sum(count):
                if count == 2:
                    return 0.70
                if count == 3:
                    return 1.40
                if count == 4:
                    return 2.10
                return count - 1.90
            while True:
                factor_sum = turn_factor_sum(cycles)
                seconds = 2.0 * (180 + 60) / 1000.0 * factor_sum
                yaw_rate = target_rad / seconds
                if yaw_rate <= 0.27:
                    break
                cycles += 1
            side = "left" if direction == "turn_left" else "right"
            args = turn.runner.resolve_profile(turn.runner.parse_args([
                "--namespace", namespace, "--profile", "balanced",
                "--direction", side, "--cycles", str(cycles),
                "--yaw-rate", "%.8f" % yaw_rate,
                "--body-offset-z", "-0.035", "--swing-height", "0.022",
                "--step-duration-ms", "180", "--minimum-soc", "20",
            ]))
            return keep_sequence_low(
                turn.build_sequence(args), args.body_offset_z)
        raise ValueError("unknown precision direction: " + str(direction))

    def build_timed(direction, speed, duration):
        """Build one low-profile translation with editable speed and time.

        The verified V1/V5 trajectories move in complete four-leg cycles.
        One movement cycle is 0.6 seconds, so the requested duration is
        rounded to the nearest complete cycle. Entry, recenter and the
        stationary low tail remain unchanged and are not counted as movement
        time.
        """
        if direction not in ("forward", "backward", "left", "right"):
            raise ValueError("timed low motion only supports four translations")
        speed = float(speed)
        duration = float(duration)
        if not math.isfinite(speed) or not math.isfinite(duration):
            raise ValueError("speed and duration must be finite")
        if direction in ("left", "right"):
            if not 0.020 <= speed <= 0.050:
                raise ValueError("low lateral speed must be in [0.020, 0.050] m/s")
            max_cycles = 16
        else:
            if not 0.020 <= speed <= 0.100:
                raise ValueError("low forward/backward speed must be in [0.020, 0.100] m/s")
            # A long one-shot translation (for example 3.15 m backward)
            # needs more than the original 12-second/20-cycle ceiling.
            max_cycles = 80
        if not 0.600 <= duration <= 0.600 * max_cycles:
            raise ValueError("low duration is outside the supported range")
        cycles = int(math.floor(duration / 0.600 + 0.5))
        if cycles < 1 or cycles > max_cycles:
            raise ValueError(
                "low duration rounds outside the supported cycle range")
        effective_duration = 0.600 * cycles

        if direction in ("left", "right"):
            args = sideways.resolve_profile(sideways.parse_args([
                "--namespace", namespace, "--profile", "continuous",
                "--direction", direction, "--cycles", str(cycles),
                "--lateral-speed", "%.12f" % speed,
                "--minimum-soc", "20",
            ]))
            sideways.validate_args(args)
            sequence = keep_sequence_low(
                sideways.build_sequence(args), args.body_offset_z)
        else:
            args = backward.resolve_profile(backward.parse_args([
                "--namespace", namespace, "--profile", "rapid",
                "--cycles", str(cycles), "--speed", "%.12f" % speed,
                "--minimum-soc", "20",
            ]))
            backward.validate_args(args)
            source = keep_sequence_low(
                backward.build_sequence(args), args.body_offset_z)
            sequence = mirror_forward(source, args) if direction == "forward" else source
        return sequence, effective_duration, cycles

    if include_precision_builder and include_timed_builder:
        return sequences, build_precision, build_timed
    if include_precision_builder:
        return sequences, build_precision
    if include_timed_builder:
        return sequences, build_timed
    return sequences


class Dispatcher(object):
    def __init__(self, cyberdog, sequences, precision_builder,
                 timed_builder=None):
        self.cyberdog = cyberdog
        self.sequences = sequences
        self.precision_builder = precision_builder
        self.timed_builder = timed_builder
        self.condition = threading.Condition()
        self.desired = None
        self.running = None
        self.shutdown = False
        self.fault = None
        self.generation = 0
        self.once_sequence = None
        self.once_value = None

    def move(self, direction):
        if direction not in DIRECTIONS:
            raise ValueError("unknown direction: " + str(direction))
        with self.condition:
            if self.fault:
                raise RuntimeError("dispatcher fault: " + self.fault)
            changed = self.desired != direction
            if changed:
                self.generation += 1
                self.desired = direction
                self.condition.notify_all()
        if changed:
            emit("ACCEPTED", direction=direction)

    def stop(self):
        with self.condition:
            self.generation += 1
            self.desired = None
            self.once_sequence = None
            self.once_value = None
            idle = self.running is None
            self.condition.notify_all()
        emit("STOP_ACCEPTED", idle=idle)

    def precision(self, direction, value):
        if direction not in DIRECTIONS:
            raise ValueError("unknown direction: " + str(direction))
        with self.condition:
            if self.fault:
                raise RuntimeError("dispatcher fault: " + self.fault)
            if self.running is not None or self.desired is not None:
                raise RuntimeError("another low-profile sequence is active")
        # Build outside the condition; construction sends no motion.
        sequence = self.precision_builder(direction, value)
        with self.condition:
            if self.running is not None or self.desired is not None:
                raise RuntimeError("another low-profile sequence became active")
            self.generation += 1
            self.desired = direction
            self.once_sequence = sequence
            self.once_value = float(value)
            self.condition.notify_all()
        emit("PRECISION_ACCEPTED", direction=direction, value=float(value))

    def timed(self, direction, speed, duration):
        if direction not in ("forward", "backward", "left", "right"):
            raise ValueError("unknown timed low direction: " + str(direction))
        with self.condition:
            if self.fault:
                raise RuntimeError("dispatcher fault: " + self.fault)
            if self.running is not None or self.desired is not None:
                raise RuntimeError("another low-profile sequence is active")
        if self.timed_builder is None:
            raise RuntimeError("timed low-profile builder is unavailable")
        sequence, effective_duration, cycles = self.timed_builder(
            direction, speed, duration)
        with self.condition:
            if self.running is not None or self.desired is not None:
                raise RuntimeError("another low-profile sequence became active")
            self.generation += 1
            self.desired = direction
            self.once_sequence = sequence
            self.once_value = {
                "kind": "timed", "speed": float(speed),
                "requested_duration": float(duration),
                "effective_duration": effective_duration,
                "cycles": cycles,
            }
            self.condition.notify_all()
        emit(
            "TIMED_ACCEPTED", direction=direction, speed=float(speed),
            requested_duration=float(duration),
            effective_duration=effective_duration, cycles=cycles)

    def segment(self, direction):
        """Run exactly one prebuilt low-profile segment for safe replay."""
        if direction not in DIRECTIONS:
            raise ValueError("unknown direction: " + str(direction))
        with self.condition:
            if self.fault:
                raise RuntimeError("dispatcher fault: " + self.fault)
            if self.running is not None or self.desired is not None:
                raise RuntimeError("another low-profile sequence is active")
            self.generation += 1
            self.desired = direction
            self.once_sequence = self.sequences[direction]
            self.once_value = "recorded_segment"
            self.condition.notify_all()
        emit("SEGMENT_ACCEPTED", direction=direction)

    def arc(self, profile, travel, turn):
        key = "arc_%s_%s_%s" % (profile, travel, turn)
        if key not in ARC_DIRECTIONS or key not in self.sequences:
            raise ValueError("unknown low-profile arc: " + key)
        with self.condition:
            if self.fault:
                raise RuntimeError("dispatcher fault: " + self.fault)
            if self.running is not None or self.desired is not None:
                raise RuntimeError("another low-profile sequence is active")
            self.generation += 1
            self.desired = key
            self.once_sequence = self.sequences[key]
            self.once_value = profile
            self.condition.notify_all()
        emit(
            "ARC_ACCEPTED", direction=key, profile=profile,
            travel=travel, turn=turn)

    def reset(self):
        """Clear a latched safety fault only while no sequence is running."""
        with self.condition:
            if self.running is not None:
                raise RuntimeError("cannot reset while a sequence is running")
            self.generation += 1
            self.desired = None
            self.once_sequence = None
            self.once_value = None
            self.fault = None
            self.condition.notify_all()
        emit("RESET")

    def close(self):
        with self.condition:
            self.desired = None
            self.once_sequence = None
            self.once_value = None
            self.shutdown = True
            self.condition.notify_all()

    def run(self):
        while True:
            with self.condition:
                while self.desired is None and not self.shutdown:
                    self.condition.wait()
                if self.shutdown:
                    return
                direction = self.desired
                generation = self.generation
                self.running = direction
                once_sequence = self.once_sequence
                once_value = self.once_value
            emit("START", direction=direction,
                 precision=once_sequence is not None, value=once_value)
            try:
                result = self.cyberdog.motion.run_sequence(
                    once_sequence if once_sequence is not None
                    else self.sequences[direction])
                response = result.response
                ok = bool(response.result)
                code = int(response.code)
                describe = str(response.describe)
            except Exception as error:
                ok = False
                code = -1
                describe = str(error)
            with self.condition:
                self.running = None
                completed_once = (
                    once_sequence is not None and
                    self.generation == generation)
                if completed_once:
                    self.desired = None
                    self.once_sequence = None
                    self.once_value = None
                interrupted = (not completed_once and (
                    self.generation != generation or
                    self.desired != direction))
                # A successful bounded segment is repeated only while the
                # browser still holds the same direction. STOP or a direction
                # change is observed here before another dispatch.
                if not ok and interrupted:
                    emit("INTERRUPTED", direction=direction, code=code,
                         describe=describe)
                elif not ok and code == 3024:
                    self.desired = None
                    self.fault = "%s code=%d %s" % (
                        direction, code, describe)
                    emit("FAULT", direction=direction, code=code,
                         error=describe)
                elif not ok:
                    # Do not poison the dispatcher forever for a transport or
                    # controller rejection. The frontend locks movement and a
                    # new explicit arm request performs RESET after checking
                    # BMS and motion_status again.
                    self.desired = None
                    emit("ERROR", direction=direction, code=code,
                         error=describe)
                idle_after_segment = self.desired is None

            # A held key renews finite motion-400 segments.  Do not advertise
            # an idle DONE between renewals or direction switches: the
            # frontend would start stationary motion 201 while the next
            # low-profile sequence is taking ownership.  DONE is reserved for
            # the real idle boundary (key release or one-shot completion).
            if ok:
                emit("DONE" if idle_after_segment else "SEGMENT_DONE",
                     direction=direction, result=True, code=code,
                     describe=describe)


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--namespace", default=DEFAULT_NS)
    parser.add_argument("--authorization", default="")
    parser.add_argument("--backward-profile", default="rapid",
                        choices=("micro", "calibration", "balanced", "rapid"))
    parser.add_argument("--turn-profile", default="calibration",
                        choices=("micro", "calibration", "balanced"))
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    built = build_sequences(
        args.namespace.rstrip("/"), args.backward_profile, args.turn_profile,
        include_precision_builder=True, include_timed_builder=True)
    sequences, precision_builder, timed_builder = built
    emit("BUILT", directions=list(DIRECTIONS), arcs=list(ARC_DIRECTIONS))
    if args.validate_only:
        emit("VALIDATED", motion_sent=False)
        return 0
    if args.authorization != AUTHORIZATION:
        emit("FATAL", error="authorization rejected")
        return 2

    from mi.cyberdog_vp.abilityset import Cyberdog
    # Use a distinct ROS/AbilitySet name so the autonomous state machine can
    # coexist with an idle cyberdog_control_frontend process.
    cyberdog = Cyberdog(
        "codex_stage4_low_daemon", args.namespace.rstrip("/"), True, "")
    cyberdog.set_log(False)
    dispatcher = Dispatcher(
        cyberdog, sequences, precision_builder, timed_builder)
    worker = threading.Thread(target=dispatcher.run)
    worker.daemon = True
    worker.start()
    emit("READY", motion_sent=False)

    stopping = [False]

    def on_signal(_signum, _frame):
        stopping[0] = True
        dispatcher.close()

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    while not stopping[0]:
        line = sys.stdin.readline()
        if not line:
            break
        try:
            command = json.loads(line)
            action = command.get("command")
            if action == "move":
                dispatcher.move(command.get("direction"))
            elif action == "precision":
                dispatcher.precision(
                    command.get("direction"), command.get("value"))
            elif action == "timed":
                dispatcher.timed(
                    command.get("direction"), command.get("speed"),
                    command.get("duration"))
            elif action == "segment":
                dispatcher.segment(command.get("direction"))
            elif action == "arc":
                dispatcher.arc(
                    command.get("profile"), command.get("travel"),
                    command.get("turn"))
            elif action == "stop":
                dispatcher.stop()
            elif action == "reset":
                dispatcher.reset()
            elif action == "shutdown":
                break
            else:
                raise ValueError("unknown command")
        except Exception as error:
            emit("REJECTED", error=str(error))
    dispatcher.close()
    emit("EXIT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
