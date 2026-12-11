#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run competition stages 1 through 6 in the prescribed sequence."""

import argparse
import math
import os
import shlex
import signal
import subprocess
import sys
import time


AUTHORIZATION = "RUN-ALL-STAGES"
STAGE1_TO_TRANSITION_WAIT_S = 3
BETWEEN_STAGES_WAIT_S = 25

STAGE_ROOT = "/home/mi/codex_work"
PYTHON = sys.executable or "python3"


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Run Stage 1, 1-to-2, 2, 3, 4, 5 and 6 in sequence")
    parser.add_argument(
        "rows", metavar="ROW", type=int, nargs=4,
        help="orange-ball row numbers for Stage 2 columns 1,2,3,4")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--authorization", default="")
    args = parser.parse_args(argv)
    if sorted(args.rows) != [1, 2, 3, 4]:
        parser.error("the four Stage 2 ROW values must be a permutation of 1,2,3,4")
    return args


def build_jobs(rows):
    stage2_rows = [str(value) for value in rows]
    return [
        {
            "name": "Stage 1",
            "cwd": os.path.join(STAGE_ROOT, "stage1"),
            "commands": [[
                PYTHON, "run_stage1_backward.py", "--confirm",
                "--authorization", "RUN-STAGE1-BACKWARD",
            ]],
            "wait_after": STAGE1_TO_TRANSITION_WAIT_S,
        },
        {
            "name": "Stage 1 -> Stage 2 transition",
            "cwd": os.path.join(STAGE_ROOT, "stage", "1_2"),
            "commands": [[
                PYTHON, "stage1_to_stage2.py", "--confirm",
                "--authorization", "RUN-STAGE1-TO-STAGE2",
            ]],
            "wait_after": BETWEEN_STAGES_WAIT_S,
        },
        {
            "name": "Stage 2",
            "cwd": os.path.join(STAGE_ROOT, "stage2"),
            "commands": [[
                PYTHON, "run_stage2_fixed_grid_odom.py",
            ] + stage2_rows + [
                "--confirm", "--authorization", "RUN-STAGE2-FIXED-GRID-ODOM",
            ]],
            "wait_after": BETWEEN_STAGES_WAIT_S,
        },
        {
            "name": "Stage 3",
            "cwd": os.path.join(STAGE_ROOT, "stage3"),
            "commands": [[PYTHON, "stage3_fixed_yellow_curve_ros.py"]],
            "wait_after": BETWEEN_STAGES_WAIT_S,
        },
        {
            "name": "Stage 4",
            "cwd": os.path.join(STAGE_ROOT, "stage4"),
            "commands": [[
                PYTHON, "run_stage4_state_machine.py", "--confirm",
                "--authorization", "RUN-STAGE4-ALL-LANES",
            ]],
            "wait_after": BETWEEN_STAGES_WAIT_S,
        },
        {
            "name": "Stage 5",
            "cwd": os.path.join(STAGE_ROOT, "stage5_real", "team_code"),
            "commands": [
                [PYTHON, "preflight_stage5_real.py"],
                [PYTHON, "stage5_all_phases_from_start.py",
                 "--start-phase", "1", "--end-phase", "1"],
            ],
            "wait_after": BETWEEN_STAGES_WAIT_S,
        },
        {
            "name": "Stage 6",
            "cwd": os.path.join(STAGE_ROOT, "odom_route_right1p4_forward2"),
            "commands": [[
                PYTHON, "run_odom_route.py",
                "--right", "1.42",
                "--forward", "2.03",
                "--right-turn", "49",
                "--low-backward", "3.05",
                "--low-left-turn", "447",
                "--final-backward", "0.60",
                "--confirm", "--authorization",
                "RUN-ODOM-RIGHT1P4-FORWARD2-V1",
            ]],
            "wait_after": 0,
        },
    ]


def format_command(command):
    return " ".join(shlex.quote(value) for value in command)


def validate_files(jobs):
    for job in jobs:
        if not os.path.isdir(job["cwd"]):
            raise RuntimeError("missing directory: " + job["cwd"])
        for command in job["commands"]:
            script = os.path.join(job["cwd"], command[1])
            if not os.path.isfile(script):
                raise RuntimeError("missing script: " + script)


def print_plan(jobs, rows):
    print("[all-stages] Stage 2 rows: %s" %
          " ".join(str(value) for value in rows), flush=True)
    for index, job in enumerate(jobs, 1):
        print("[all-stages] %d. %s" % (index, job["name"]), flush=True)
        for command in job["commands"]:
            print("[all-stages]    cd %s && %s" % (
                job["cwd"], format_command(command)), flush=True)
        if job["wait_after"]:
            print("[all-stages]    then wait %ds" % job["wait_after"],
                  flush=True)


def wait_between(seconds, next_name):
    deadline = time.monotonic() + seconds
    while True:
        remaining = int(math.ceil(deadline - time.monotonic()))
        if remaining <= 0:
            break
        if remaining <= 5 or remaining % 5 == 0:
            print("[all-stages] next=%s in %ds" % (
                next_name, remaining), flush=True)
        time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))


def run_command(command, cwd):
    print("[all-stages] RUN: cd %s && %s" % (
        cwd, format_command(command)), flush=True)
    process = subprocess.Popen(command, cwd=cwd, start_new_session=True)
    try:
        return process.wait()
    except KeyboardInterrupt:
        print("[all-stages] interrupting active child", file=sys.stderr,
              flush=True)
        try:
            os.killpg(process.pid, signal.SIGINT)
            process.wait(timeout=8.0)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=3.0)
        raise


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    jobs = build_jobs(args.rows)
    try:
        validate_files(jobs)
    except RuntimeError as error:
        print("[all-stages] validation failed: %s" % error,
              file=sys.stderr, flush=True)
        return 1

    print_plan(jobs, args.rows)
    if not args.confirm:
        print("[all-stages] validation only; no stage command executed",
              flush=True)
        return 0
    if args.authorization != AUTHORIZATION:
        print("[all-stages] physical execution requires --authorization %s" %
              AUTHORIZATION, file=sys.stderr, flush=True)
        return 2

    try:
        for index, job in enumerate(jobs):
            print("\n[all-stages] ===== %s START =====" % job["name"],
                  flush=True)
            for command in job["commands"]:
                result = run_command(command, job["cwd"])
                if result != 0:
                    print("[all-stages] %s failed with exit code %d; "
                          "remaining stages will not run" % (
                              job["name"], result), file=sys.stderr,
                          flush=True)
                    return result
            print("[all-stages] ===== %s COMPLETE =====" % job["name"],
                  flush=True)
            wait_seconds = job["wait_after"]
            if wait_seconds and index + 1 < len(jobs):
                wait_between(wait_seconds, jobs[index + 1]["name"])
    except KeyboardInterrupt:
        print("\n[all-stages] Ctrl+C received; sequence stopped",
              file=sys.stderr, flush=True)
        return 130

    print("\n[all-stages] ALL STAGES COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
