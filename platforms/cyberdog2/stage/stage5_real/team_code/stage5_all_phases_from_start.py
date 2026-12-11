#!/usr/bin/env python3
"""
Stage 5 total entry script.

This file is intentionally kept as the command-facing entry point because the
runtime notes and launch workflow call it directly:

    python3 /home/mi/codex_work/stage5_real/team_code/stage5_all_phases_from_start.py

The actual Stage 5 policy now uses the fixed-course sidewalk strategy in
stage5_sidewalk_fixed.py.  That strategy follows the reference-style approach:
walk straight on flat bridge sections, traverse sloped bridge sections sideways,
turn early at slope corners, jump down near the final exit, then walk toward the
Stage 6 handoff area.
"""

import argparse

import stage5_sidewalk_fixed


def run(start_phase=1, namespace="/mi_desktop_48_b0_2d_7a_ff_fe",
        minimum_soc=40, jump_motion_id=0, authorization="", end_phase=10):
    return stage5_sidewalk_fixed.run(
        start_phase=start_phase,
        namespace=namespace,
        minimum_soc=minimum_soc,
        end_phase=end_phase,
        jump_motion_id=jump_motion_id,
        authorize_jump=authorization == "AUTHORIZE-STAGE5-REAL-JUMP")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full Stage 5 from the stage start.")
    parser.add_argument(
        "--start-phase",
        type=int,
        default=1,
        choices=range(1, 11),
        help="Resume from a Stage 5 sidewalk-strategy phase. Default: 1.",
    )
    parser.add_argument("--namespace", default="/mi_desktop_48_b0_2d_7a_ff_fe")
    parser.add_argument("--end-phase", type=int, default=10, choices=range(1, 11))
    parser.add_argument("--minimum-soc", type=int, default=40)
    parser.add_argument("--jump-motion-id", type=int, default=0)
    parser.add_argument("--authorization", default="")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print("REAL STAGE5 DRY RUN: no ROS node and no motion command")
        print("start_phase=%d end_phase=%d namespace=%s minimum_soc=%d" % (
            args.start_phase, args.end_phase, args.namespace, args.minimum_soc))
        print("jump_authorized=%s jump_motion_id=%d" % (
            args.authorization == "AUTHORIZE-STAGE5-REAL-JUMP", args.jump_motion_id))
        raise SystemExit(0)
    ok = run(start_phase=args.start_phase, namespace=args.namespace,
             minimum_soc=args.minimum_soc,
             end_phase=args.end_phase,
             jump_motion_id=args.jump_motion_id,
             authorization=args.authorization)
    raise SystemExit(0 if ok else 2)
