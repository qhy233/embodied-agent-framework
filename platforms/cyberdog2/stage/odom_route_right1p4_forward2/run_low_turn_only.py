#!/usr/bin/env python3
"""Run only the Stage-6 low-profile wave turn."""

from __future__ import print_function

import argparse
import sys

from run_odom_route import (
    FrontendClient, ensure_backend, ensure_low_controller_ready,
    finish_with_safe_lie, prepare_from_prone, run_low_route_finish,
    switch_to_low_mode,
)


AUTHORIZATION = "RUN-STAGE6-LOW-TURN-ONLY"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--angle", type=float, required=True)
    parser.add_argument("--segment-timeout", type=float, default=180.0)
    parser.add_argument("--base-url", default="http://127.0.0.1:8780")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--authorization", default="")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if not 1.0 <= args.angle <= 450.0:
        raise RuntimeError("--angle must be in [1, 450] command-space degrees")
    print("[turn-only] 111 stand -> 201 low -> left %.1fdeg -> 101 lie" %
          args.angle, flush=True)
    if not args.confirm:
        print("[turn-only] VALIDATED: NO MOTION SENT", flush=True)
        return 0
    if args.authorization != AUTHORIZATION:
        raise RuntimeError(
            "physical execution requires --authorization %s" % AUTHORIZATION)
    ensure_backend(args.base_url)
    client = FrontendClient(args.base_url, args.segment_timeout)
    client.connect()
    prepare_from_prone(client)
    ensure_low_controller_ready(client)
    switch_to_low_mode(client)
    try:
        run_low_route_finish(
            client, 0.0, args.angle, 0.0, args.segment_timeout)
        finish_with_safe_lie(client)
    except (KeyboardInterrupt, Exception):
        client.stop_and_lock()
        raise
    print("[turn-only] DONE: safe lie and locked", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
