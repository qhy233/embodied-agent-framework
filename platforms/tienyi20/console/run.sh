#!/usr/bin/env bash
# Start/reuse Web, grippers and cameras; activation can move gripper fingers.
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")"
exec python3 -m scripts.start_console "$@"
