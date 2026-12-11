#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/common_robot_env.sh"
python3 shop_task_18.py --execute "$@"
