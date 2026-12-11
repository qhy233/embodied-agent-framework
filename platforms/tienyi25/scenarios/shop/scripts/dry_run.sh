#!/usr/bin/env bash
set -euo pipefail
for argument in "$@"; do
  if [[ "$argument" == "--execute" ]]; then
    echo "dry_run.sh拒绝--execute；实机请使用scripts/real_run.sh" >&2
    exit 2
  fi
done
source "$(dirname "$0")/common_env.sh"
python3 shop_task_18.py "$@"
