#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common_env.sh"
for script in scripts/*.sh; do
  if [[ ! -x "$script" ]]; then
    echo "脚本缺少可执行权限：$script" >&2
    exit 1
  fi
done
bash -n scripts/*.sh
python3 -m unittest discover -s tests -v
python3 shop_task_18.py --check
