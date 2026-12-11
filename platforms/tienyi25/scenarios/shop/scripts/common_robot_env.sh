#!/usr/bin/env bash
# 仅供其他脚本 source：加载机器人、MoveIt、eai 和项目 Python 环境。
set +u
source /home/robot/xos/setup.bash
source /home/robot/XARM/install/setup.bash
if [[ -f /home/robot/XARM/install/moveit_env.bash ]]; then
  source /home/robot/XARM/install/moveit_env.bash
fi
source /home/robot/eai/env/bin/activate
set -u
source "$(dirname "${BASH_SOURCE[0]}")/common_env.sh"
