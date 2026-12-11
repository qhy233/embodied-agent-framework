#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source /home/ubuntu/data/param/ros2_setup.bash
source /home/ubuntu/ros2ws/install/setup.bash
source /home/ubuntu/XARM/install/setup.bash
export ROS_LOG_DIR="${TIENYI_ROS_LOG_DIR:-/tmp/tienyi20_web_ros_logs}"
mkdir -p "$ROS_LOG_DIR"
PYTHON_BIN="${TIENYI_PYTHON:-/home/ubuntu/eai/env/.venv/bin/python}"
exec "$PYTHON_BIN" server.py --host "${TIENYI_WEB_HOST:-0.0.0.0}" --port "${TIENYI_WEB_PORT:-8020}" "$@"
