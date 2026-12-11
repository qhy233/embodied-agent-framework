#!/usr/bin/env bash
# Formal XARM/MoveIt services. No lightweight planner fallback.
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")"
# The vendor setup overwrites ROS_DOMAIN_ID; preserve an explicitly selected domain.
selected_domain="${ROS_DOMAIN_ID-}"
setups="$(python3 -c 'import json; print("\n".join(json.load(open("startup.json"))["moveit"]["environment"]))')"
while IFS= read -r setup; do source "$setup"; done <<< "$setups"
if [[ -n "$selected_domain" ]]; then export ROS_DOMAIN_ID="$selected_domain"; fi
export ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp/tienyi20_web_ros_logs}"
mkdir -p "$ROS_LOG_DIR"
exec python3 -m scripts.moveit_stack
