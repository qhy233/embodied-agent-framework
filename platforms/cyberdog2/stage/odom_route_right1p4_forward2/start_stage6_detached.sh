#!/bin/bash
set -eu

route_dir="$HOME/codex_work/odom_route_right1p4_forward2"
log_dir="$route_dir/logs"
pid_file="$route_dir/stage6.pid"
mkdir -p "$log_dir"

if [ -f "$pid_file" ]; then
    old_pid=$(sed -n '1p' "$pid_file")
    if [ -n "$old_pid" ] && kill -0 "$old_pid" 2>/dev/null; then
        echo "Stage6 is already running: PID $old_pid"
        exit 1
    fi
fi

stamp=$(date +%Y%m%d_%H%M%S)
log_file="$log_dir/stage6_$stamp.log"
cd "$route_dir"
nohup setsid python3 run_odom_route.py \
    --confirm \
    --authorization RUN-ODOM-RIGHT1P4-FORWARD2-V1 \
    >"$log_file" 2>&1 </dev/null &
route_pid=$!
echo "$route_pid" >"$pid_file"
echo "Stage6 started detached: PID $route_pid"
echo "Log: $log_file"
