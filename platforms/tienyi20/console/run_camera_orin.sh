#!/usr/bin/env bash
# Run on nvidia@127.0.0.1, once per camera, in separate terminals.
# This bypasses the vendor service wrapper (firmware update / USB reset).
set -eo pipefail
case "${1:-}" in
  head) camera_name=ob_camera_head; camera_serial=CAMERA_SERIAL_CHANGE_ME ;;
  left) camera_name=web_camera_a; camera_serial=CAMERA_SERIAL_CHANGE_ME ;;
  right) camera_name=web_camera_b; camera_serial=CAMERA_SERIAL_CHANGE_ME ;;
  *) echo 'Usage: bash run_camera_orin.sh head|left|right'; exit 2 ;;
esac
source /home/robot/data/param/ros2_setup.bash
source /home/robot/orbbec_camera_ros2/install/setup.bash
export ROS_LOG_DIR=/tmp/tienyi20_web_camera_logs
mkdir -p "$ROS_LOG_DIR"
exec ros2 launch orbbec_camera gemini_330_series.launch.py \
  camera_name:="$camera_name" serial_number:="$camera_serial" \
  enable_depth:=false enable_left_ir:=false enable_right_ir:=false \
  color_width:=640 color_height:=480 color_fps:=15
