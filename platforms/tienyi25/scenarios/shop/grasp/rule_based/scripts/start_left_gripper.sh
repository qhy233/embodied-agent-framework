#!/usr/bin/env bash
set -euo pipefail

server=/home/robot/eai/tienyi2_pro_move/robotiq_node_zmq_standalone.py
python=/home/robot/eai/env/bin/python3
device=${LEFT_GRIPPER_DEVICE:-/dev/serial/by-id/usb-FTDI_USB_TO_RS-485_DAAQS8XX-if00-port0}

if pgrep -f '[r]obotiq_node_zmq_standalone.py.*--server_set_port 4242' >/dev/null; then
  echo "left gripper server already running on ports 4242/4243"
  exit 0
fi

for path in "$python" "$server" "$device"; do
  if [[ ! -e "$path" ]]; then
    echo "left gripper dependency not found: $path" >&2
    exit 1
  fi
done

exec "$python" "$server" \
  --server_ip 127.0.0.1 \
  --server_set_port 4242 \
  --server_get_port 4243 \
  --hand_dev_ip "$device" \
  --hand_slave_id 9 \
  --state_read_freq 30
