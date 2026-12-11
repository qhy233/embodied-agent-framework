#!/usr/bin/env bash
set -euo pipefail

server=/home/robot/eai/robotiq_node_zmq_standalone.py
python=/home/robot/eai/env/bin/python3
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
settings=${GRASP_MACHINE_SETTINGS:-"$script_dir/../../perception/config/machine_settings_36.json"}

for path in "$python" "$server" "$settings"; do
  if [[ ! -e "$path" ]]; then
    echo "right gripper dependency not found: $path" >&2
    exit 1
  fi
done

mapfile -t config < <("$python" - "$settings" right <<'PY'
import json
import sys

item = json.load(open(sys.argv[1], encoding="utf-8"))["grippers"][sys.argv[2]]
for key in ("serial_device", "server_ip", "set_port", "get_port", "slave_id", "state_read_freq"):
    print(item[key])
PY
)
device=${RIGHT_GRIPPER_DEVICE:-${config[0]}}
server_ip=${config[1]}
set_port=${config[2]}
get_port=${config[3]}
slave_id=${config[4]}
state_read_freq=${config[5]}

if pgrep -f "[r]obotiq_node_zmq_standalone.py.*--server_set_port $set_port" >/dev/null; then
  echo "right gripper server already running on ports $set_port/$get_port"
  exit 0
fi

if [[ ! -e "$device" ]]; then
  echo "right gripper serial device not found: $device" >&2
  exit 1
fi

exec "$python" "$server" \
  --server_ip "$server_ip" \
  --server_set_port "$set_port" \
  --server_get_port "$get_port" \
  --hand_dev_ip "$device" \
  --hand_slave_id "$slave_id" \
  --state_read_freq "$state_read_freq"
