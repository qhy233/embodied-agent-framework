#!/usr/bin/env bash
# This stops only services tracked by the new manager, not vendor services.
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")"
python3 scripts/service_manager.py stop --role robot
python3 - <<'PY'
import json
from pathlib import Path
import shlex
import subprocess
from scripts.start_console import orin_ssh

config = json.loads(Path('startup.json').read_text(encoding='utf-8'))
command = 'python3 ' + shlex.quote(config['orin_tools_dir'] + '/service_manager.py') + ' stop --role orin'
subprocess.run(orin_ssh(config) + [command], check=True)
PY
echo 'Vendor teleoperation is not restarted automatically. Follow HANDOFF.md.'
