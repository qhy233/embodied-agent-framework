#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "$(readlink -f "$0")")"
while IFS= read -r setup; do
    source "$setup"
done < <(python3 -c 'import json; print("\n".join(json.load(open("config.json"))["ros_setup"]))')
python_bin=$(python3 -c 'import json; print(json.load(open("config.json"))["python"])')
perception_root=$(python3 -c 'import json; print(json.load(open("config.json"))["perception_root"])')
export PYTHONPATH="$perception_root:$(pwd)/..${PYTHONPATH:+:$PYTHONPATH}"
exec "$python_bin" -B -m shop_grasp.fanta_test "$@"
