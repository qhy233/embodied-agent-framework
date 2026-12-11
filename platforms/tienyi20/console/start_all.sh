#!/usr/bin/env bash
# Compatibility entry; no parameters are required.
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")"
exec bash run.sh "$@"
