#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "$(readlink -f "$0")")"
exec ./test_chips_stage.sh all
