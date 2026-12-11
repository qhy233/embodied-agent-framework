#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "$(readlink -f "$0")")"
exec ./test_fanta.sh --stage all --execute --no-confirm
