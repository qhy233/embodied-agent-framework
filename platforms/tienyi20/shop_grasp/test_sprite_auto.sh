#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "$(readlink -f "$0")")"
exec ./test_fanta.sh --product-id 2 --stage all --execute --no-confirm
