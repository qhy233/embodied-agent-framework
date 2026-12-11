#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "$(readlink -f "$0")")"
stage="${1:-}"
product_id=$(python3 -c 'import json; print(json.load(open("chips_test.json"))["product_id"])')
case "$stage" in
    all|approach|lift|retreat)
        if [[ $# -ne 1 ]]; then
            echo '用法: ./test_chips_stage.sh all|approach|lift|retreat' >&2
            exit 2
        fi
        exec ./test_fanta.sh --product-id "$product_id" --stage "$stage" --execute --no-confirm
        ;;
    close)
        if [[ $# -gt 2 ]]; then
            echo '用法：./test_chips_stage.sh close [0..1 闭合目标，省略时读取商品配置]' >&2
            exit 2
        fi
        override=()
        if [[ -n ${2:-} ]]; then override=(--close-position "$2"); fi
        exec ./test_fanta.sh --product-id "$product_id" "${override[@]}" --stage close --execute --no-confirm
        ;;
    *)
        echo '用法: ./test_chips_stage.sh all|approach|lift|retreat，或 close 0.xx' >&2
        exit 2
        ;;
esac
