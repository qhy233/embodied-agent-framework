#!/usr/bin/env python3
"""Read Web status with GET and diagnose coupled leg coordinates. Never POSTs."""
import argparse
import json
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from leg_coordinates import describe, preview_raw_step


def inspect(status, motor=None, delta=.1):
    group = status['state']['groups']['leg']
    age = group.get('age_seconds')
    if not group.get('valid') or age is None or not 0 <= age <= 1:
        raise ValueError('腿部反馈无效或超过 1 秒；离线文件也只用于历史诊断')
    values = group['values_rad']
    result = describe(values)
    result['status_snapshot_age_seconds'] = age
    result['note'] = '计算符合模型范围不等于完成真机方向、稳定性或到位验收；腿部运动锁不变'
    if motor is not None:
        result['preview'] = preview_raw_step(values, motor, delta)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--status-json', type=Path, help='Use a saved API status, no network; values are historical')
    p.add_argument('--preview-id', type=int, choices=[51, 52], help='Only calculate a step; never send')
    p.add_argument('--delta-deg', type=float, default=.1)
    args = p.parse_args()
    if args.status_json:
        status = json.loads(args.status_json.read_text(encoding='utf-8'))
    else:
        request = urllib.request.Request('http://127.0.0.1:8020/api/status')
        with urllib.request.urlopen(request, timeout=5) as response:
            status = json.load(response)
    result = inspect(status, args.preview_id, args.delta_deg)
    result['input_source'] = 'historical_file' if args.status_json else 'live_status_get'
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(str(exc))
