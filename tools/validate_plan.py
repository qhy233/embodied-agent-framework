"""Use the actual JAKA plan validator offline; never execute a robot action."""
from pathlib import Path
import argparse
import importlib.util
import json
import sys

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', nargs='?', type=Path, default=ROOT/'examples/pick_plan.json')
    args = parser.parse_args()
    path = ROOT/'framework/jaka/voice/agents/task_plan/schema.py'
    spec = importlib.util.spec_from_file_location('offline_plan_schema', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    try:
        plan = module.validate_plan(json.loads(args.plan.read_text(encoding='utf-8')))
    except (module.PlanValidationError, ValueError) as e:
        print(f'INVALID: {e}')
        return 1
    print(f'VALID: {plan.plan_id}, {len(plan.subtasks)} subtask(s)')
    print('Plan validation only. No model call or hardware execution.')
    return 0

if __name__ == '__main__':
    sys.exit(main())
