"""Read-only repository checks. Does not import application code or open devices."""
from pathlib import Path
import ast
import json
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
SKIP = {'.git', '__pycache__', '.pytest_cache', '.venv', 'node_modules'}
ENTRIES = [
    'framework/jaka/main_hand.py',
    'framework/jaka/voice/control/skill_contracts.py',
    'platforms/tienyi25/scenarios/shop/shop_task_18.py',
    'platforms/tienyi25/console/tienyi2_pro_web.py',
    'platforms/tienyi20/console/server.py',
    'platforms/tienyi20/shop_grasp/geometry.py',
    'platforms/xarm6/shop/xarm_grasp/__main__.py',
    'platforms/astribot/throwing/src/throw_core.py',
    'platforms/cyberdog2/stage/run_all_stages.py',
]

def main():
    problems = []
    py_count = 0
    for p in ROOT.rglob('*'):
        if not p.is_file() or set(p.relative_to(ROOT).parts) & SKIP:
            continue
        rel = p.relative_to(ROOT).as_posix()
        if p.name.startswith('.env') and p.name != '.env.example':
            problems.append((rel, 'private environment file'))
        if p.suffix.lower() in {'.pem', '.key', '.so', '.dll', '.whl', '.pt', '.onnx'}:
            problems.append((rel, 'excluded runtime asset'))
        if p.suffix == '.py':
            py_count += 1
            try:
                ast.parse(p.read_text(encoding='utf-8-sig'), filename=rel)
            except (SyntaxError, UnicodeError) as e:
                problems.append((rel, str(e)))
        if p.suffix == '.json':
            try:
                json.loads(p.read_text(encoding='utf-8-sig'))
            except (ValueError, UnicodeError) as e:
                problems.append((rel, str(e)))
        if p.suffix in {'.py','.json','.yaml','.yml','.sh','.js','.ts','.tsx','.toml'}:
            text = p.read_text(encoding='utf-8-sig')
            patterns = [r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----',
                        r'\bgh[pousr]_[A-Za-z0-9_]{25,}\b',
                        r'\bgithub_pat_[A-Za-z0-9_]{25,}\b',
                        r'\bsk-[A-Za-z0-9_-]{24,}\b']
            if any(re.search(pattern,text) for pattern in patterns):
                problems.append((rel, 'possible credential; value suppressed'))
    for entry in ENTRIES:
        if not (ROOT/entry).is_file():
            problems.append((entry,'missing entry point'))
    print(f'Parsed {py_count} Python files; checked {len(ENTRIES)} entry points.')
    for path, reason in problems:
        print(f'ERROR {path}: {reason}')
    if not problems:
        print('PASS: source/package checks. No hardware execution performed.')
    return bool(problems)

if __name__ == '__main__':
    sys.exit(main())
