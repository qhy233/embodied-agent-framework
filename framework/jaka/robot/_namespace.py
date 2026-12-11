from pathlib import Path
from typing import List


def legacy_subpackage_path(current_file: str, legacy_name: str) -> List[str]:
    package_dir = Path(current_file).resolve().parent
    repo_root = package_dir.parent.parent
    legacy_dir = repo_root / "voice" / legacy_name
    return [str(package_dir), str(legacy_dir)]
