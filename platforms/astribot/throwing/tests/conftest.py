from __future__ import annotations

import os
import sys
from pathlib import Path


# Keep `pytest` from the generated App root equivalent to `PYTHONPATH=.`.
APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))
os.environ.setdefault("ASTRIBOT_APP_MODE", "mock")
