"""Keep reports outside the replaceable deployed application directory."""
import os
from pathlib import Path

def report_path(name):
    root=Path('/astribot_data/app_data/com.astribot.app.touhu_throw') if os.getenv('TOUHU_RUNTIME')=='embedded' else Path(__file__).resolve().parents[2]/'docs'
    root.mkdir(parents=True,exist_ok=True)
    return root/name
