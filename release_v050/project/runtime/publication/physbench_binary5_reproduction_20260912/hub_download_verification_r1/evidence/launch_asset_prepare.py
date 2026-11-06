"""Launch only the historical asset recovery, never training."""
import json
import os
from pathlib import Path
import subprocess
import sys
BASE=Path(__file__).resolve().parent
receipt=BASE/'asset_prepare_launch.json'
if receipt.exists():raise FileExistsError('Existing launch: inspect, do not duplicate')
env=dict(os.environ,HF_HUB_DISABLE_PROGRESS_BARS='1',PYTHONUNBUFFERED='1')
with (BASE/'asset_prepare.log').open('x') as log:
    child=subprocess.Popen([sys.executable,str(BASE/'prepare_historical_assets.py')],cwd=BASE,
                           env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
result={'pid':child.pid,'scope':'recover exact dataset archive and original pretrained 5-channel initializer; no training'}
receipt.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
