"""Start one declared stage; preserve outputs and persist launch arguments."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import datetime

base=Path(__file__).resolve().parent
ap=argparse.ArgumentParser()
ap.add_argument('--stage',choices=['smoke','formal'],required=True)
ap.add_argument('--output-name',required=True)
ap.add_argument('--gpu',type=int,choices=[4,5,6,7],required=True)
a=ap.parse_args()
assert Path(a.output_name).name==a.output_name
receipt=base/(a.output_name+'_launch.json')
assert not receipt.exists() and not (base/a.output_name).exists()
cmd=[sys.executable,'-u',str(base/'run_historical_binary.py'),'--stage',a.stage,'--output-name',a.output_name,'--gpu',str(a.gpu)]
with (base/(a.output_name+'_launcher.log')).open('x') as log:
    p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=base)
r={'pid':p.pid,'argv':cmd,'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
receipt.write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(r,indent=2))
