"""Launch the two predeclared evaluations only after 100-step integrity passes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import datetime

base=Path(__file__).resolve().parent
assert json.loads((base/'formal_r1/training_integrity_audit.json').read_text())['passed']
assert json.loads((base/'evaluator_data_preflight.json').read_text())['passed']
weights=base/'formal_r1/model.safetensors'
assert weights.is_file()
plan=[('hm3d_eval_r1','run_historical_eval.py',7),('external_eval_r1','run_historical_external_eval.py',6)]
assert all(not (base/name).exists() and not (base/(name+'_launch.json')).exists() for name,_,_ in plan)
for name,script,gpu in plan:
    cmd=[sys.executable,'-u',str(base/script),'--weights',str(weights),'--output-name',name,'--gpu',str(gpu)]
    with (base/(name+'_launcher.log')).open('x') as log:
        p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=base)
    receipt={'pid':p.pid,'argv':cmd,'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    (base/(name+'_launch.json')).write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt),flush=True)
