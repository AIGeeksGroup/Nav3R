"""Collect public code/version/receipt metadata only; never collect credentials."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import argparse
import run_historical_binary as setup

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

parser=argparse.ArgumentParser()
parser.add_argument('--output-name',default='final_code_environment_manifest.json')
args=parser.parse_args()
assert Path(args.output_name).name==args.output_name
target=setup.BASE/args.output_name
assert not target.exists()
files=[]
for root in [setup.BASE,setup.CODE]:
    iterator=root.glob('*') if root==setup.BASE else root.rglob('*')
    for p in iterator:
        if p.is_file() and p.suffix in {'.py','.yaml','.yml','.json','.md','.txt','.sh'} and '__pycache__' not in p.parts:
            files.append({'path':str(p.relative_to(setup.BASE)),'bytes':p.stat().st_size,'sha256':sha(p)})
versions={}
for d in importlib.metadata.distributions():
    name=d.metadata.get('Name')
    if name and name not in versions:versions[name]=d.version
result={'python_executable':sys.executable,'python_version':sys.version,'versions':versions,'files':files,
        'source_snapshot':str(setup.CODE),'datasets_or_weights_in_local_delivery':False}
target.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'manifest':str(target),'files':len(files),'packages':len(versions)},indent=2))
