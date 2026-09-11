"""Stop only the newly added shard7 process tree after repeated exit134."""
import json
import os
from pathlib import Path
import signal
import time
from run_cpl_remainder701_parallel_r19 import identity, OUT, stamp

root=3029474
proc=identity(root)
assert proc and 'run_cpl_remainder701_parallel_r19.py shard7' in proc['cmd']
assert Path(f'/proc/{root}').stat().st_uid==os.getuid()
nodes=[]
def freeze(pid):
    q=identity(pid)
    if not q or q['state']=='Z':return
    assert Path(f'/proc/{pid}').stat().st_uid==os.getuid()
    os.kill(pid,signal.SIGSTOP)
    nodes.append(q)
    children=Path(f'/proc/{pid}/task/{pid}/children').read_text().split()
    for child in children:freeze(int(child))
freeze(root)
report={'timestamp':stamp(),'reason':'Repeated exit134 after enabling concurrent Habitat renderers on GPU7',
        'only_stopped_subtree':nodes,'original_shard5_not_signalled':True}
path=OUT/'r19_shard7_containment.json'
with path.open('x') as f:json.dump(report,f,indent=2)
for q in reversed(nodes):
    try:
        os.kill(q['pid'],signal.SIGTERM)
        os.kill(q['pid'],signal.SIGCONT)
    except ProcessLookupError:pass
time.sleep(2)
report['remaining_live']=[q['pid'] for q in nodes if (identity(q['pid']) or {}).get('state') not in [None,'Z']]
path.write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
