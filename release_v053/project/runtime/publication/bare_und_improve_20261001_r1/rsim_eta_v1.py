import json, sys
from pathlib import Path
P = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
dec = json.load(open(P / 'bare_abl_noptv3_20260929_r1/runs/r1_ptv3_memfix_heldout/r1_proposals.json'))['decision_rows']
ids = sorted({d['identity'] for d in dec}); cur = sys.argv[1]
print('episode position', ids.index(cur) if cur in ids else None, 'of', len(ids))
