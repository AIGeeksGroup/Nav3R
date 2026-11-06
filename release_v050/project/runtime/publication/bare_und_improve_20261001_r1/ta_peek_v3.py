import collections, json
from pathlib import Path
import torch
P = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
AN = P / 'bare_abl_noptv3_20260929_r1/runs/r1_ptv3_memfix_heldout'
dec = json.load(open(AN / 'r1_proposals.json'))['decision_rows']
ta = torch.load(P / 'bare_und_improve_20261001_r1/runs/ta_heads_v1.pt', weights_only=False)['rows']
miss = [d for d in dec if d['key'] not in ta]
print('missing', len(miss), collections.Counter(d['n_real_candidates'] for d in miss).most_common(8), collections.Counter(d['partition'] for d in miss))
print('present n_real==0', sum(1 for d in dec if d['key'] in ta and d['n_real_candidates'] == 0))
print('bare_is_object of missing', collections.Counter(d['bare_is_object'] for d in miss))
