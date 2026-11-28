import collections, json
from pathlib import Path
import torch
P = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
AN = P / 'bare_abl_noptv3_20260929_r1/runs/r1_ptv3_memfix_heldout'
rows = [json.loads(l) for l in open(AN / 'proposal_rows.jsonl')]
print('proposal rows', len(rows), collections.Counter((r['partition'], r['tau']) for r in rows))
r1 = json.load(open(AN / 'r1_proposals.json'))
print('summary args', json.dumps(r1['summary']['args'])[:800])
print('skipped', json.dumps(r1['summary']['skipped'])[:300])
d0 = r1['decision_rows'][0]
print('props example', json.dumps(d0['props'])[:600])
print('dec partitions', collections.Counter(d['partition'] for d in r1['decision_rows']))
ta = torch.load(P / 'bare_und_improve_20261001_r1/runs/ta_heads_v1.pt', weights_only=False)['rows']
k0 = next(iter(ta)); print('TA key', k0, ta[k0]['real_idx'][:5], len(ta[k0]['real_idx']))
dk = {d['key'] for d in r1['decision_rows']}
labels = {}
for f in (P / 'bare_train_semantic_labels_20260920_r1/out').glob('*/labels_*.jsonl'):
    for l in open(f):
        x = json.loads(l); labels['%s:%d' % (x['identity'], int(x['decision_index']))] = x
print('labels', len(labels))
tk = set(ta)
print('TA', len(tk), 'TA&labels', len(tk & set(labels)), 'TA&r1dec', len(tk & dk), 'r1dec-TA', len(dk - tk))
mm = sum(1 for k in tk & set(labels) if len(labels[k]['candidates']) != len(ta[k]['real_idx']))
print('candidate count mismatches', mm)
obs = collections.Counter((ta[k]['partition'], bool(labels[k].get('observed_so_far'))) for k in tk & set(labels))
print('observed by partition', obs)
# positives index space check: max positive vs n
bad = sum(1 for k in tk & set(labels) if labels[k]['positives'] and max(labels[k]['positives']) >= len(ta[k]['real_idx']))
print('positives out of range', bad)
print('real_idx contiguous', all(list(ta[k]['real_idx']) == list(range(len(ta[k]['real_idx']))) for k in list(tk)[:500]))
