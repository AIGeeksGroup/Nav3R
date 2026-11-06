import json, sys, subprocess, re
from pathlib import Path
import torch
P = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
ta = torch.load(P / 'bare_und_improve_20261001_r1/runs/ta_heads_v1.pt', weights_only=False)['rows']
labels = {}
for f in (P / 'bare_train_semantic_labels_20260920_r1/out').glob('*/labels_*.jsonl'):
    for l in open(f):
        x = json.loads(l); labels['%s:%d' % (x['identity'], int(x['decision_index']))] = x
order = [k for k in ta if labels[k].get('observed_so_far')]
cur = sys.argv[1]; ident, d = cur.rsplit('_', 1); key = '%s:%d' % (ident, int(d))
print('train position', order.index(key) if key in order else None, 'of', len(order))
