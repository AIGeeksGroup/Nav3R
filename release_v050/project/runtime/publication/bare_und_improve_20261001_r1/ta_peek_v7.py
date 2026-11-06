import collections, json, glob
from pathlib import Path
import numpy as np
P = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
steps = collections.defaultdict(dict)
for f in (P / 'bare_train_semantic_labels_20260920_r1/out').glob('*/labels_*.jsonl'):
    for l in open(f):
        x = json.loads(l); steps[x['identity']][int(x['decision_index'])] = int(x['step'])
gaps = []
for ident, d in steps.items():
    s = [d[k] for k in sorted(d)]
    gaps += list(np.diff(s))
gaps = np.array(gaps)
print('decision gaps (steps): n %d median %.0f mean %.1f q25 %.0f q75 %.0f q90 %.0f' % (len(gaps), np.median(gaps), gaps.mean(), *np.percentile(gaps, [25, 75, 90])))
# age of map points (steps since last observed) at decisions: sample capture clouds
fs = sorted(glob.glob(str(P / 'bare_memfix_capture_train600_20260921_r1/runs/*/clouds/*.npz')))[::60][:150]
q = []
for f in fs:
    z = np.load(f); a = z['age'].astype(np.float32)
    if len(a) >= 131000: q.append(np.percentile(a, [50, 90, 99, 100]))
q = np.array(q); print('full maps: n %d; age percentiles (median over maps) p50 %.0f p90 %.0f p99 %.0f max %.0f' % (len(q), *np.median(q, 0)))
