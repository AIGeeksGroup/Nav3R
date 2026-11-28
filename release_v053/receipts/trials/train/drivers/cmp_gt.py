"""compare a one-scene GT export + labels run with the frozen GT clouds and labels."""
import glob, json, os, sys
import numpy as np
t, X = sys.argv[1:3]
fz = X + '/gt_clouds/train'
files = sorted(glob.glob(t + '/gt_clouds/*_[0-9][0-9][0-9][0-9].npz'))
print('trial GT clouds', len(files))
n_same = 0; rows = []
for f in files:
    g = fz + '/' + os.path.basename(f)
    if not os.path.exists(g): rows.append((os.path.basename(f)[:20], 'NO FROZEN FILE')); continue
    a, b = np.load(f), np.load(g)
    eq = {k: bool(a[k].shape == b[k].shape and np.array_equal(a[k], b[k])) for k in b.files}
    n_same += all(eq.values())
    if not all(eq.values()): rows.append((os.path.basename(f)[:14], eq, a['xyz_rel_fp16'].shape, b['xyz_rel_fp16'].shape))
print('bit-identical clouds', n_same, 'of', len(files)); print(rows[:6])
lab = {}
for p in glob.glob(X + '/out/*/labels_*.jsonl'):
    for l in open(p):
        if l.strip():
            r = json.loads(l); lab[(r['identity'], r['decision_index'])] = r
mine = [json.loads(l) for p in glob.glob(t + '/out_shard/labels_*.jsonl') for l in open(p) if l.strip()]
same = sum(lab.get((r['identity'], r['decision_index'])) == r for r in mine)
print('label rows', len(mine), 'identical to frozen', same)
if mine and same < len(mine):
    r = next(r for r in mine if lab.get((r['identity'], r['decision_index'])) != r); y = lab.get((r['identity'], r['decision_index'])) or {}
    print('first differing fields', [k for k in r if r[k] != y.get(k)][:12])
for q in sorted(glob.glob(t + '/gt_clouds/replay_audit_*.jsonl') + glob.glob(t + '/out_shard/replay_audit_*.jsonl')):
    print(os.path.relpath(q, t), 'rows', sum(1 for _ in open(q)))
