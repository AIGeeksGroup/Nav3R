"""build-p1 probe (read-only): inflow / head / record structure of the redo capture; step-sequence check for rollbacks."""
import glob, json, os, sys
from pathlib import Path
import numpy as np

K = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_redo_train_capture_20261007_r1')
dirs = sorted(glob.glob(str(K / 'runs/*')))
tot = dict(complete=0, inflow=0, head=0)
for d in dirs:
    recs = []
    for rf in glob.glob(d + '/rollout/records_*.jsonl'):
        for l in open(rf):
            if l.strip() and l.endswith('\n'):
                recs.append(json.loads(l))
    comp = [r for r in recs if r.get('status') == 'complete']
    nin = len(glob.glob(d + '/clouds/inflow_*.npz')); nh = len(glob.glob(d + '/clouds/head_*.npz'))
    tot['complete'] += len(comp); tot['inflow'] += nin; tot['head'] += nh
    print(os.path.basename(d), 'records', len(recs), 'complete', len(comp), 'inflow', nin, 'head', nh)
print(tot)
# record keys of one complete record
for d in dirs:
    for rf in glob.glob(d + '/rollout/records_*.jsonl'):
        for l in open(rf):
            r = json.loads(l)
            if r.get('status') == 'complete':
                print('record keys', sorted(r.keys())[:80]); break
        break
    break
# inflow detail on smoke
sm = K / 'runs/smoke_cap_g4/clouds'
f = sorted(sm.glob('inflow_*.npz'))[0]; z = np.load(f)
print('inflow keys', {k: (z[k].shape, str(z[k].dtype)) for k in z.files})
h = sorted(sm.glob('head_*.npz'))[0]; zh = np.load(h)
print('head keys', {k: (zh[k].shape, str(zh[k].dtype)) for k in zh.files})
# step sequence per episode (smoke + production) -> repeated/skip steps
bad = 0; n_ep = 0
for d in dirs:
    eps = {}
    for f in glob.glob(d + '/clouds/inflow_*.npz'):
        ident, dec = os.path.basename(f)[len('inflow_'):-4].rsplit('_', 1); eps.setdefault(ident, {})[int(dec)] = f
    for ident, dd in eps.items():
        n_ep += 1; prev = None; rep = []; dec_steps = []
        for dec in sorted(dd):
            z = np.load(dd[dec]); s = z['update_steps'].tolist(); ms = int(z['map_step'])
            for x in s:
                if prev is not None and x != prev + 1: rep.append((dec, prev, x))
                prev = x
            if prev is not None and ms != prev + 1: rep.append(('decision', dec, prev, ms))
            dec_steps.append((dec, len(s), ms, int(z['map_count'])))
        if rep:
            bad += 1; print('STEP-ANOMALY', os.path.basename(d), ident[:12], rep[:6])
print('episodes', n_ep, 'with step anomalies', bad)
