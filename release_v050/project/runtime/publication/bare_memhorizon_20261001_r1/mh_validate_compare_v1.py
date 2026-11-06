"""PREREG_MEMHORIZON_CLOSEDLOOP_ZH.md implementation check: in-loop memory policy (validation capture, bare trajectory) vs the
offline replay (mh_replay_v4 on the deployed-run inflow of the same episodes).  Per decision: map sha256 / step / size /
protected-set size (before this decision's update) must be identical.  Usage: <validation package> <policy> <replay dir>"""
import glob, json, os, sys
from pathlib import Path
import numpy as np
pkg, pol, rdir = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
rep = {}
for f in rdir.glob('shard_*.jsonl'):
    for l in open(f):
        if l.endswith('\n'):
            x = json.loads(l)
            if x.get('policy') == pol:
                rep['%s:%d' % (x['identity'], x['decision'])] = x
rows = []; ok = 0
for f in sorted(glob.glob(str(pkg / 'runs/*/clouds/inflow_*.npz'))):
    ident, dec = os.path.basename(f)[len('inflow_'):-4].rsplit('_', 1); k = '%s:%d' % (ident, int(dec)); z = np.load(f); r = rep.get(k)
    if r is None:
        rows.append((k[:16], 'no replay row')); continue
    m = dict(sha=str(z['map_sha256']) == r['map_sha'], step=int(z['map_step']) == r['map_step'], size=int(z['map_count']) == r['n_map'],
             protected=int(z['protected_count']) == r['n_protected_before'])
    ok += all(m.values()); rows.append((k[:16] + '..' + k[-3:], m, int(z['protected_count']), r['n_protected_before']))
for r in rows: print(r)
print('decisions identical: %d / %d' % (ok, len(rows)))
