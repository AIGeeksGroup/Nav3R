"""Per-category SR@0.10 for MTU3D / Raw RGB-D / Nav3R on the 1000 val episodes (read-only), with scene-cluster bootstrap CIs
of Nav3R - MTU3D per category (10,000 draws, seed 20261007, episode weighting within resampled scenes)."""
import collections, glob, json, os, sys
import numpy as np

PUB = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication'
ARMS = {'E1': [PUB + '/bare_redo_closedloop_20261007_r1/runs/E1_chunk*', PUB + '/bare_redo_closedloop_c1000_E1_20261011_r1/runs/E1_chunk*'],
        'RAW': [PUB + '/bare_paper_ablations_20261012_r2/runs/abl_raw_chunk*'],
        'NAV3R': [PUB + '/bare_redo_closedloop_e1p1_20261008_r1/runs/e1p1_chunk*', PUB + '/bare_redo_closedloop_c1000_e1p1_20261011_r1/runs/e1p1_chunk*']}
sel = {e['identity_sha256'] for e in json.load(open(PUB + '/bare_redo_closedloop_e1p1_20261008_r1/selection1000.json'))['episodes']}


def load(globs):
    out = {}
    for g in globs:
        for f in sorted(glob.glob(g + '/rollout/records_*.jsonl')):
            for l in open(f):
                if not (l.strip() and l.endswith('\n')): continue
                r = json.loads(l); i = r['identity_sha256']
                if r.get('status') != 'complete' or i in out or i not in sel: continue
                d = float(r['final_dtg_m']); out[i] = (r['scene_id'], r['object_category'], float(bool(r.get('stop_called')) and d < 0.10))
    return out


A = {k: load(v) for k, v in ARMS.items()}
assert all(len(v) == 1000 for v in A.values())
rng = np.random.default_rng(20261007)
res = {}
for cat in sorted({v[1] for v in A['E1'].values()}):
    ids = [i for i, v in A['E1'].items() if v[1] == cat]
    row = {k: 100 * float(np.mean([A[k][i][2] for i in ids])) for k in A}
    by = collections.defaultdict(list)
    for i in ids: by[A['E1'][i][0]].append(A['NAV3R'][i][2] - A['E1'][i][2])
    keys = sorted(by); arrs = [np.asarray(by[k]) for k in keys]; bs = np.empty(10000)
    for b in range(10000): bs[b] = np.concatenate([arrs[j] for j in rng.integers(0, len(keys), len(keys))]).mean()
    row.update(n=len(ids), scenes=len(keys), diff=100 * float(np.mean([A['NAV3R'][i][2] - A['E1'][i][2] for i in ids])),
               ci=[100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))])
    res[cat] = row
    print('%-11s n=%3d scenes=%2d MTU3D %.1f RAW %.1f NAV3R %.1f diff %+.1f [%+.1f,%+.1f]' % (cat, row['n'], row['scenes'], row['E1'], row['RAW'], row['NAV3R'], row['diff'], *row['ci']))
json.dump(res, open(sys.argv[1], 'w'), indent=1)
