"""Read-only: mean executed steps of E1 and Nav3R (E1+P1) on the 1000 paired validation episodes (first complete record per
identity, same loaders as the ablation analysis).  Usage: check_steps_v1.py"""
import glob, json

PUB = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication'
ARMS = {'E1': [PUB + '/bare_redo_closedloop_20261007_r1/runs/E1_chunk*', PUB + '/bare_redo_closedloop_c1000_E1_20261011_r1/runs/E1_chunk*'],
        'NAV3R': [PUB + '/bare_redo_closedloop_e1p1_20261008_r1/runs/e1p1_chunk*', PUB + '/bare_redo_closedloop_c1000_e1p1_20261011_r1/runs/e1p1_chunk*']}
out = {}
for arm, globs in ARMS.items():
    rec = {}
    for g in globs:
        for f in sorted(glob.glob(g + '/rollout/records_*.jsonl')):
            for l in open(f):
                if not (l.strip() and l.endswith('\n')): continue
                r = json.loads(l)
                if r.get('status') != 'complete' or r['identity_sha256'] in rec: continue
                rec[r['identity_sha256']] = int(r['steps'])
    out[arm] = rec
ids = sorted(set(out['E1']) & set(out['NAV3R']))
print('paired', len(ids), {a: round(sum(out[a][i] for i in ids) / len(ids), 1) for a in out})
