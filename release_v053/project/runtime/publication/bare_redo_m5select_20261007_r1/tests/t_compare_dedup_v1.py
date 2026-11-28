"""build-m5 TEST: compare two replay dirs of the same episodes (dedup on vs --no-dedup).  Maps / PTv3 input sizes must be
identical; proposals may differ only by the PTv3 encoder's own non-determinism.  Usage: t_compare_dedup_v1.py A B OUT"""
import collections, json, sys
from pathlib import Path


def load(d):
    rows = {}
    for f in sorted(Path(d).glob('shard_*.jsonl')):
        for l in open(f):
            x = json.loads(l)
            if 'policy' in x:
                rows[(x['policy'], x['identity'], x['decision'])] = x
    return rows


a, b = load(sys.argv[1]), load(sys.argv[2]); keys = sorted(set(a) & set(b)); st = collections.Counter(); dq = []; dp = []
for k in keys:
    x, y = a[k], b[k]
    st['rows'] += 1
    st['n_map_equal'] += int(x['n_map'] == y['n_map']); st['n_ptv3_equal'] += int(x.get('n_ptv3') == y.get('n_ptv3'))
    st['same_n_props'] += int(len(x.get('props') or []) == len(y.get('props') or []))
    st['reused_in_A'] += int('encode_reused_from' in x)
    for u, v in zip(x.get('props') or [], y.get('props') or []):
        dq.append(abs(u['q'] - v['q'])); dp.append(abs((u['purity'] or 0) - (v['purity'] or 0)))
res = dict(counts=dict(st), only_A=len(set(a) - set(b)), only_B=len(set(b) - set(a)), max_abs_dq=max(dq) if dq else None,
           mean_abs_dq=(sum(dq) / len(dq)) if dq else None, max_abs_dpurity=max(dp) if dp else None)
json.dump(res, open(sys.argv[3], 'w'), indent=1); print(json.dumps(res, indent=1))
