"""Compare a trial route capture of one episode with the frozen route run.  Read-only.  Runs inside sbx.sh.
usage: cmp_capture.py TRIAL_RUN FROZEN_RUN IDENTITY OUT_JSON"""
import collections, glob, hashlib, json, os, re, sys
from pathlib import Path
import numpy as np

tr, fr, ident, outj = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
W = os.environ['W']; O = os.environ['HOME'] + '/_orig'


def rows(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def walk(a, b, p=''):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                yield p + '.' + k, a.get(k, '<absent>'), b.get(k, '<absent>')
            else:
                yield from walk(a[k], b[k], p + '.' + k)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            yield p + '.len', len(a), len(b)
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                yield from walk(x, y, f'{p}[{i}]')
    elif a != b:
        yield p, a, b


def rec(run):
    for f in sorted(glob.glob(str(run / 'rollout/records_*.jsonl'))):
        for r in rows(f):
            if r.get('identity_sha256') == ident and r.get('status') == 'complete':
                return r


res = {}
t, f = rec(tr), rec(fr)
cj = json.loads((tr / 'completion.json').read_text())
res['completion'] = {k: cj.get(k) for k in ('exit_code', 'missing_indices', 'label_exit', 'gt_exit', 'validated', 'validation', 'validation_error')}
keys = ['steps', 'decision_count', 'stop_called', 'success', 'spl', 'final_dtg_m', 'collisions', 'object_category', 'scene_id']
res['record_scalars'] = {k: [t.get(k), f.get(k)] for k in keys}
res['record_scalars_equal'] = all(t.get(k) == f.get(k) for k in keys)
res['decision_steps'] = [[x['step'] for x in t['decision_trace']], [x['step'] for x in f['decision_trace']]]
c = collections.Counter(); mx = {}; ex = {}
tn, fn = str(tr), str(fr).replace(O, W)
for p, x, y in walk(t, f):
    g = re.sub(r'\[\d+\]', '[]', p)
    if isinstance(x, str) and isinstance(y, str) and x.replace(tn, '@') == y.replace(fn, '@'):
        continue
    c[g] += 1
    if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
        mx[g] = max(mx.get(g, 0.0), abs(float(x) - float(y)))
    ex.setdefault(g, (str(x)[:70], str(y)[:70]))
res['record_diff_fields'] = {g: dict(n=c[g], max=mx.get(g), eg=ex[g]) for g, _ in c.most_common(80)}
res['record_n_diff_leaves'] = sum(c.values())
mt, mf = rows(tr / f'observed_frames_manifest/{ident}.jsonl'), rows(fr / f'observed_frames_manifest/{ident}.jsonl')
res['frames'] = [len(mt), len(mf)]
res['frame_fields'] = sorted(mt[0])
res['frame_rows_equal_all_fields_but_paths'] = 0
fdiff = collections.Counter()
for a, b in zip(mt, mf):
    d = [(p, x, y) for p, x, y in walk(a, b) if not (isinstance(x, str) and x.replace(tn, '@') == str(y).replace(fn, '@'))]
    res['frame_rows_equal_all_fields_but_paths'] += not d
    for p, _, _ in d:
        fdiff[re.sub(r'\[\d+\]', '[]', p)] += 1
res['frame_field_diffs'] = dict(fdiff.most_common(20))
pt = {r['pair']['decision_index']: r for r in rows(tr / 'rollout/paired_evaluation.jsonl') if r['pair']['episode_identity_sha256'] == ident}
pf = {r['pair']['decision_index']: r for r in rows(fr / 'rollout/paired_evaluation.jsonl') if r['pair']['episode_identity_sha256'] == ident}
res['pair_decisions'] = [len(pt), len(pf)]
per = []; arr = {}


def fb(p):
    return p.replace(W, O) if p else p


for d in sorted(set(pt) & set(pf)):
    a, b = pt[d]['pair'], pf[d]['pair']; sa, sb = pt[d]['support'], pf[d]['support']
    x = dict(decision=d, inflow_sha_equal=a.get('inflow_sha256') == b.get('inflow_sha256'), tx_sha_equal=a.get('inflow_tx_sha256') == b.get('inflow_tx_sha256'),
             head_cache_sha_equal=a.get('cache_sha256') == b.get('cache_sha256'), candidate_snapshot_sha_equal=a.get('candidate_snapshot_sha256') == b.get('candidate_snapshot_sha256'),
             support_sha_equal=sa.get('support_sha256') == sb.get('support_sha256'))
    for nm, kpath in (('inflow', 'inflow_path'), ('tx', 'inflow_tx_path'), ('head', 'cache_path')):
        if a.get(kpath) and b.get(kpath) and os.path.exists(a[kpath]) and os.path.exists(fb(b[kpath])):
            za, zb = np.load(a[kpath]), np.load(fb(b[kpath]))
            dif = {}
            if sorted(za.files) != sorted(zb.files):
                dif['__keys__'] = sorted(set(za.files) ^ set(zb.files))
            for k in set(za.files) & set(zb.files):
                u, v = za[k], zb[k]
                if u.shape != v.shape:
                    dif[k] = f'shape {u.shape} {v.shape}'
                elif u.dtype.kind in 'fc':
                    if not np.array_equal(u, v, equal_nan=True):
                        dif[k] = float(np.nanmax(np.abs(u.astype(np.float64) - v.astype(np.float64))))
                elif not np.array_equal(u, v):
                    dif[k] = int((u != v).sum())
            x[nm + '_array_diffs'] = dif
            for k, v in dif.items():
                if isinstance(v, float):
                    arr[nm + ':' + k] = max(arr.get(nm + ':' + k, 0.0), v)
                else:
                    arr.setdefault(nm + ':' + k, str(v))
    per.append(x)
res['per_decision'] = per; res['array_max_diffs'] = arr
lt = sorted(p.name for p in (tr / 'semantic_evaluation_v3_2').glob(f'{ident}_*.json')); lf = sorted(p.name for p in (fr / 'semantic_evaluation_v3_2').glob(f'{ident}_*.json'))
res['label_files'] = [len(lt), len(lf), lt == lf]
ld = {}
for n in sorted(set(lt) & set(lf)):
    A, B = json.loads((tr / 'semantic_evaluation_v3_2' / n).read_text()), json.loads((fr / 'semantic_evaluation_v3_2' / n).read_text())
    df = [(p, str(x)[:50], str(y)[:50]) for p, x, y in walk(A, B) if not (isinstance(x, str) and '/' in x)]
    ld[n[65:]] = dict(n_diffs=len(df), eg=df[:3], observed_target=[A.get('observed_target'), B.get('observed_target')])
res['label_cmp'] = ld
gt = sorted(p.name for p in (tr / 'gt_clouds_v2_1').glob(f'{ident}_*.npz')); gf = sorted(p.name for p in (fr / 'gt_clouds_v2_1').glob(f'{ident}_*.npz'))
res['gt_files'] = [len(gt), len(gf), gt == gf]
g = {}
for n in sorted(set(gt) & set(gf)):
    ps, qs = sha(tr / 'gt_clouds_v2_1' / n), sha(fr / 'gt_clouds_v2_1' / n)
    x = dict(sha_equal=ps == qs)
    if ps != qs:
        za, zb = np.load(tr / 'gt_clouds_v2_1' / n), np.load(fr / 'gt_clouds_v2_1' / n)
        x['array_equal'] = {k: bool(za[k].shape == zb[k].shape and np.array_equal(za[k], zb[k])) for k in za.files}
    g[n[65:]] = x
res['gt_cmp'] = g
Path(outj).write_text(json.dumps(res, indent=1, default=str))
s = {k: res[k] for k in ('completion', 'record_scalars_equal', 'record_scalars', 'decision_steps', 'record_n_diff_leaves', 'frames', 'frame_rows_equal_all_fields_but_paths', 'frame_field_diffs', 'pair_decisions', 'array_max_diffs', 'label_files', 'gt_files', 'gt_cmp')}
print(json.dumps(s, default=str))
print('record_diff_fields:', json.dumps({k: (v['n'], v['max'], v['eg']) for k, v in list(res['record_diff_fields'].items())[:25]}, default=str))
print('per_decision:')
for x in per:
    print(' ', x)
print('labels:', json.dumps(ld))
