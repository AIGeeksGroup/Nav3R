"""Compare a trial replay/scoring against the frozen records.  Read-only.  Runs inside sbx.sh.
usage: cmp_und.py --label L --trial-dep FILE --trial-scores FILE --frozen-dep FILE --frozen-scores FILE [--ids a,b] [--out JSON]
Trial paths are read from the restored tree; frozen paths from $HOME/_orig/... (original project, read-only)."""
import argparse, hashlib, json, math, os, sys
from pathlib import Path
import numpy as np


def rows(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def walk(a, b, path=''):
    """yield (path, a, b) for every leaf; numbers compared numerically, the rest exactly."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                yield (f'{path}.{k}', a.get(k, '<absent>'), b.get(k, '<absent>'))
            else:
                yield from walk(a[k], b[k], f'{path}.{k}')
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            yield (f'{path}.len', len(a), len(b))
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                yield from walk(x, y, f'{path}[{i}]')
    else:
        if a != b:
            yield (path, a, b)


def num_diff(a, b):
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return None
    return abs(float(a) - float(b))


SKIP_DEP = ('cluster_path',)
SKIP_SC = ('point_sets_path', 'point_sets_sha256')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--label', required=True); ap.add_argument('--trial-dep', required=True); ap.add_argument('--trial-scores', default='')
    ap.add_argument('--frozen-dep', required=True); ap.add_argument('--frozen-scores', default=''); ap.add_argument('--ids', default=''); ap.add_argument('--out', default='')
    a = ap.parse_args()
    td = {(r['identity'], r['decision']): r for r in rows(a.trial_dep)}
    ids = set(a.ids.split(',')) if a.ids else {k[0] for k in td}
    fd = {(r['identity'], r['decision']): r for r in rows(a.frozen_dep) if r['identity'] in ids}
    res = dict(label=a.label, ids=sorted(ids), deployment={}, states=[])
    D = res['deployment']
    D['trial_rows'] = len(td); D['frozen_rows'] = len(fd); D['same_keys'] = set(td) == set(fd)
    D['missing_in_trial'] = [f'{k[0][:12]}:{k[1]}' for k in sorted(set(fd) - set(td))]; D['extra_in_trial'] = [f'{k[0][:12]}:{k[1]}' for k in sorted(set(td) - set(fd))]
    same = {}
    perdec = []
    field_diff = {}
    for k in sorted(set(td) & set(fd)):
        t, f = td[k], fd[k]
        d = dict(identity=k[0][:12], decision=k[1])
        for fld in ('map_sha', 'package_sha', 'point_selected', 'same_input_equal'):
            d[fld + '_equal'] = t.get(fld) == f.get(fld)
        for fld in ('native_query_locs_mtu3d', 'native_real_obj_mask', 'native_ground_logits', 'native_decision_logits'):
            d[fld + '_equal'] = t.get(fld) == f.get(fld)
        d['winner_equal'] = t.get('winner') == f.get('winner')
        d['audit_equal'] = t.get('audit') == f.get('audit')
        d['winner_trial_n'] = (t.get('winner') or {}).get('n'); d['winner_frozen_n'] = (f.get('winner') or {}).get('n')
        d['reason_trial'] = (t.get('audit') or {}).get('reason'); d['reason_frozen'] = (f.get('audit') or {}).get('reason')
        mx = 0.0; nonnum = []
        for p, x, y in walk({kk: v for kk, v in t.items() if kk not in SKIP_DEP}, {kk: v for kk, v in f.items() if kk not in SKIP_DEP}):
            nd = num_diff(x, y)
            if nd is None:
                nonnum.append((p, str(x)[:60], str(y)[:60]))
            else:
                mx = max(mx, nd)
            top = p.split('.')[1].split('[')[0]
            field_diff[top] = max(field_diff.get(top, 0.0), nd if nd is not None else float('inf'))
        d['row_max_abs_numeric_diff'] = mx; d['row_nonnumeric_diffs'] = nonnum[:6]; d['row_identical'] = (mx == 0.0 and not nonnum)
        if t.get('cluster_sha256') or f.get('cluster_sha256'):
            d['cluster_sha_equal'] = t.get('cluster_sha256') == f.get('cluster_sha256')
            d['cluster_n'] = [t.get('n_selected'), f.get('n_selected')]
            try:
                zt = np.load(t['cluster_path'].replace('\\', '/')); fp = f['cluster_path'].replace(os.environ['W'], os.environ['HOME'] + '/_orig'); zf = np.load(fp)
                d['cluster_selected_world_equal'] = bool(zt['selected_world'].shape == zf['selected_world'].shape and np.array_equal(zt['selected_world'], zf['selected_world']))
                d['cluster_selected_indices_equal'] = bool(np.array_equal(zt['selected_indices'], zf['selected_indices']))
                if zt['selected_world'].shape == zf['selected_world'].shape:
                    d['cluster_max_abs_diff'] = float(np.abs(zt['selected_world'].astype(np.float64) - zf['selected_world'].astype(np.float64)).max()) if len(zt['selected_world']) else 0.0
            except Exception as e:  # noqa: BLE001
                d['cluster_cmp_error'] = repr(e)[:200]
        perdec.append(d)
    res['deployment']['rows_identical'] = sum(x['row_identical'] for x in perdec); res['deployment']['rows_compared'] = len(perdec)
    res['deployment']['field_max_diff'] = {k: (v if math.isfinite(v) else 'nonnumeric') for k, v in field_diff.items()}
    res['deployment']['per_decision'] = perdec
    if a.trial_scores:
        ts = {(r['identity'], r['decision']): r for r in rows(a.trial_scores)}
        fs = {(r['identity'], r['decision']): r for r in rows(a.frozen_scores) if r['identity'] in ids}
        res['n_trial_states'] = len(ts); res['n_frozen_states'] = len(fs); res['same_state_keys'] = set(ts) == set(fs)
        allmx = 0.0; ident = 0
        for k in sorted(set(ts) & set(fs)):
            t, f = ts[k], fs[k]
            mx = 0.0; nonnum = []
            for p, x, y in walk({kk: v for kk, v in t.items() if kk not in SKIP_SC}, {kk: v for kk, v in f.items() if kk not in SKIP_SC}):
                nd = num_diff(x, y)
                if nd is None:
                    nonnum.append((p, str(x)[:60], str(y)[:60]))
                else:
                    mx = max(mx, nd)
            allmx = max(allmx, mx); ok = mx == 0.0 and not nonnum; ident += ok
            m = lambda r, arm, scope='category', key='overlap', rad='0.1': r['metrics'][rad][arm][scope][key]
            res['states'].append(dict(identity=k[0][:12], decision=k[1], category=t['category'], visible=[t['visible'], f['visible']], point_selected=[t['point_selected'], f['point_selected']],
                                      baseline_n=[t['baseline_point_n'], f['baseline_point_n']], point_n=[t['point_point_n'], f['point_point_n']],
                                      cat_overlap_baseline=[m(t, 'baseline'), m(f, 'baseline')], cat_overlap_point=[m(t, 'point'), m(f, 'point')],
                                      inst_overlap_point=[m(t, 'point', 'instance'), m(f, 'point', 'instance')], identical=ok, max_abs_diff=mx, nonnumeric=nonnum[:6]))
        res['states_identical'] = ident; res['states_compared'] = len(set(ts) & set(fs)); res['states_max_abs_diff'] = allmx
    s = json.dumps(res, indent=1, default=str)
    if a.out:
        Path(a.out).write_text(s)
    print(f"[{a.label}] deployment rows {res['deployment']['rows_identical']}/{res['deployment']['rows_compared']} identical; missing {D['missing_in_trial']} extra {D['extra_in_trial']}; fields differing: {res['deployment']['field_max_diff']}")
    if a.trial_scores:
        print(f"[{a.label}] states {res['states_identical']}/{res['states_compared']} identical; max abs diff {res['states_max_abs_diff']}; same keys {res['same_state_keys']}")
        for x in res['states']:
            print('  ', x['identity'], x['decision'], x['category'], 'sel', x['point_selected'], 'n', x['point_n'], 'catIoU point t/f %.6f %.6f base t/f %.6f %.6f' % (*x['cat_overlap_point'], *x['cat_overlap_baseline']), 'IDENT' if x['identical'] else ('DIFF %g %s' % (x['max_abs_diff'], x['nonnumeric'][:2])))


if __name__ == '__main__':
    main()
