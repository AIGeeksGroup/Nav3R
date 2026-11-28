"""verifier v3 POST-HOC (descriptive, written after the gate result; no selection, nothing adopted): where are the PERFECT-verifier
rescues (persist 2) lost under B0 / V3G (and two secondary arms) at their NESTED cells?  Per perfect-rescuable failure episode:
rescued / impure first trigger / pure never qualifies; for the latter, counts over its decisions >= 3 that hold a pure cluster:
best cluster impure, best pure q < theta, q <= P_raw, qualifies (persistence / index).  Plus broken successes, grid net curves at
persist 2, and which rescues differ between B0 and V3G.  CPU.  Usage: --rows DIR --res DIR --out JSON
"""
import argparse, collections, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v3_common as V  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--rows', required=True); ap.add_argument('--res', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
    if Path(a.out).exists(): raise SystemExit('refusing to overwrite')
    dec, eps, cl, _ = V.load_rows(a.rows); oc = V.load_outcomes(); platt = V.load_platt(); cf = V.CF(dec, eps, cl, oc, platt)
    res = json.load(open(Path(a.res) / 'results.json')); Z = np.load(Path(a.res) / 'oof_q.npz')
    assert list(Z['key']) == [r['key'] for r in cl]
    folds = json.load(open(Path(a.res) / 'folds.json'))['fold_of_scene']; fold_ep = {i: folds[e['scene']] for i, e in eps.items()}
    ep_goal = {}
    for k, d in dec.items():
        if 'goal' in d: ep_goal.setdefault(d['identity'], d['goal'])
    by_key = collections.defaultdict(list)
    for j, r in enumerate(cl): by_key[r['key']].append(j)
    perf = Z['y30'].astype(float); Tp = cf.table(perf); prs = [i for i in cf.covered if Tp[(0.95, 2)]['rows'][i][2]]
    out = dict(note='POST-HOC descriptive', n_perfect_rescuable_p2=len(prs), arms={})
    rsets = {}
    for arm in ('B0', 'V3G', 'V3G_noF', 'V3E'):
        q = Z[arm]; best = cf.best(q); cells = {int(k): tuple(v) for k, v in res['arms'][arm]['episode']['nested_cells'].items()}
        C = collections.Counter(); bycat = collections.defaultdict(collections.Counter); reasons = collections.Counter(); first_i = []
        for i in prs:
            th, ps = cells[fold_ep[i]]; f, _ = cf.episode(i, q, best, th, ps)
            if f is not None and f['ok']: cls = 'rescued'; first_i.append(f['i'])
            elif f is not None: cls = 'impure_first_trigger'
            else:
                cls = 'pure_never_qualifies'
                for j in range(V.MIN_IDX - 1, cf.n[i]):
                    ks = cf.by_ep[i][j]; c = best.get(ks)
                    if c is None or not any(cf.ok[x] for x in by_key[ks]): continue
                    if not cf.ok[c]: reasons['best_cluster_impure'] += 1
                    elif q[c] < th: reasons['best_pure_q_lt_theta'] += 1
                    elif q[c] <= cf.prw[ks]: reasons['q_le_p_raw'] += 1
                    else: reasons['qualifies_persistence_or_index'] += 1
            C[cls] += 1; bycat[ep_goal[i]][cls] += 1
        rs = set(); brk = []
        for i in cf.covered:
            f, _ = cf.episode(i, q, best, *cells[fold_ep[i]]) if cells[fold_ep[i]][0] != 'NONE' else (None, None)
            if f is None: continue
            if f['ok'] and not cf.succ[i]: rs.add(i)
            if cf.succ[i] and not f['ok'] and f['i'] < f['n'] - 1: brk.append(ep_goal[i])
        rsets[arm] = rs
        out['arms'][arm] = dict(perfect_rescuable=dict(C), by_category={k: dict(v) for k, v in sorted(bycat.items())}, never_qualify_decision_reasons=dict(reasons),
                                rescued_outside_perfect_set=len(rs - set(prs)), broken_by_category=dict(collections.Counter(brk)), median_rescue_index=(float(np.median(first_i)) if first_i else None),
                                grid_net_persist2={str(t): res['arms'][arm]['episode']['grid_all'][f'{t}|2']['net'] for t in V.THETAS})
    out['rescued_B0_only'] = sorted(ep_goal[i] for i in rsets['B0'] - rsets['V3G']); out['rescued_V3G_only'] = sorted(ep_goal[i] for i in rsets['V3G'] - rsets['B0'])
    out['rescued_both'] = len(rsets['B0'] & rsets['V3G'])
    json.dump(out, open(a.out, 'w'), indent=1); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
