"""EXT360 fixed-trajectory understanding ablations: analysis (prereg und_abl_prereg_20261019 s.3 / s.5).  CPU only, read-only on
every input, writes only into --out (inside this package, must not exist).

Metric, aggregation and resampling are the published ones, unchanged:
  * per-state metrics from score_actual.py state_scores.jsonl (radius 0.05 / 0.1 / 0.15, scope category / instance;
    overlap, success25, success50, precision, recall), visible states only;
  * ratio estimator over scenes (scenes = sorted scenes of ALL states, totals of visible states), scene-cluster bootstrap
    np.random.default_rng(42).multinomial(36, 1/36, 10000) = score_actual.py l.47-56 / report_ext360_v1.fix_stat;
  * scene sign-flip test: report_ext360_v1.signflip (200000 flips, seed 20261007, two-sided on the scene sums of the per-state
    paired differences), Holm as report_ext360_v1.holm.
Contrasts per arm X (state-aligned to the published panel, 2040 states / 1334 visible):
  * PRIMARY  Nav3R - X  on category overlap @0.10, Nav3R = the published scores_actual_r2 point arm;
  * X - MTU3D (MTU3D = published baseline; every arm's own baseline is asserted identical state by state);
  * nav3r_repro - published Nav3R (reproducibility; not a hypothesis);
  * WS = mean of the three donors' per-state metric values;
  * Holm over the 7 primaries RAW, WS mean, COORD, NOGATE, PTV3Z, FSHUF, EVERY (sign-flip p of Nav3R - X);
  * secondaries: category precision / recall @0.1, instance overlap @0.1, category overlap @0.05 / @0.15, success25/50;
    point_selected counts (states / visible states / episodes).
--self-test: reproduces the published primary (+2.66 [+1.88, +3.49]) from the published state scores exactly (== summary.json,
1e-12) and the published sign-flip p (report_ext360.json), plus the identity contrast Nav3R - Nav3R = 0."""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent
PUB = H.parent
PUBLISHED = PUB / 'bare_understanding_actual_clusters_ext360_20261011_r1/scores_actual_r2'
PUBLISHED_PRIMARY = dict(difference=0.026621755473033193, ci95=[0.01878867196593829, 0.03493332289347929], signflip_p=0.0,
                         baseline=0.312468581001352, point=0.3390903364743852, n_states=1334)  # reports/ext_samples_20261012/report_ext360.json fixed_state.primary
FLIP_N, SEED = 200000, 20261007
FUNCS = {'overlap': lambda d: d['overlap'], 'success25': lambda d: float(d['overlap'] > .25), 'success50': lambda d: float(d['overlap'] > .5),
         'precision': lambda d: d['precision'], 'recall': lambda d: d['recall']}
ARMS = ('nav3r_repro', 'raw', 'ws1', 'ws2', 'ws3', 'coord', 'nogate', 'ptv3z', 'fshuf', 'every')
PRIMARY = ('raw', 'ws', 'coord', 'nogate', 'ptv3z', 'fshuf', 'every')
SECONDARY = [('category', 'precision', '0.1'), ('category', 'recall', '0.1'), ('instance', 'overlap', '0.1'), ('category', 'overlap', '0.05'),
             ('category', 'overlap', '0.15'), ('category', 'success25', '0.1'), ('category', 'success50', '0.1')]


def signflip(diff, scenes, n=FLIP_N, seed=SEED):
    """VERBATIM reports/ext_samples_20261012/report_ext360_v1.py signflip."""
    by = collections.defaultdict(float)
    for d, s in zip(diff, scenes): by[s] += d
    sums = np.asarray(list(by.values())); obs = abs(sums.sum()); rng = np.random.default_rng(seed); hits = 0; done = 0
    while done < n:
        m = min(20000, n - done); hits += int((np.abs(rng.choice([-1.0, 1.0], size=(m, len(sums))) @ sums) >= obs - 1e-12).sum()); done += m
    return hits / n


def holm(ps):
    """VERBATIM report_ext360_v1.py holm."""
    order = sorted(range(len(ps)), key=lambda k: ps[k]); m = len(ps); adj = [0.0] * m; run = 0.0
    for r, k in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[k])); adj[k] = run
    return adj


def load(d):
    rows = [json.loads(l) for l in open(Path(d) / 'state_scores.jsonl') if l.strip()]
    by = {(r['identity'], r['decision']): r for r in rows}
    assert len(by) == len(rows), ('duplicate states', d)
    return by


def value(r, arm_key, scope, name, radius):
    return FUNCS[name](r['metrics'][radius][arm_key][scope])


def contrast(keys, rows, scenes_all, a_vals, b_vals, flip=True):
    """difference A - B with the published ratio estimator / bootstrap over the visible states of `keys` (order = panel)."""
    vis = [k for k in keys if rows[k]['visible']]
    scenes = scenes_all
    counts = np.array([sum(rows[k]['scene'] == s for k in vis) for s in scenes])
    w = np.random.default_rng(42).multinomial(len(scenes), np.ones(len(scenes)) / len(scenes), size=10000)
    a = np.array([a_vals[k] for k in vis], np.float64); b = np.array([b_vals[k] for k in vis], np.float64); sc = [rows[k]['scene'] for k in vis]
    totals = np.array([[sum(b[i] for i in range(len(vis)) if sc[i] == s), sum(a[i] for i in range(len(vis)) if sc[i] == s)] for s in scenes])
    v = totals.sum(0) / counts.sum(); rep = (w @ totals) / (w @ counts)[:, None]
    out = dict(n_states=len(vis), b=float(v[0]), a=float(v[1]), difference=float(v[1] - v[0]), ci95=np.quantile(rep[:, 1] - rep[:, 0], [.025, .975]).tolist(),
               scene_equal_weight=np.mean(totals[counts > 0] / counts[counts > 0, None], axis=0).tolist())
    out['signflip_p'] = signflip((a - b).tolist(), sc) if flip else None
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--published', default=str(PUBLISHED)); ap.add_argument('--arm-dir', action='append', default=[], help='ARM=DIR (default arms/<arm>_r1/scores)')
    ap.add_argument('--allow-missing', action='store_true', help='engineering only: analyse the arms that exist')
    a = ap.parse_args(); out = Path(a.out).resolve(); assert H in out.parents or out.parent == H, 'outputs only inside this package'; out.mkdir(parents=False, exist_ok=False)
    pub = load(a.published); summ = json.loads((Path(a.published) / 'summary.json').read_text())
    keys = [k for k in pub]  # state_scores order = panel order
    scenes_all = sorted({pub[k]['scene'] for k in keys}); assert len(scenes_all) == 36 and len(keys) == 2040
    nav = {k: value(pub[k], 'point', 'category', 'overlap', '0.1') for k in keys}; mtu = {k: value(pub[k], 'baseline', 'category', 'overlap', '0.1') for k in keys}
    res = dict(inputs=dict(published=a.published, arm_dirs={}), metric='category overlap @0.10 (visible states, scene ratio estimator)', published_primary=PUBLISHED_PRIMARY)
    # self-test: published primary from the state scores
    st = contrast(keys, pub, scenes_all, nav, mtu)
    ref = summ['radii']['0.1']['category']['overlap']
    ok = (abs(st['difference'] - ref['difference']) < 1e-12 and np.allclose(st['ci95'], ref['ci95'], atol=1e-12, rtol=0) and st['signflip_p'] == PUBLISHED_PRIMARY['signflip_p']
          and abs(st['difference'] - PUBLISHED_PRIMARY['difference']) < 1e-12 and st['n_states'] == PUBLISHED_PRIMARY['n_states'])
    for scope, name, radius in SECONDARY:
        s2 = contrast(keys, pub, scenes_all, {k: value(pub[k], 'point', scope, name, radius) for k in keys}, {k: value(pub[k], 'baseline', scope, name, radius) for k in keys}, flip=False)
        r2 = summ['radii'][radius][scope][name]; ok = ok and abs(s2['difference'] - r2['difference']) < 1e-12 and np.allclose(s2['ci95'], r2['ci95'], atol=1e-12, rtol=0)
    ident = contrast(keys, pub, scenes_all, nav, nav)
    ok = ok and ident['difference'] == 0.0 and ident['ci95'] == [0.0, 0.0] and ident['signflip_p'] == 1.0
    res['self_test'] = dict(passed=bool(ok), recomputed=st, summary_json=ref, identity_contrast=ident)
    assert ok, ('self-test failed', st, ref, ident)
    if a.self_test:
        (out / 'self_test.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res['self_test'], indent=1)); return
    dirs = dict(x.split('=', 1) for x in a.arm_dir)
    arms = {}
    for arm in ARMS:
        d = Path(dirs.get(arm, H / 'arms' / f'{arm}_r1' / 'scores'))
        if not (d / 'state_scores.jsonl').exists():
            assert a.allow_missing, ('missing arm scores', arm, str(d))
            continue
        rows = load(d); res['inputs']['arm_dirs'][arm] = str(d)
        assert set(rows) == set(pub), (arm, 'state set differs from the published panel')
        for k in keys:  # identical MTU3D baseline and visibility state by state
            assert rows[k]['visible'] == pub[k]['visible'] and rows[k]['scene'] == pub[k]['scene'], (arm, k)
            assert rows[k]['metrics'] and all(rows[k]['metrics'][rad]['baseline'] == pub[k]['metrics'][rad]['baseline'] for rad in ('0.05', '0.1', '0.15')), (arm, k, 'baseline differs')
        arms[arm] = rows
    if all(f'ws{i}' in arms for i in (1, 2, 3)):
        arms['ws'] = None  # virtual arm: per-state mean of the three donors

    def arm_vals(arm, scope, name, radius):
        if arm == 'ws':
            return {k: float(np.mean([value(arms[f'ws{i}'][k], 'point', scope, name, radius) for i in (1, 2, 3)])) for k in keys}
        return {k: value(arms[arm][k], 'point', scope, name, radius) for k in keys}

    def sel_counts(arm):
        if arm == 'ws':
            return {f'ws{i}': sel_counts(f'ws{i}') for i in (1, 2, 3)}
        rr = arms[arm]
        return dict(point_selected_states=sum(rr[k]['point_selected'] for k in keys), point_selected_visible=sum(rr[k]['point_selected'] and rr[k]['visible'] for k in keys),
                    point_selected_episodes=len({k[0] for k in keys if rr[k]['point_selected']}))
    res['published_point_selected'] = dict(point_selected_states=sum(pub[k]['point_selected'] for k in keys), point_selected_visible=sum(pub[k]['point_selected'] and pub[k]['visible'] for k in keys),
                                           point_selected_episodes=len({k[0] for k in keys if pub[k]['point_selected']}))
    res['arms'] = {}
    for arm in [x for x in ('nav3r_repro',) + PRIMARY + ('ws1', 'ws2', 'ws3') if x in arms]:
        xv = arm_vals(arm, 'category', 'overlap', '0.1')
        r = dict(nav3r_minus_x=contrast(keys, pub, scenes_all, nav, xv), x_minus_mtu3d=contrast(keys, pub, scenes_all, xv, mtu), selection=sel_counts(arm), secondary={})
        for scope, name, radius in SECONDARY:
            nv = {k: value(pub[k], 'point', scope, name, radius) for k in keys}; bv = {k: value(pub[k], 'baseline', scope, name, radius) for k in keys}; x2 = arm_vals(arm, scope, name, radius)
            r['secondary'][f'{scope}/{name}@{radius}'] = dict(nav3r_minus_x=contrast(keys, pub, scenes_all, nv, x2, flip=False), x_minus_mtu3d=contrast(keys, pub, scenes_all, x2, bv, flip=False))
        if arm == 'nav3r_repro':
            rr = arms[arm]
            r['agreement'] = dict(point_selected_equal=sum(rr[k]['point_selected'] == pub[k]['point_selected'] for k in keys),
                                  overlap01_equal=sum(value(rr[k], 'point', 'category', 'overlap', '0.1') == nav[k] for k in keys), states=len(keys))
        res['arms'][arm] = r
    present = [x for x in PRIMARY if x in res['arms']]
    if present:
        ps = [res['arms'][x]['nav3r_minus_x']['signflip_p'] for x in present]
        adj = holm(ps)
        res['holm'] = dict(family=list(PRIMARY), present=present, complete=len(present) == len(PRIMARY), raw_p=ps, holm_p=adj,
                           significant_positive={x: bool(adj[i] < 0.05 and res['arms'][x]['nav3r_minus_x']['difference'] > 0) for i, x in enumerate(present)},
                           raw_ci_contains_0={x: bool(res['arms'][x]['nav3r_minus_x']['ci95'][0] <= 0 <= res['arms'][x]['nav3r_minus_x']['ci95'][1]) for x in present})
    (out / 'analysis.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({x: dict(nav3r_minus_x=res['arms'][x]['nav3r_minus_x']['difference'], ci=res['arms'][x]['nav3r_minus_x']['ci95'], x_minus_mtu3d=res['arms'][x]['x_minus_mtu3d']['difference'])
                      for x in res['arms']}, indent=1))
    if 'holm' in res:
        print(json.dumps(res['holm'], indent=1))


if __name__ == '__main__':
    main()
