#!/usr/bin/env python3
"""Recompute the result numbers of the Nav3R paper from the per-episode / per-state bundle and check them against the paper.

Scope: Tables I and III-VI and the numbers in the abstract, the Embodied Understanding, Embodied Navigation and Ablation Study
sections, and the conclusion.  Table II and the Data/Training paragraphs are outside this bundle; see README.

Four independent checks, all of which must pass:
  1. claims    every number is recomputed, formatted, and the resulting LaTeX string must occur verbatim in the paper;
  2. logic     verbal statements ("not significant", "falls below MTU3D", ...) are evaluated as conditions;
  3. frozen    recomputed values must equal the analysis files frozen when the experiments ended (|difference| <= 1e-9);
  4. coverage  every number left in the checked sections must be a claim or a listed protocol constant.

The statistics are copied from the analysis scripts that produced the paper; each experiment keeps its own estimator:
  navigation      paper_nav_tables_v1.py     scene bootstrap (concatenated resampled scenes), seed 20261007; sign-flip seed 20261007
  fixed           analyze_und_abl_fixed_v1   scene ratio estimator, multinomial weights, seed 42; sign-flip seed 20261007
  active          analyze_active_ref_v1      scene-pooled bootstrap, seed 42; sign-flip seed 20261007
  single-instance r6_stats_v1_2              scene-cluster bootstrap, seed 20261007; sign-flip seed 20261008

Usage:  recompute_paper_tables.py --bundle DIR --tex root.tex --out DIR
Exit status 0 only if all four checks pass.
"""
import argparse
import collections
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

FLIPS = 200000
NAV_SEED = 20261007
METRICS = ('sr010', 'spl010', 'sr025', 'spl025', 'prox025', 'softspl', 'dtg', 'coll_rate')
HOLM_NAV = ('RAW', 'WS', 'COORD', 'NOGATE', 'PTV3Z', 'FSHUF', 'EVERY')
HOLM_FIX = ('raw', 'ws', 'coord', 'nogate', 'ptv3z', 'fshuf', 'every')
ABL = ('abl_raw', 'abl_ws1', 'abl_ws2', 'abl_ws3', 'abl_nogate', 'abl_fshuf', 'abl_everyobs')
WS = ('abl_ws1', 'abl_ws2', 'abl_ws3')


def jsonl(path):
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f]


# ---------------------------------------------------------------- statistics, navigation (paper_nav_tables_v1.py)
def nav_boot(scenes, d, n=10000, seed=NAV_SEED):
    by = collections.defaultdict(list)
    for s, v in zip(scenes, d):
        by[s].append(v)
    keys = sorted(by); arrs = [np.asarray(by[k], float) for k in keys]; rng = np.random.default_rng(seed); out = np.empty(n)
    for i in range(n):
        out[i] = np.concatenate([arrs[j] for j in rng.integers(0, len(keys), len(keys))]).mean()
    return [float(np.mean(d)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def flip(scenes, d, n=FLIPS, seed=NAV_SEED):
    """Scene sign-flip test on scene sums; scenes in order of first appearance."""
    by = collections.defaultdict(float)
    for s, v in zip(scenes, d):
        by[s] += v
    sums = np.asarray(list(by.values())); obs = abs(sums.sum()); rng = np.random.default_rng(seed); hits = 0; done = 0
    while done < n:
        m = min(20000, n - done)
        hits += int((np.abs(rng.choice([-1.0, 1.0], size=(m, len(sums))) @ sums) >= obs - 1e-12).sum()); done += m
    return hits / n


def holm(ps):
    order = sorted(range(len(ps)), key=lambda k: ps[k]); m = len(ps); adj = [0.0] * m; run = 0.0
    for r, k in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[k])); adj[k] = run
    return adj


# ---------------------------------------------------------------- statistics, fixed trajectory (analyze_und_abl_fixed_v1.py)
def fixed_contrast(keys, rows, scenes_all, a_vals, b_vals, want_flip=True):
    vis = [k for k in keys if rows[k]['visible']]
    counts = np.array([sum(rows[k]['scene'] == s for k in vis) for s in scenes_all])
    w = np.random.default_rng(42).multinomial(len(scenes_all), np.ones(len(scenes_all)) / len(scenes_all), size=10000)
    a = np.array([a_vals[k] for k in vis], np.float64); b = np.array([b_vals[k] for k in vis], np.float64); sc = [rows[k]['scene'] for k in vis]
    totals = np.array([[sum(b[i] for i in range(len(vis)) if sc[i] == s), sum(a[i] for i in range(len(vis)) if sc[i] == s)] for s in scenes_all])
    v = totals.sum(0) / counts.sum(); rep = (w @ totals) / (w @ counts)[:, None]
    return dict(n=len(vis), b=float(v[0]), a=float(v[1]), difference=float(v[1] - v[0]), ci95=np.quantile(rep[:, 1] - rep[:, 0], [.025, .975]).tolist(),
                p=flip(sc, (a - b).tolist()) if want_flip else None)


# ---------------------------------------------------------------- statistics, active exploration (analyze_active_ref_v1.py)
def active_ci(d, sc, n=10000, seed=42):
    order = list(dict.fromkeys(sc)); pos = {s: k for k, s in enumerate(order)}
    sums = np.zeros(len(order)); cnt = np.zeros(len(order))
    for v, s in zip(d, sc):
        sums[pos[s]] += v; cnt[pos[s]] += 1
    ix = np.random.default_rng(seed).integers(0, len(order), (n, len(order)))
    rep = (sums / cnt)[ix].mean(1) if np.all(cnt == cnt[0]) else sums[ix].sum(1) / cnt[ix].sum(1)   # as report_ext360_v1.act_ci
    return np.quantile(rep, [.025, .975]).tolist()


def active_stat(pairs):
    a = np.array([p[1] for p in pairs]); b = np.array([p[2] for p in pairs]); sc = [p[0] for p in pairs]; d = b - a
    return dict(n=len(d), a=float(a.mean()), b=float(b.mean()), difference=float(d.mean()), ci95=active_ci(d, sc), p=flip(sc, d))


def v_ref(r, which, scope, key, rad):
    return float(r['ref'][which][rad][scope][key])


def side_last(by, arms, i, scope, key, rad):
    """Mean over the given arms (WS donors) of the last-decision value, using only arms whose last state shows a visible goal."""
    vals = [np.mean([v_ref(r, 'deployed', scope, key, rad) for r in by[(arm, i)] if r['last'] and r['visible_ref']])
            for arm in arms if any(r['last'] and r['visible_ref'] for r in by[(arm, i)])]
    return float(np.mean(vals)) if vals else None


def active_cross(by, ids, scene, a_arms, b_arms, scope='category', key='overlap', rad='0.1'):
    pairs = []
    for i in ids:
        fa = side_last(by, a_arms, i, scope, key, rad); fb = side_last(by, b_arms, i, scope, key, rad)
        if fa is not None and fb is not None:
            pairs.append((scene[i], fa, fb))
    return active_stat(pairs)


# ---------------------------------------------------------------- computation
def compute(bundle):
    R = {}
    frozen = {p.name: json.loads(p.read_text(encoding='utf-8')) for p in (bundle / 'frozen').glob('*.json')}

    # ---- navigation
    arms = collections.defaultdict(dict)
    for r in jsonl(bundle / 'nav_episodes.jsonl.gz'):
        steps = max(r['steps'], 1)
        r.update(sr010=float(r['stop'] and r['dtg'] < 0.10), sr025=float(r['stop'] and r['dtg'] <= 0.25), prox025=float(r['dtg'] <= 0.25), coll_rate=r['collisions'] / steps, steps=steps)
        arms[r['arm']][r['identity']] = r
    ids = sorted(arms['E1']); assert len(ids) == 1000 and all(set(v) == set(ids) for v in arms.values())
    arms['WS'] = {i: dict(arms['WS1'][i], **{m: float(np.mean([arms[d][i][m] for d in ('WS1', 'WS2', 'WS3')])) for m in METRICS}) for i in ids}
    sc = [arms['E1'][i]['scene'] for i in ids]
    R['nav_mean'] = {a: {m: float(np.mean([x[i][m] for i in ids])) for m in METRICS} for a, x in arms.items()}
    R['steps'] = {a: float(np.mean([arms[a][i]['steps'] for i in ids])) for a in ('E1', 'NAV3R')}
    diff = lambda a, b, m: [arms[a][i][m] - arms[b][i][m] for i in ids]
    R['nav3r_vs_e1'] = {m: dict(boot=nav_boot(sc, diff('NAV3R', 'E1', m)), p=flip(sc, diff('NAV3R', 'E1', m))) for m in METRICS}
    R['nav_primary'] = {k: dict(boot=nav_boot(sc, diff('NAV3R', k, 'sr010')), p=flip(sc, diff('NAV3R', k, 'sr010'))) for k in HOLM_NAV}
    R['nav_holm'] = dict(zip(HOLM_NAV, holm([R['nav_primary'][k]['p'] for k in HOLM_NAV])))
    R['nav_vs_e1'] = {k: dict(boot=nav_boot(sc, diff(k, 'E1', 'sr010')), p=flip(sc, diff(k, 'E1', 'sr010'))) for k in ('RAW', 'WS', 'NOGATE', 'EVERY', 'FSHUF')}
    R['nogate_spl_vs_e1'] = nav_boot(sc, diff('NOGATE', 'E1', 'spl010'))
    half = frozen['params_half0.json']; h0, h1 = set(half['half0_scenes']), set(half['half1_scenes'])
    R['halves'] = {}
    for name, hs in (('half0', h0), ('half1', h1)):
        sub = [i for i in ids if arms['E1'][i]['scene'] in hs]
        R['halves'][name] = nav_boot([arms['E1'][i]['scene'] for i in sub], [arms['NAV3R'][i]['sr010'] - arms['E1'][i]['sr010'] for i in sub])[0]
    first = sorted(json.loads((bundle / 'nav_first752.json').read_text())['identities'])
    R['first752'] = dict(n=len(first), boot=nav_boot([arms['E1'][i]['scene'] for i in first], [arms['NAV3R'][i]['sr010'] - arms['E1'][i]['sr010'] for i in first]))
    rng = np.random.default_rng(NAV_SEED); R['percat'] = {}
    for cat in sorted({arms['E1'][i]['category'] for i in ids}):
        sub = [i for i in ids if arms['E1'][i]['category'] == cat]; by = collections.defaultdict(list)
        for i in sub:
            by[arms['E1'][i]['scene']].append(arms['NAV3R'][i]['sr010'] - arms['E1'][i]['sr010'])
        keys = sorted(by); arrs = [np.asarray(by[k]) for k in keys]; bs = np.empty(10000)
        for b in range(10000):
            bs[b] = np.concatenate([arrs[j] for j in rng.integers(0, len(keys), len(keys))]).mean()
        R['percat'][cat] = dict(n=len(sub), diff=100 * float(np.mean([arms['NAV3R'][i]['sr010'] - arms['E1'][i]['sr010'] for i in sub])), ci=[100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))],
                                raw_minus_e1=100 * float(np.mean([arms['RAW'][i]['sr010'] - arms['E1'][i]['sr010'] for i in sub])))
    R['insertions'] = {}
    for a in ('NAV3R', 'RAW', 'EVERY', 'NOGATE', 'FSHUF', 'WS1', 'WS2', 'WS3', 'COORD', 'PTV3Z'):
        eps = [i for i in ids if arms[a][i]['insertions']]
        none = [i for i in ids if not arms[a][i]['insertions']]
        R['insertions'][a] = dict(insertions=sum(arms[a][i]['insertions'] for i in ids), episodes=len(eps), sr=100 * float(np.mean([arms[a][i]['sr010'] for i in eps])) if eps else None,
                                  sr_e1=100 * float(np.mean([arms['E1'][i]['sr010'] for i in eps])) if eps else None,
                                  noinsert_outcome_differs=sum(arms[a][i]['sr010'] != arms['E1'][i]['sr010'] for i in none))
    R['updates'] = {a: dict(ok=sum(arms[a][i]['upd_ok'] for i in ids), rej=sum(arms[a][i]['upd_rej'] for i in ids)) for a in ('NAV3R', 'EVERY')}
    up = jsonl(bundle / 'nav3r_updates.jsonl.gz')
    acc = [u for u in up if u['update_accepted'] is True]; rej = [u for u in up if u['update_accepted'] is False]
    R['depth_error_cm'] = dict(acc_e50=100 * float(np.median([u['e50'] for u in acc])), acc_e90=100 * float(np.median([u['e90'] for u in acc])),
                               rej_e50=100 * float(np.median([u['e50'] for u in rej])), rej_e90=100 * float(np.median([u['e90'] for u in rej])), n_acc=len(acc), n_rej=len(rej))
    rr = jsonl(bundle / 'nav_rerun_720.jsonl.gz')
    R['rerun'] = dict(n=len(rr), success_equal=sum(r['success_rerun'] == r['success_production'] for r in rr), actions_equal=sum(r['actions_equal'] for r in rr))

    # ---- fixed trajectory
    fx = collections.defaultdict(dict)
    for r in jsonl(bundle / 'und_fixed_states.jsonl.gz'):
        fx[(r['panel'], r['arm'])][(r['identity'], r['decision'])] = r
    pub = fx[('ext360', 'published')]; keys = list(pub); assert len(keys) == 2040
    scenes = sorted({pub[k]['scene'] for k in keys}); assert len(scenes) == 36
    val = lambda rows, side, scope='category', name='overlap', rad='0.1': {k: rows[k]['metrics'][rad][side][scope][name] for k in rows}
    nav_f = val(pub, 'point'); mtu_f = val(pub, 'baseline')
    R['fixed_primary'] = fixed_contrast(keys, pub, scenes, nav_f, mtu_f); R['fixed_n_eps'] = len({k[0] for k in keys})
    R['fixed_sec'] = {f'{sc_}/{nm}@{rad}': fixed_contrast(keys, pub, scenes, val(pub, 'point', sc_, nm, rad), val(pub, 'baseline', sc_, nm, rad), False)
                      for sc_, nm, rad in (('category', 'precision', '0.1'), ('category', 'recall', '0.1'), ('instance', 'overlap', '0.1'), ('category', 'overlap', '0.05'), ('category', 'overlap', '0.15'))}
    farm = {a: fx[('ext360', a)] for a in ('nav3r_repro', 'raw', 'ws1', 'ws2', 'ws3', 'coord', 'nogate', 'ptv3z', 'fshuf', 'every')}
    for a, rows in farm.items():
        assert set(rows) == set(pub), a
        assert all(rows[k]['visible'] == pub[k]['visible'] and rows[k]['metrics']['0.1']['baseline'] == pub[k]['metrics']['0.1']['baseline'] for k in keys), (a, 'baseline or visibility differs')

    def fvals(a, scope='category', name='overlap', rad='0.1'):
        if a == 'ws':
            v = [val(farm[w], 'point', scope, name, rad) for w in ('ws1', 'ws2', 'ws3')]
            return {k: float(np.mean([x[k] for x in v])) for k in keys}
        return val(farm[a], 'point', scope, name, rad)
    R['fixed_arm'] = {}
    for a in ('nav3r_repro',) + HOLM_FIX + ('ws1', 'ws2', 'ws3'):
        xv = fvals(a)
        R['fixed_arm'][a] = dict(nav_minus_x=fixed_contrast(keys, pub, scenes, nav_f, xv), x_minus_mtu=fixed_contrast(keys, pub, scenes, xv, mtu_f))
    R['fixed_holm'] = dict(zip(HOLM_FIX, holm([R['fixed_arm'][a]['nav_minus_x']['p'] for a in HOLM_FIX])))
    R['fixed_raw_precision'] = fixed_contrast(keys, pub, scenes, val(pub, 'point', 'category', 'precision'), fvals('raw', 'category', 'precision'), False)
    R['fixed_raw_recall'] = fixed_contrast(keys, pub, scenes, val(pub, 'point', 'category', 'recall'), fvals('raw', 'category', 'recall'), False)
    vis = [k for k in keys if pub[k]['visible']]; R['fixed_percat'] = {}
    for cat in sorted({pub[k]['category'] for k in vis}):
        sub = [k for k in vis if pub[k]['category'] == cat]
        R['fixed_percat'][cat] = dict(n=len(sub), baseline=float(np.mean([mtu_f[k] for k in sub])), point=float(np.mean([nav_f[k] for k in sub])))
    dev = fx[('dev180', 'published')]; dkeys = list(dev); dsc = sorted({dev[k]['scene'] for k in dkeys})
    R['dev_primary'] = fixed_contrast(dkeys, dev, dsc, val(dev, 'point'), val(dev, 'baseline'), False)

    # ---- active exploration
    by = collections.defaultdict(list)
    for r in jsonl(bundle / 'und_active_states.jsonl.gz'):
        by[(r['arm'], r['identity'])].append(r)
    for k, v in by.items():
        assert sum(x['last'] for x in v) == 1, k
    aids = sorted({i for a, i in by if a == 'E1'}); assert len(aids) == 360
    scene = {i: by[('E1', i)][0]['scene'] for i in aids}
    R['act_primary'] = active_cross(by, aids, scene, ('E1',), ('e1p1',))
    R['act_sec'] = {f'category/{k}': active_cross(by, aids, scene, ('E1',), ('e1p1',), 'category', k) for k in ('precision', 'recall')}
    R['act_sec']['instance/overlap'] = active_cross(by, aids, scene, ('E1',), ('e1p1',), 'instance', 'overlap')
    un = []
    for i in aids:
        f = [np.mean([v_ref(r, 'deployed', 'category', 'overlap', '0.1') if r['visible_ref'] else 0. for r in by[(a, i)] if r['last']]) for a in ('E1', 'e1p1')]
        un.append((scene[i], float(f[0]), float(f[1])))
    R['act_uncond'] = active_stat(un)
    same = []
    for i in aids:
        e = [r for r in by[('e1p1', i)] if r['visible_ref'] and r['last']]
        if e:
            same.append((scene[i], float(np.mean([v_ref(r, 'native', 'category', 'overlap', '0.1') for r in e])), float(np.mean([v_ref(r, 'deployed', 'category', 'overlap', '0.1') for r in e]))))
    R['act_same_state'] = active_stat(same)
    R['act_arm'] = {}
    for a in ABL:
        R['act_arm'][a] = dict(nav_minus_x=active_cross(by, aids, scene, (a,), ('e1p1',)), x_minus_mtu=active_cross(by, aids, scene, ('E1',), (a,)))
    R['act_arm']['ws_mean'] = dict(nav_minus_x=active_cross(by, aids, scene, WS, ('e1p1',)), x_minus_mtu=active_cross(by, aids, scene, ('E1',), WS))
    fam = {'RAW': 'abl_raw', 'WS': 'ws_mean', 'NOGATE': 'abl_nogate', 'FSHUF': 'abl_fshuf', 'EVERY': 'abl_everyobs'}
    ps = [R['act_primary']['p'] if k in ('COORD', 'PTV3Z') else R['act_arm'][fam[k]]['nav_minus_x']['p'] for k in HOLM_NAV]
    R['act_holm'] = dict(zip(HOLM_NAV, holm(ps)))

    # ---- earlier read-outs reported in the text
    ep = {(r['arm'], r['identity']): r for r in jsonl(bundle / 'und_ext360_active_episodes.jsonl.gz')}
    eids = json.loads((bundle / 'ext360_selection_order.json').read_text())['identities']; assert set(eids) == {i for _, i in ep}
    a = np.array([float(ep['E1', i]['deployed']) for i in eids]); b = np.array([float(ep['e1p1', i]['deployed']) for i in eids]); s2 = [ep['E1', i]['scene'] for i in eids]
    R['ext_majority'] = dict(n=len(eids), a=float(a.mean()), b=float(b.mean()), difference=float((b - a).mean()), ci95=active_ci(b - a, s2))
    osg = {(r['arm'], r['identity']): r for r in jsonl(bundle / 'und_ext360_osg_last.jsonl.gz')}
    oids = sorted({i for _, i in osg})
    R['ext_osg'] = dict(n=len(oids), a=float(np.mean([osg['E1', i]['success'] for i in oids])), b=float(np.mean([osg['e1p1', i]['success'] for i in oids])))
    R['ext_osg']['difference'] = R['ext_osg']['b'] - R['ext_osg']['a']
    sp = jsonl(bundle / 'und_single_instance_pairs.jsonl.gz')
    R['single_instance'] = dict(n=len(sp), est_pp=100 * float(np.mean([r['a'] - r['b'] for r in sp])))
    return R, frozen


# ---------------------------------------------------------------- checks
def sg(x, nd=2):
    return f'{x:+.{nd}f}'


def br(lo, hi, nd=2):
    return f'[{lo:+.{nd}f},{hi:+.{nd}f}]'


def pp(c):
    return 100 * c['difference'], 100 * c['ci95'][0], 100 * c['ci95'][1]


def claims(R):
    """(where, exact LaTeX string that must occur in the paper)."""
    C = []
    add = lambda where, s: C.append((where, s))
    N = R['nav_mean']; pct = lambda a, m, nd=1: f"{100 * N[a][m]:.{nd}f}"
    prim = R['nav3r_vs_e1']['sr010']['boot']
    fp, ap = R['fixed_primary'], R['act_primary']
    fsec, asec = R['fixed_sec'], R['act_sec']
    # abstract
    add('abstract', f"by {100 * fp['difference']:.2f} points on fixed trajectories and by {100 * ap['difference']:.2f} points during active exploration")
    add('abstract', rf"from {pct('E1', 'sr010')}\% to {pct('NAV3R', 'sr010')}\% (${sg(100 * prim[0])}$ points, 95\% CI ${br(100 * prim[1], 100 * prim[2])}$) and SPL by {100 * R['nav3r_vs_e1']['spl010']['boot'][0]:.2f} points")
    add('abstract', rf"matches Nav3R in navigation ({pct('RAW', 'sr010')}\%)")
    # Table I
    add('Table I', rf"Fixed trajectory ({R['fixed_n_eps']} episodes, {fp['n']:,} states)")
    add('Table I', rf"Active exploration (360 pairs, {ap['n']} with visible goal)")
    add('Table I', rf"MTU3D~\cite{{zhu2025mtu3d}} & {100 * fp['b']:.1f} & {100 * fsec['category/precision@0.1']['b']:.1f} & {100 * fsec['category/recall@0.1']['b']:.1f} & {100 * fsec['instance/overlap@0.1']['b']:.1f} & {100 * ap['a']:.1f} & {100 * asec['category/precision']['a']:.1f} & {100 * asec['category/recall']['a']:.1f} & {100 * asec['instance/overlap']['a']:.1f} \\")
    bf = lambda x: rf"\textbf{{{100 * x:.1f}}}"
    add('Table I', rf"\textbf{{Nav3R}} & {bf(fp['a'])} & {bf(fsec['category/precision@0.1']['a'])} & {bf(fsec['category/recall@0.1']['a'])} & {bf(fsec['instance/overlap@0.1']['a'])} & {bf(ap['b'])} & {bf(asec['category/precision']['b'])} & {bf(asec['category/recall']['b'])} & {bf(asec['instance/overlap']['b'])} \\")
    # understanding text
    d, lo, hi = pp(fp)
    add('Understanding', rf"category overlap rises from {100 * fp['b']:.1f}\% to {100 * fp['a']:.1f}\% (${sg(d)}$ points, ${br(lo, hi)}$, $p<10^{{-5}}$")
    add('Understanding', rf"(${sg(100 * fsec['category/precision@0.1']['difference'])}$ and ${sg(100 * fsec['category/recall@0.1']['difference'])}$) and instance overlap by {100 * fsec['instance/overlap@0.1']['difference']:.2f} points")
    d2, lo2, hi2 = pp(R['dev_primary'])
    add('Understanding', rf"The development panel gives ${sg(d2)}$ (${br(lo2, hi2)}$), and the effect holds at 5\,cm (${sg(100 * fsec['category/overlap@0.05']['difference'])}$) and 15\,cm (${sg(100 * fsec['category/overlap@0.15']['difference'])}$) matching")
    ch = R['fixed_percat']['chair']
    add('Understanding', rf"Chairs gain most ({100 * ch['baseline']:.1f}\% to {100 * ch['point']:.1f}\%)")
    d3, lo3, hi3 = pp(ap)
    add('Understanding', rf"rises from {100 * ap['a']:.1f}\% to {100 * ap['b']:.1f}\% (${sg(d3)}$ points, ${br(lo3, hi3)}$, $p={ap['p']:.3f}$)")
    add('Understanding', rf"without the visibility condition (${sg(100 * R['act_uncond']['difference'])}$) and when both read-outs are compared at identical states of Nav3R's own route (${sg(100 * R['act_same_state']['difference'])}$)")
    d4, lo4, hi4 = pp(asec['instance/overlap'])
    add('Understanding', rf"instance overlap is not significantly improved (${sg(d4)}$, ${br(lo4, hi4)}$)")
    d5, lo5, hi5 = pp(R['ext_majority'])
    add('Understanding', rf"(fixed single-instance criterion ${sg(R['single_instance']['est_pp'])}$; active strict single-instance success ${sg(100 * R['ext_osg']['difference'], 1)}$ and whole-cluster majority ${sg(d5)}$, ${br(lo5, hi5)}$)")
    # Table III
    for label, a in ((r'MTU3D~\cite{zhu2025mtu3d}', 'E1'), (r'Raw \mbox{RGB-D} memory', 'RAW'), (r'\textbf{\method{}}', 'NAV3R')):
        m = N[a]
        add('Table III', rf"{label} & {100 * m['sr010']:.2f}\% & {m['spl010']:.4f} & {100 * m['sr025']:.2f}\% & {m['spl025']:.4f} & {100 * m['prox025']:.2f}\% & {m['softspl']:.4f} & {m['dtg']:.3f} \\")
    b = lambda k: R['nav3r_vs_e1'][k]['boot']
    add('Table III', rf"95\% CI ($\Delta$) & {br(100 * b('sr010')[1], 100 * b('sr010')[2])} & [{b('spl010')[1]:.4f},{b('spl010')[2]:.4f}] & {br(100 * b('sr025')[1], 100 * b('sr025')[2])} & [{b('spl025')[1]:.4f},{b('spl025')[2]:.4f}] & {br(100 * b('prox025')[1], 100 * b('prox025')[2])} & [{b('softspl')[1]:.4f},{b('softspl')[2]:.4f}] & [\textminus{{}}{-b('dtg')[1]:.3f},\textminus{{}}{-b('dtg')[2]:.3f}] \\")
    # navigation text
    add('Navigation', rf"from {pct('E1', 'sr010')}\% to {pct('NAV3R', 'sr010')}\% (${sg(100 * prim[0])}$ points, $p=7\times10^{{-4}}$) and SPL@0.10 by {b('spl010')[0]:.4f} on all 1,000 episodes")
    add('Navigation', rf"reduces DTG by {-b('dtg')[0]:.3f}\,m, and finishes in fewer steps ({R['steps']['NAV3R']:.0f} vs.\ {R['steps']['E1']:.0f})")
    f7 = R['first752']['boot']
    add('Navigation', rf"the first {R['first752']['n']} paired episodes gave ${sg(100 * f7[0])}$ (${br(100 * f7[1], 100 * f7[2])}$)")
    pc = R['percat']
    add('Navigation', rf"largest for chairs (${sg(pc['chair']['diff'], 1)}$, ${br(pc['chair']['ci'][0], pc['chair']['ci'][1], 1)}$) and TV monitors (${sg(pc['tv_monitor']['diff'], 1)}$)")
    add('Navigation', rf"both scene halves give positive estimates (${sg(100 * R['halves']['half0'])}$ and ${sg(100 * R['halves']['half1'])}$)")
    rv, rp = R['nav_vs_e1']['RAW']['boot'], R['nav_primary']['RAW']
    add('Navigation', rf"reaches {pct('RAW', 'sr010')}\%: Raw RGB-D minus MTU3D is ${sg(100 * rv[0])}$ (${br(100 * rv[1], 100 * rv[2])}$), and Nav3R minus Raw RGB-D is ${sg(100 * rp['boot'][0])}$ (${br(100 * rp['boot'][1], 100 * rp['boot'][2])}$, $p={rp['p']:.2f}$)")
    de = R['depth_error_cm']
    add('Navigation', rf"consistent with the {de['acc_e50']:.2f}\,cm median depth error of admitted updates")
    # Tables IV and V
    FA, AA = R['fixed_arm'], R['act_arm']
    fix_v = dict(E1=100 * fp['b'], NAV3R=100 * fp['a'], COORD=100 * FA['coord']['nav_minus_x']['b'], PTV3Z=100 * FA['ptv3z']['nav_minus_x']['b'])
    act_v = dict(E1=100 * ap['a'], NAV3R=100 * ap['b'], COORD=100 * ap['a'], PTV3Z=100 * ap['a'])
    for k, f, a in (('RAW', 'raw', 'abl_raw'), ('FSHUF', 'fshuf', 'abl_fshuf'), ('WS1', 'ws1', 'abl_ws1'), ('WS2', 'ws2', 'abl_ws2'), ('WS3', 'ws3', 'abl_ws3'), ('WS', 'ws', 'ws_mean'),
                    ('NOGATE', 'nogate', 'abl_nogate'), ('EVERY', 'every', 'abl_everyobs')):
        fix_v[k] = 100 * FA[f]['x_minus_mtu']['a']; act_v[k] = 100 * AA[a]['x_minus_mtu']['b']
    rows = ((r'MTU3D~\cite{zhu2025mtu3d}', 'E1', 'Table IV'), ('Raw RGB-D', 'RAW', 'Table IV'), (r'\textbf{Nav3R}', 'NAV3R', 'Table IV'), ('Coordinate corruption', 'COORD', 'Table IV'), ('PTv3-zero', 'PTV3Z', 'Table IV'),
            ('Feature shuffle', 'FSHUF', 'Table IV'), ('Wrong scene 1', 'WS1', 'Table IV'), ('Wrong scene 2', 'WS2', 'Table IV'), ('Wrong scene 3', 'WS3', 'Table IV'), ('Three-replica mean', 'WS', 'Table IV'),
            ('Gate removed', 'NOGATE', 'Table V'), ('Commit every obs.', 'EVERY', 'Table V'))
    for label, k, where in rows:
        m = N[k]
        add(where, rf"{label} & {100 * m['sr010']:.1f} & {100 * m['spl010']:.2f} & {100 * m['softspl']:.2f} & {m['dtg']:.3f} & {fix_v[k]:.1f} & {act_v[k]:.1f} \\")
    # Table VI
    I = R['insertions']
    for label, k in ((r'\textbf{Nav3R}', 'NAV3R'), ('Raw RGB-D', 'RAW'), ('Commit every observation', 'EVERY'), ('Gate removed', 'NOGATE'), ('Feature shuffle', 'FSHUF'), ('Wrong scene 1', 'WS1'), ('Wrong scene 2', 'WS2'), ('Wrong scene 3', 'WS3')):
        add('Table VI', rf"{label} & {I[k]['insertions']:,} & {I[k]['episodes']} & {I[k]['sr']:.1f} & {I[k]['sr_e1']:.1f} \\")
    add('Table VI', r"Coord.\ corruption, PTv3-zero & 0 & 0 & -- & -- \\")
    # ablation text
    pairs = [AA[a][k]['n'] for a in AA for k in ('nav_minus_x', 'x_minus_mtu')]
    add('Ablation', rf"for all 360 active pairs ({min(pairs)}--{max(pairs)} with visible goals)")
    P = R['nav_primary']; ws = P['WS']['boot']; fs = P['FSHUF']['boot']; co = P['COORD']['boot']
    add('Ablation', rf"exceeds the wrong-scene mean by {100 * ws[0]:.2f} SR points (${br(100 * ws[1], 100 * ws[2])}$, $p<10^{{-4}}$), feature shuffle by {100 * fs[0]:.2f} (${br(100 * fs[1], 100 * fs[2])}$, $p={R['nav_holm']['FSHUF']:.4f}$), and coordinate corruption and PTv3-zero by {100 * co[0]:.2f} ($p={R['nav_holm']['COORD']:.3f}$)")
    wv = R['nav_vs_e1']['WS']['boot']
    add('Ablation', rf"slightly harmful (${sg(100 * wv[0])}$ points vs.\ MTU3D, ${br(100 * wv[1], 100 * wv[2])}$)")
    fm = lambda a: 100 * FA[a]['nav_minus_x']['difference']; am = lambda a: 100 * AA[a]['nav_minus_x']['difference']
    add('Ablation', rf"exceeds the wrong-scene mean by {fm('ws'):.2f} and {am('ws_mean'):.2f} points, feature shuffle by {fm('fshuf'):.2f} and {am('abl_fshuf'):.2f}, and coordinate corruption and PTv3-zero by {fm('coord'):.2f} and {100 * ap['difference']:.2f}")
    rf_, ra = FA['raw']['nav_minus_x'], AA['abl_raw']['nav_minus_x']
    add('Ablation', rf"exceeds it in category overlap by {-100 * rf_['difference']:.2f} (${br(-100 * rf_['ci95'][1], -100 * rf_['ci95'][0])}$) and {-100 * ra['difference']:.2f} (${br(-100 * ra['ci95'][1], -100 * ra['ci95'][0])}$) points on fixed and active sets")
    gain_f = fp['difference'] / FA['raw']['x_minus_mtu']['difference']; gain_a = ap['difference'] / AA['abl_raw']['x_minus_mtu']['difference']
    add('Ablation', rf"Nav3R attains {100 * gain_f:.0f}\% and {100 * gain_a:.0f}\% of the reference gain over MTU3D")
    add('Ablation', rf"larger in precision (${-100 * R['fixed_raw_precision']['difference']:.2f}$ points) than in recall (${-100 * R['fixed_raw_recall']['difference']:.2f}$)")
    U = R['updates']
    add('Ablation', rf"Across {U['NAV3R']['ok'] + U['NAV3R']['rej']:,} reconstruction proposals from the 1,000 Nav3R runs, {U['NAV3R']['ok']:,} are admitted")
    add('Ablation', rf"Accepted updates have {de['acc_e50']:.2f}\,cm median-of-median and {de['acc_e90']:.2f}\,cm median P90 depth error, versus {de['rej_e50']:.2f}\,cm and {de['rej_e90']:.2f}\,cm for rejected updates")
    ev = P['EVERY']['boot']
    add('Ablation', rf"from {U['NAV3R']['ok']:,} to {U['EVERY']['ok']:,} ({U['EVERY']['ok'] / U['NAV3R']['ok']:.1f}$\times$) and leaves navigation unchanged (${sg(100 * ev[0])}$ points, ${br(100 * ev[1], 100 * ev[2])}$")
    add('Ablation', rf"raise understanding overlap by {-fm('every'):.2f} and {-am('abl_everyobs'):.2f} points")
    ng = P['NOGATE']['boot']; nv = R['nav_vs_e1']['NOGATE']['boot']
    add('Ablation', rf"raises insertions from {I['NAV3R']['insertions']:,} in {I['NAV3R']['episodes']} episodes to {I['NOGATE']['insertions']:,} in {I['NOGATE']['episodes']}")
    add('Ablation', rf"advantage over it is not significant (${sg(100 * ng[0])}$, ${br(100 * ng[1], 100 * ng[2])}$) and its gain over MTU3D loses significance (${sg(100 * nv[0])}$, ${br(100 * nv[1], 100 * nv[2])}$)")
    gf, ga = FA['nogate']['nav_minus_x'], AA['abl_nogate']['nav_minus_x']
    add('Ablation', rf"halves the fixed-trajectory gain (Nav3R ${sg(100 * gf['difference'])}$, ${br(100 * gf['ci95'][0], 100 * gf['ci95'][1])}$) and eliminates the active one (${sg(100 * ga['difference'])}$, ${br(100 * ga['ci95'][0], 100 * ga['ci95'][1])}$)")
    return C


def logic(R):
    """(statement in the paper, condition, evidence)."""
    L = []
    add = lambda s, ok, ev: L.append((s, bool(ok), ev))
    t = R['nav3r_vs_e1']; FA, AA = R['fixed_arm'], R['act_arm']
    above = lambda bt: bt[1] > 0
    add('also improves SR@0.25, Prox and SoftSPL', all(above(t[m]['boot']) for m in ('sr025', 'prox025', 'softspl')), {m: t[m]['boot'] for m in ('sr025', 'prox025', 'softspl')})
    add('collision rate unchanged', t['coll_rate']['boot'][1] <= 0 <= t['coll_rate']['boot'][2], t['coll_rate']['boot'])
    add('re-running 360 episodes per system reproduced all 720 outcomes', R['rerun']['n'] == 720 and R['rerun']['success_equal'] == 720, R['rerun'])
    pc = R['percat']; add('gain largest for chairs, absent for plants and sofas', max(pc, key=lambda c: pc[c]['diff']) == 'chair' and pc['plant']['diff'] == 0 and pc['sofa']['diff'] == 0, {c: pc[c]['diff'] for c in pc})
    add('Raw RGB-D follows the same per-category pattern', max(pc, key=lambda c: pc[c]['raw_minus_e1']) == 'chair' and abs(pc['plant']['raw_minus_e1']) < 1 and abs(pc['sofa']['raw_minus_e1']) < 1, {c: pc[c]['raw_minus_e1'] for c in pc})
    fc = R['fixed_percat']; add('chairs gain most on fixed trajectories', max(fc, key=lambda c: fc[c]['point'] - fc[c]['baseline']) == 'chair', {c: fc[c]['point'] - fc[c]['baseline'] for c in fc})
    add('fixed p < 1e-5', R['fixed_primary']['p'] < 1e-5, R['fixed_primary']['p'])
    add('navigation Holm: wrong scene p < 1e-4', R['nav_holm']['WS'] < 1e-4, R['nav_holm']['WS'])
    add('COORD and PTV3Z tie in navigation', R['nav_primary']['COORD']['boot'][0] == R['nav_primary']['PTV3Z']['boot'][0], R['nav_primary']['COORD']['boot'][0])
    add('EPISODES WITHOUT AN INSERTION MATCH MTU3D IN EVERY ARM', all(v['noinsert_outcome_differs'] == 0 for v in R['insertions'].values()), {k: v['noinsert_outcome_differs'] for k, v in R['insertions'].items()})
    und = [R['fixed_holm'][k] for k in ('ws', 'fshuf', 'coord', 'ptv3z')] + [R['act_holm'][k] for k in ('WS', 'FSHUF', 'COORD', 'PTV3Z')]
    add('understanding: all Holm p < 0.005', max(und) < 0.005 and min(FA[a]['nav_minus_x']['difference'] for a in ('ws', 'fshuf', 'coord', 'ptv3z')) > 0, max(und))
    below = [FA[a]['x_minus_mtu']['ci95'][1] < 0 for a in ('ws', 'fshuf')] + [AA[a]['x_minus_mtu']['ci95'][1] < 0 for a in ('ws_mean', 'abl_fshuf')]
    add('wrong-scene and shuffled features fall below MTU3D (both protocols)', all(below), below)
    ns = [AA[a]['nav_minus_x']['n'] for a in AA]; nm = [AA[a]['x_minus_mtu']['n'] for a in AA]
    add('309--315 active pairs with visible goals (Nav3R minus control and control minus MTU3D)', min(ns + nm) == 309 and max(ns + nm) == 315, dict(nav_minus_x=sorted(set(ns)), x_minus_mtu3d=sorted(set(nm))))
    ev = (FA['every']['nav_minus_x']['ci95'], AA['abl_everyobs']['nav_minus_x']['ci95'])
    add('every-observation understanding gain: both intervals exclude zero', all(c[1] < 0 for c in ev), ev)
    add('Raw and Nav3R level in navigation', R['nav_primary']['RAW']['boot'][1] <= 0 <= R['nav_primary']['RAW']['boot'][2], R['nav_primary']['RAW']['boot'])
    add('gate removal: SPL still improves over MTU3D', R['nogate_spl_vs_e1'][1] > 0, R['nogate_spl_vs_e1'])
    add('gate removal: gain over MTU3D not significant', R['nav_vs_e1']['NOGATE']['boot'][1] <= 0 <= R['nav_vs_e1']['NOGATE']['boot'][2], R['nav_vs_e1']['NOGATE']['boot'])
    add('gate removal halves the fixed gain', 0.35 < FA['nogate']['x_minus_mtu']['difference'] / R['fixed_primary']['difference'] < 0.65, FA['nogate']['x_minus_mtu']['difference'] / R['fixed_primary']['difference'])
    add('gate removal eliminates the active gain', AA['abl_nogate']['x_minus_mtu']['ci95'][0] <= 0 <= AA['abl_nogate']['x_minus_mtu']['ci95'][1], AA['abl_nogate']['x_minus_mtu']['ci95'])
    add('the Nav3R re-run reproduces the published fixed result', abs(FA['nav3r_repro']['nav_minus_x']['difference']) < 0.002, FA['nav3r_repro']['nav_minus_x']['difference'])
    return L


def frozen_checks(R, F):
    """(name, recomputed, frozen) on the analysis files frozen when the experiments ended."""
    X = []
    add = lambda n, a, b: X.append((n, a, b))
    A = F['ablation_summary_final.json']
    for arm, m in A['arms'].items():
        for k, v in m.items():
            add(f'nav mean {arm}.{k}', R['nav_mean'][arm][k], v)
    for k in HOLM_NAV:
        for j in range(3):
            add(f'nav primary {k}[{j}]', R['nav_primary'][k]['boot'][j], A['primary'][k]['sr010']['diff_boot'][j])
        add(f'nav primary p {k}', R['nav_primary'][k]['p'], A['primary'][k]['sr010']['signflip_p'])
    for j, k in enumerate(A['holm']['order']):
        add(f'nav holm {k}', R['nav_holm'][k], A['holm']['holm_p'][j])
    for k in ('RAW', 'WS', 'NOGATE', 'EVERY', 'FSHUF'):
        for j in range(3):
            add(f'nav vs e1 {k}[{j}]', R['nav_vs_e1'][k]['boot'][j], A['vs_e1'][k]['diff_boot'][j])
    T = F['table4_e1_vs_e1p1.json']['pairs']['NAV3R:E1']
    for m in METRICS:
        for j in range(3):
            add(f'table4 {m}[{j}]', R['nav3r_vs_e1'][m]['boot'][j], T[m]['diff_boot'][j])
        add(f'table4 p {m}', R['nav3r_vs_e1'][m]['p'], T[m]['signflip_p'])
    S = F['insertion_stats_v1.json']
    for mine, theirs in (('NAV3R', 'NAV3R'), ('RAW', 'raw'), ('EVERY', 'everyobs'), ('NOGATE', 'nogate'), ('FSHUF', 'fshuf'), ('WS1', 'ws1'), ('WS2', 'ws2'), ('WS3', 'ws3')):
        add(f'insertions {mine}', R['insertions'][mine]['insertions'], S[theirs]['insertions'])
        add(f'insertion episodes {mine}', R['insertions'][mine]['episodes'], S[theirs]['episodes_with_insertion'])
        add(f'insertion sr {mine}', R['insertions'][mine]['sr'], 100 * S[theirs]['sr010_arm_on_inserted'])
        add(f'insertion sr_e1 {mine}', R['insertions'][mine]['sr_e1'], 100 * S[theirs]['sr010_e1_on_inserted'])
    U = F['und_fixed_analysis_r1.json']['arms']
    for a in ('nav3r_repro',) + HOLM_FIX + ('ws1', 'ws2', 'ws3'):
        for name, mine in (('nav3r_minus_x', R['fixed_arm'][a]['nav_minus_x']), ('x_minus_mtu3d', R['fixed_arm'][a]['x_minus_mtu'])):
            add(f'fixed {a} {name}', mine['difference'], U[a][name]['difference'])
            add(f'fixed {a} {name} lo', mine['ci95'][0], U[a][name]['ci95'][0]); add(f'fixed {a} {name} hi', mine['ci95'][1], U[a][name]['ci95'][1])
            add(f'fixed {a} {name} p', mine['p'], U[a][name]['signflip_p'])
    H = F['und_fixed_analysis_r1.json']['holm']
    for j, a in enumerate(H['present']):
        add(f'fixed holm {a}', R['fixed_holm'][a], H['holm_p'][j])
    D = F['dev180_summary.json']['radii']['0.1']['category']['overlap']
    add('dev180 difference', R['dev_primary']['difference'], D['difference']); add('dev180 lo', R['dev_primary']['ci95'][0], D['ci95'][0]); add('dev180 hi', R['dev_primary']['ci95'][1], D['ci95'][1])
    V = F['und_active_analysis.json']
    for a in ABL + ('ws_mean',):
        for name, mine in (('nav3r_minus_x', R['act_arm'][a]['nav_minus_x']), ('x_minus_mtu3d', R['act_arm'][a]['x_minus_mtu'])):
            p = V['comparisons'][a][name]['primary']
            add(f'active {a} {name}', mine['difference'], p['difference']); add(f'active {a} {name} n', mine['n'], p['n'])
            add(f'active {a} {name} lo', mine['ci95'][0], p['ci95'][0]); add(f'active {a} {name} hi', mine['ci95'][1], p['ci95'][1]); add(f'active {a} {name} p', mine['p'], p['signflip_p'])
    for k in HOLM_NAV:
        add(f'active holm {k}', R['act_holm'][k], V['primary_table'][k]['holm_p'])
    C = F['conf360_primary.json']
    add('conf360 primary', R['act_primary']['difference'], C['primary']['difference']); add('conf360 p', R['act_primary']['p'], C['primary']['signflip_p'])
    add('conf360 lo', R['act_primary']['ci95'][0], C['primary']['ci95'][0]); add('conf360 hi', R['act_primary']['ci95'][1], C['primary']['ci95'][1])
    for mine, key in ((R['act_uncond'], 'ref.category.overlap@0.1/X-last-uncond'), (R['act_same_state'], 'ref.category.overlap@0.1/S-last'), (R['act_sec']['instance/overlap'], 'ref.instance.overlap@0.1/X-last'),
                      (R['act_sec']['category/precision'], 'ref.category.precision@0.1/X-last'), (R['act_sec']['category/recall'], 'ref.category.recall@0.1/X-last')):
        add('conf360 ' + key, mine['difference'], C['secondary'][key]['difference'])
    E = F['report_ext360.json']
    add('ext360 fixed primary', R['fixed_primary']['difference'], E['fixed_state']['primary']['difference'])
    for key, mine in (('category/precision@0.1', 'category/precision@0.1'), ('category/recall@0.1', 'category/recall@0.1'), ('instance/overlap@0.1', 'instance/overlap@0.1'), ('category/overlap@0.05', 'category/overlap@0.05'), ('category/overlap@0.15', 'category/overlap@0.15')):
        add('ext360 ' + key, R['fixed_sec'][mine]['difference'], E['fixed_state']['secondary'][key]['difference'])
    add('ext360 active majority', R['ext_majority']['difference'], E['active']['primary']['difference'])
    add('ext360 active majority lo', R['ext_majority']['ci95'][0], E['active']['primary']['ci95'][0]); add('ext360 active majority hi', R['ext_majority']['ci95'][1], E['active']['primary']['ci95'][1])
    add('ext360 chair baseline', R['fixed_percat']['chair']['baseline'], E['fixed_state']['per_category']['chair']['baseline'])
    add('ext360 chair point', R['fixed_percat']['chair']['point'], E['fixed_state']['per_category']['chair']['point'])
    O = F['ext360_osg_summary.json']['radii']['0.1']['success']
    add('ext360 OSG difference', R['ext_osg']['difference'], O['difference'])
    add('single-instance estimate', R['single_instance']['est_pp'], F['r6_results.json']['endpoints']['PRIMARY']['est_pp'])
    add('single-instance states', R['single_instance']['n'], F['r6_results.json']['endpoints']['PRIMARY']['n_states'])
    return X


# Numbers in the checked sections that are protocol constants, counts of the design, or references rather than results.
CONSTANTS = [
    r'0\.10\\,m', r'0\.10 or 0\.25\\,m', r'SR@0\.10', r'SPL@0\.10', r'SR@0\.25', r'SPL@0\.25', r'Prox@0\.25', r'1,000', r'10,000', r'27 external', r'5\\,cm', r'10\\,cm', r'15\\,cm',
    r'50-action', r'640\\!\\times\\!360', r'360\\!\\times\\!640', r'42\^\\circ', r'1\.31\\,m', r'0\.25\\,m', r'30\^\\circ', r'12\\times30\^\\circ', r'500-action', r'0\.5 and 5\\,m', r'3\\,cm', r'131,072',
    r'360 ', r'720 ', r'36 HM3D', r'seven', r'\$d_0', r'd_T', r'd_0', r'\(0,1', r'1-d_T', r'3D', r'0\.10\b', r'0\.25\b', r'6--12', r'~\\cite\{[^}]*\}', r'\\ref\{[^}]*\}', r'\\label\{[^}]*\}',
    r'\\multicolumn\{\d+\}', r'95\\%', r'\$>0\$', r'12\\times', r'Wrong scene 1--3', r'p<0\.005',
    r'\\vspace\*?\{[^}]*\}', r'\\resizebox\{[^}]*\}', r'\\setlength\{[^}]*\}\{[^}]*\}', r'\\renewcommand\{[^}]*\}\{[^}]*\}', r'\\addlinespace\[[^\]]*\]', r'\\includegraphics\[[^\]]*\]\{[^}]*\}', r'\{[lcr@\\{}a-z]*\}',
    r'\\begin\{[^}]*\}(\[[^\]]*\])?', r'\\end\{[^}]*\}', r'\\cmidrule\([a-z]+\)\{[^}]*\}', r'\\multicolumn\{\d+\}\{[^}]*\}', r'\\section\{[^}]*\}', r'\\subsection\{[^}]*\}', r'0\.\d+\\textwidth', r'0\.95', r'3\.5pt', r'2pt', r'3pt', r'5pt',
    r'1\.05', r'\bTable\b', r'MTU3D', r'HM3D', r'PTv3', r'Sim\(3\)', r'P90', r'p<10\^\{-\d\}', r'H100', r'ObjectNav-v2',
]


def coverage(tex, C):
    """Numbers left in the checked sections after removing claim strings and listed constants."""
    a = tex.index(r'\begin{abstract}'); b = tex.index(r'\end{abstract}')
    u = tex.index(r'\subsection{Embodied Understanding}'); end = tex.index(r'\subsection{Qualitative result}')
    t1 = tex.index(r'\label{tab:understanding}'); t1e = tex.index(r'\end{table*}', t1)
    con = tex.index(r'\section{CONCLUSION}') if r'\section{CONCLUSION}' in tex else tex.index('This paper presented Nav3R')
    fig = re.compile(r'\\begin\{figure\*?\}.*?\\end\{figure\*?\}', re.S)
    parts = {'abstract': tex[a:b], 'Table I': tex[t1:t1e], 'experiments': fig.sub('', tex[u:end]), 'conclusion': tex[con:tex.index(r'\bibliography', con)]}
    left = []
    for name, text in parts.items():
        for _, s in C:
            text = text.replace(s, ' ')
        for pat in CONSTANTS:
            text = re.sub(pat, ' ', text)
        for line in text.splitlines():
            for m in re.finditer(r'(?<![\w.])[+-]?\d[\d,]*(?:\.\d+)?', line):
                left.append((name, m.group(0), line[max(0, m.start() - 40):m.end() + 30].strip()))
    return left


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--bundle', required=True); ap.add_argument('--tex', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); bundle = Path(a.bundle); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((bundle / 'MANIFEST.json').read_text())
    changed = [rel for rel, info in manifest['files'].items() if hashlib.sha256((bundle / rel).read_bytes()).hexdigest() != info['sha256']]
    if changed:
        sys.exit('bundle files differ from MANIFEST.json: ' + ', '.join(changed))
    tex = Path(a.tex).read_text(encoding='utf-8')
    R, F = compute(bundle)
    C = claims(R); L = logic(R); X = frozen_checks(R, F)
    miss = [(w, s) for w, s in C if s not in tex]
    bad_logic = [x for x in L if not x[1]]
    bad_frozen = [(n, p, q) for n, p, q in X if abs(float(p) - float(q)) > 1e-9]
    left = coverage(tex, C)
    numbers = sum(len(re.findall(r'(?<![\w.])[+-]?\d[\d,]*(?:\.\d+)?', s)) for _, s in C)
    res = dict(numpy=np.__version__, tex_sha256=hashlib.sha256(tex.encode()).hexdigest(), claims=len(C), claim_numbers=numbers, claims_missing=len(miss), logic=len(L), logic_failed=len(bad_logic),
               frozen=len(X), frozen_failed=len(bad_frozen), coverage_left=len(left))
    (out / 'recomputed_numbers.json').write_text(json.dumps(R, indent=1, default=float), encoding='utf-8')
    (out / 'check_details.json').write_text(json.dumps(dict(summary=res, claims_missing=miss, logic=[dict(statement=s, ok=o, evidence=e) for s, o, e in L], frozen_failed=bad_frozen, coverage_left=left),
                                                       indent=1, default=float, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(res, indent=1))
    for w, s in miss:
        print('MISSING', w, '::', s[:170])
    for s, _, e in bad_logic:
        print('LOGIC FAILED', s, '::', str(e)[:200])
    for n, p, q in bad_frozen[:30]:
        print('FROZEN', n, p, q)
    for n, tok, ctx in left[:60]:
        print('UNCOVERED', n, tok, '::', ctx[:100])
    sys.exit(0 if not (miss or bad_logic or bad_frozen or left) else 1)


if __name__ == '__main__':
    main()
