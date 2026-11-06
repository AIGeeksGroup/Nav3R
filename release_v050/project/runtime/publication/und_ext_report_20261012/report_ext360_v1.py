"""EXT360 combined report (PREREG_UND_FIXEDSTATE_EXT360_ZH.md / PREREG_ACTIVE_EXT360_ZH.md, sections 5).
Read-only on all inputs; writes only into --out (must not exist).
  * fixed-state primary (new 360 episodes): read from the frozen scorer's summary.json AND recomputed here (asserted equal);
    + scene sign-flip p; pooled old 180 + new 360 with the same scene-multinomial bootstrap.
  * active primary (new 360 pairs): read from object_choice_review_r2/summary.json AND recomputed here (asserted equal);
    + scene sign-flip p; pooled old 36 + new 360 with the same scene-cluster bootstrap; secondaries copied from the summaries.
  * navigation primary p from the c1000 analysis; Holm over the 3 primary hypotheses.
  * navigation reproducibility: active-run nav outcomes vs the production closed-loop records of the same identities.
Usage: report_ext360_v1.py --out DIR [--fix-new DIR] [--act-new DIR] [--self-test]"""
import argparse, collections, glob, json, sys
from pathlib import Path
import numpy as np

PUB = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
FIX_OLD = PUB / 'bare_understanding_actual_clusters_20261011_r1/scores_actual_r1'
FIX_NEW = PUB / 'bare_understanding_actual_clusters_ext360_20261011_r1/scores_actual_r1'
ACT_OLD = PUB / 'bare_active_osg_e1p1_20261011_r1'
ACT_NEW = PUB / 'bare_active_osg_ext360_20261011_r1'
NAV = PUB / 'bare_redo_closedloop_c1000_e1p1_20261011_r1/analysis_c1000/final_c1000.json'
PROD = {'E1': [PUB / 'bare_redo_closedloop_20261007_r1/runs/E1_chunk*/rollout/records_*.jsonl', PUB / 'bare_redo_closedloop_c1000_E1_20261011_r1/runs/E1_chunk*/rollout/records_*.jsonl'],
        'e1p1': [PUB / 'bare_redo_closedloop_e1p1_20261008_r1/runs/e1p1_chunk*/rollout/records_*.jsonl', PUB / 'bare_redo_closedloop_c1000_e1p1_20261011_r1/runs/e1p1_chunk*/rollout/records_*.jsonl']}
FLIP_N, SEED = 200000, 20261007


def signflip(diff, scenes, n=FLIP_N, seed=SEED):
    by = collections.defaultdict(float)
    for d, s in zip(diff, scenes): by[s] += d
    sums = np.asarray(list(by.values())); obs = abs(sums.sum()); rng = np.random.default_rng(seed); hits = 0; done = 0
    while done < n:
        m = min(20000, n - done); hits += int((np.abs(rng.choice([-1.0, 1.0], size=(m, len(sums))) @ sums) >= obs - 1e-12).sum()); done += m
    return hits / n


# ---------------- fixed-state ----------------
FUNCS = {'overlap': lambda d: d['overlap'], 'success25': lambda d: float(d['overlap'] > .25), 'success50': lambda d: float(d['overlap'] > .5),
         'precision': lambda d: d['precision'], 'recall': lambda d: d['recall']}


def fix_rows(d):
    return [json.loads(l) for l in open(Path(d) / 'state_scores.jsonl') if l.strip()]


def fix_stat(rows, radius='0.1', scope='category', name='overlap'):
    """identical to score_actual.py: visible states, scenes sorted, multinomial(36) weights rng(42), ratio estimator."""
    vis = [r for r in rows if r['visible']]; scenes = sorted({r['scene'] for r in rows}); f = FUNCS[name]
    counts = np.array([sum(r['scene'] == s for r in vis) for s in scenes])
    w = np.random.default_rng(42).multinomial(len(scenes), np.ones(len(scenes)) / len(scenes), size=10000)
    totals = np.array([[sum(f(r['metrics'][radius][arm][scope]) for r in vis if r['scene'] == s) for arm in ['baseline', 'point']] for s in scenes])
    v = totals.sum(0) / counts.sum(); rep = (w @ totals) / (w @ counts)[:, None]
    diff = [f(r['metrics'][radius]['point'][scope]) - f(r['metrics'][radius]['baseline'][scope]) for r in vis]
    return dict(n_states=len(vis), n_episodes=len({r['identity'] for r in rows}), scenes=len(scenes), baseline=float(v[0]), point=float(v[1]), difference=float(v[1] - v[0]),
                ci95=np.quantile(rep[:, 1] - rep[:, 0], [.025, .975]).tolist(), rescue=None, signflip_p=None, _diff=diff, _scenes=[r['scene'] for r in vis])


def fixed_block(new_dir, old_dir):
    new, old = fix_rows(new_dir), fix_rows(old_dir)
    assert not ({r['identity'] for r in new} & {r['identity'] for r in old}), 'new and old fixed-state episodes overlap'
    summ = json.loads((Path(new_dir) / 'summary.json').read_text())
    out = dict(primary=None, secondary={}, pooled={}, per_stage={}, per_category={})
    for radius in ('0.05', '0.1', '0.15'):
        for scope in ('category', 'instance'):
            for name in FUNCS:
                s = fix_stat(new, radius, scope, name); ref = summ['radii'][radius][scope][name]
                assert abs(s['difference'] - ref['difference']) < 1e-12 and np.allclose(s['ci95'], ref['ci95'], atol=1e-12), ('recompute != frozen scorer', radius, scope, name)
                key = f'{scope}/{name}@{radius}'
                if key == 'category/overlap@0.1':
                    s['signflip_p'] = signflip(s['_diff'], s['_scenes']); out['primary'] = {k: v for k, v in s.items() if not k.startswith('_')}
                else:
                    out['secondary'][key] = {k: v for k, v in s.items() if not k.startswith('_')}
                if radius == '0.1':
                    p = fix_stat(old + new, radius, scope, name); out['pooled'][f'{scope}/{name}@0.1'] = {k: v for k, v in p.items() if not k.startswith('_')}
    vis = [r for r in new if r['visible']]
    for cat in sorted({r['category'] for r in vis}):
        rr = [r for r in vis if r['category'] == cat]
        out['per_category'][cat] = dict(n=len(rr), **{arm: float(np.mean([r['metrics']['0.1'][arm]['category']['overlap'] for r in rr])) for arm in ('baseline', 'point')})
    return out


# ---------------- active ----------------
def act_rows(pkg):
    rows = json.loads((Path(pkg) / 'object_choice_review_r2/per_episode.json').read_text())
    by = {(r['arm'], r['identity']): r for r in rows}
    ids = sorted({r['identity'] for r in rows}); assert all(('E1', i) in by and ('e1p1', i) in by for i in ids)
    return by, ids


def act_vec(by, ids, radius='0.1', key='category_correct', same_state=False):
    if same_state:
        a = [float(by['e1p1', i]['radii'][radius]['native'][key]) for i in ids]
    else:
        a = [float(by['E1', i]['radii'][radius]['deployed'][key]) for i in ids]
    b = [float(by['e1p1', i]['radii'][radius]['deployed'][key]) for i in ids]
    return np.array(a), np.array(b), [by['E1', i]['scene'] for i in ids]


def act_ci(diff, scenes, seed=42, n=10000):
    """== ext360_common.ci95: scenes in order of first appearance, integers(0,S,(n,S)), scene-pooled paired difference."""
    order = list(dict.fromkeys(scenes)); pos = {s: k for k, s in enumerate(order)}
    sums = np.zeros(len(order)); cnt = np.zeros(len(order))
    for d, s in zip(diff, scenes): sums[pos[s]] += d; cnt[pos[s]] += 1
    ix = np.random.default_rng(seed).integers(0, len(order), (n, len(order)))
    rep = (sums / cnt)[ix].mean(1) if np.all(cnt == cnt[0]) else sums[ix].sum(1) / cnt[ix].sum(1)
    return np.quantile(rep, [.025, .975]).tolist()


def act_stat(by, ids, radius='0.1', key='category_correct', same_state=False, order_ids=None):
    a, b, sc = act_vec(by, ids, radius, key, same_state); d = b - a
    return dict(n=len(ids), baseline=float(a.mean()), point=float(b.mean()), difference=float(d.mean()), ci95=act_ci(d, sc),
                rescue=int(((a == 0) & (b == 1)).sum()), harm=int(((a == 1) & (b == 0)).sum()), signflip_p=signflip(d, sc))


def active_block(new_pkg, old_pkg):
    by, ids = act_rows(new_pkg); obyy, oids = act_rows(old_pkg)
    assert not (set(ids) & set(oids)), 'new and old active episodes overlap'
    sel = json.loads((Path(new_pkg) / 'selection360.json').read_text())['episodes']; order = [e['identity_sha256'] for e in sel if e['identity_sha256'] in set(ids)]
    assert len(order) == len(ids)
    summ = json.loads((Path(new_pkg) / 'object_choice_review_r2/summary.json').read_text())
    out = dict(primary=None, secondary={}, pooled={}, per_category={}, frozen_summaries={})
    keys = list(summ['radii']['0.1'].keys())
    for radius in ('0.05', '0.1', '0.15'):
        for key in keys:
            if key not in ('category_correct', 'majority_supported_correct', 'eligible_instance_correct'):
                continue
            s = act_stat(by, order, radius, key); ref = summ['radii'][radius][key]
            assert abs(s['difference'] - ref['difference']) < 1e-12 and np.allclose(s['ci95'], ref['ci95'], atol=1e-12), ('recompute != frozen', radius, key, s, ref)
            if (radius, key) == ('0.1', 'category_correct'):
                out['primary'] = s
            else:
                out['secondary'][f'{key}@{radius}'] = s
            out['secondary'][f'same_state/{key}@{radius}'] = act_stat(by, order, radius, key, same_state=True)
    pby = dict(obyy); pby.update(by)
    out['pooled']['category_correct@0.1'] = act_stat(pby, oids + order, '0.1', 'category_correct')
    cats = collections.defaultdict(list)
    for i in order: cats[by['E1', i]['category']].append(i)
    out['per_category'] = {c: dict(n=len(v), baseline=int(sum(by['E1', i]['radii']['0.1']['deployed']['category_correct'] for i in v)),
                                   point=int(sum(by['e1p1', i]['radii']['0.1']['deployed']['category_correct'] for i in v))) for c, v in sorted(cats.items())}
    for name, rel in (('original_osg_summary_r1', 'summary_r1/summary.json'), ('identity_match_r1', 'identity_match_r1/summary.json')):
        p = Path(new_pkg) / rel
        out['frozen_summaries'][name] = json.loads(p.read_text()) if p.exists() else None
    return out


def records(pattern_list):
    out = {}
    for pat in pattern_list:
        for f in sorted(glob.glob(str(pat))):
            for l in open(f):
                if l.endswith('\n') and l.strip():
                    r = json.loads(l)
                    if r.get('status') == 'complete': out.setdefault(r['identity_sha256'], r)
    return out


def acts(r):
    return [a.get('action') if isinstance(a, dict) else a for a in r['action_trace']]


def nav_repro(new_pkg):
    out = {}
    for arm in ('E1', 'e1p1'):
        act = records([Path(new_pkg) / arm / 'runs/*/rollout/records_*.jsonl']); prod = records(PROD[arm])
        common = sorted(set(act) & set(prod))
        out[arm] = dict(active_routes=len(act), matched_in_production=len(common),
                        success_equal=sum(act[i]['success_010m'] == prod[i]['success_010m'] for i in common),
                        steps_equal=sum(act[i]['steps'] == prod[i]['steps'] for i in common),
                        actions_identical=sum(acts(act[i]) == acts(prod[i]) for i in common),
                        active_success=float(np.mean([act[i]['success_010m'] for i in act])) if act else None)
    return out


def holm(ps):
    order = sorted(range(len(ps)), key=lambda k: ps[k]); m = len(ps); adj = [0.0] * m; run = 0.0
    for r, k in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[k])); adj[k] = run
    return adj


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--fix-new', default=str(FIX_NEW)); ap.add_argument('--act-new', default=str(ACT_NEW))
    ap.add_argument('--fix-old', default=str(FIX_OLD)); ap.add_argument('--act-old', default=str(ACT_OLD)); ap.add_argument('--self-test', action='store_true')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=False, exist_ok=False)
    res = dict(inputs=vars(a))
    if a.self_test:
        # code test only: old data in the "new" slot (no overlap check possible) -> must reproduce the original numbers
        fs = fix_stat(fix_rows(a.fix_old)); res['self_test_fixed'] = {k: v for k, v in fs.items() if not k.startswith('_')}
        by, ids = act_rows(a.act_old)
        sel = json.loads((Path(a.act_old) / 'selection36.json').read_text())['episodes']; order = [e['identity_sha256'] for e in sel]
        res['self_test_active'] = act_stat(by, order)
        (out / 'self_test.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1)); return
    res['fixed_state'] = fixed_block(a.fix_new, a.fix_old)
    res['active'] = active_block(a.act_new, a.act_old)
    nav = json.loads(NAV.read_text()); pn = nav['primary']['e1p1-E1']
    res['navigation'] = dict(n_paired=nav['n_paired'], std_sr_boot=pn['boot'], signflip_p=pn['signflip_p'])
    ps = [res['navigation']['signflip_p'], res['fixed_state']['primary']['signflip_p'], res['active']['primary']['signflip_p']]
    res['holm'] = dict(hypotheses=['navigation std SR@0.10 (1000 pairs)', 'fixed-state category overlap@0.1 (new 360)', 'active category_correct@0.1 (new 360)'],
                       raw_p=ps, holm_p=holm(ps))
    res['nav_reproducibility'] = nav_repro(a.act_new)
    res['decisions'] = dict(fixed_state_replicated=res['fixed_state']['primary']['ci95'][0] > 0, active_replicated=res['active']['primary']['ci95'][0] > 0)
    (out / 'report_ext360.json').write_text(json.dumps(res, indent=1)); print(json.dumps({k: res[k] for k in ('navigation', 'holm', 'decisions')}, indent=1))
    print('fixed primary', json.dumps(res['fixed_state']['primary'])); print('active primary', json.dumps(res['active']['primary']))


if __name__ == '__main__':
    main()
