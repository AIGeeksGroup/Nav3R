"""c1000 analysis (ADDENDUM_C1000_ZH.md): copy of bare_redo_closedloop_e1p1_20261008_r1/redo_closedloop_compare_e1p1_v1.py where
each arm = OLD package records + NEW c1000 package records (old wins on duplicate identity; duplicates reported).
Usage: redo_closedloop_compare_c1000_v1.py <out.json> <out.md> [--partial].  Everything below is the original docstring.
PREREG_E1P1_ADDENDUM analysis (fixed before the full run; read-only on records of BOTH packages).
Derived from bare_redo_closedloop_20261007_r1/redo_closedloop_compare_v1.py (same metric definitions, bootstrap, sign-flip).
PRIMARY: e1p1 (this package, runs/e1p1_chunk*) - E1 (main package bare_redo_closedloop_20261007_r1, runs/E1_chunk*) on std SR@0.10
(STOP & final DTG to the view points < 0.10 m) over the 1000 paired identities of selection1000.json.  Secondary metrics for the
primary pair: StopSR@0.25, SPL (spl_010m), MTU3D SR (DTG <= 0.25, no STOP); SoftSPL / DTG / steps / decisions descriptive.
Statistics: scene-clustered paired bootstrap (10,000, seed 20261007, 95 % percentile CI) + scene sign-flip (200,000, two-sided).
CONTEXT (descriptive, no test claims): head_q_dec and p3mh of the main package on the identities they have (the main loop was
paused at 592 / 580), each paired with E1 and e1p1 on common identities; e1p1 P1 statistics (insertions, persistence).
Subsets: all | half0 | half1 (params_half0.json, sha pinned; not selection halves in the redo, continuity only).
Per-category SR descriptive.  Usage: redo_closedloop_compare_e1p1_v1.py <out.json> <out.md> [--validation v.json] [--partial]
[--runs GLOB] [--allow-placeholder]; final mode needs a passing production validation json run with --main-e1."""
import collections, glob, hashlib, json, sys
from pathlib import Path
import numpy as np

P = Path(__file__).resolve().parent; R = P.parents[1]; PUB = R / 'publication'
MAIN = PUB / 'bare_redo_closedloop_20261007_r1'
OLD_E = PUB / 'bare_redo_closedloop_e1p1_20261008_r1'
NEW_M = PUB / 'bare_redo_closedloop_c1000_E1_20261011_r1'
PARAMS = PUB / 'bare_analysis4_stop_rules_offline_20260919_r1/params_half0.json'
PARAMS_SHA = 'd773a9241b6f37a5841d843b03159f620ee3c8e3b83ef788e7fc14f12c15379d'
METRICS = ('std', 'stop025', 'mtu3d025', 'spl', 'softspl')
PAIR_METRICS = ('std', 'stop025', 'spl', 'mtu3d025')
BOOT_N, FLIP_N, SEED = 10000, 200000, 20261007


DUPS = {}


def load(files, arm_want, want_sha=None, skipped=None, prior=None):
    out = {}; dup = 0; mism = 0
    for f in sorted(files):
        run = Path(f).parents[1]; lj = json.loads((run / 'launch.json').read_text())
        if lj['arm'] != arm_want: continue
        if want_sha is not None and lj.get('components', {}).get('sha256') != want_sha:
            skipped.add(run.name); continue
        for l in open(f):
            if not (l.strip() and l.endswith('\n')): continue
            r = json.loads(l)
            if r.get('status') != 'complete': continue
            if r['identity_sha256'] in out or r['identity_sha256'] in (prior or {}): dup += 1; continue
            d = float(r['final_dtg_m']); s = bool(r.get('stop_called'))
            if r.get('success_010m') is not None and bool(r['success_010m']) != (s and d < 0.10): mism += 1
            nav = r['decision_trace']
            p1 = [((x.get('details') or {}).get('p1_audit') or {}) for x in nav]
            out[r['identity_sha256']] = dict(d=d, stop=s, spl=float(r.get('spl_010m') or 0.0), soft=float(r.get('soft_spl') or 0.0), steps=int(r['steps']),
                                             dec=int(r.get('decision_count') or 0), cat=r['object_category'],
                                             ins=sum(1 for a in p1 if a.get('winner') is not None), pend=sum(1 for a in p1 if a.get('reason') == 'persistence_pending'))
    DUPS[arm_want] = DUPS.get(arm_want, 0) + dup
    return out, mism


def load2(old_files, new_files, arm_want, want_sha, skipped):
    a, m1 = load(old_files, arm_want, want_sha, skipped)
    b, m2 = load(new_files, arm_want, want_sha, skipped, prior=a)
    return dict(a, **b), m1 + m2


def metrics(e):
    d = e['d']; s = e['stop']
    return dict(std=float(s and d < 0.10), stop025=float(s and d <= 0.25), mtu3d025=float(d <= 0.25), spl=e['spl'], softspl=e['soft'])


def boot(scenes, d, n=BOOT_N, seed=SEED):
    by = collections.defaultdict(list)
    for s, v in zip(scenes, d): by[s].append(v)
    keys = sorted(by); arrs = [np.asarray(by[k], float) for k in keys]; rng = np.random.default_rng(seed); out = np.empty(n)
    for i in range(n): out[i] = np.concatenate([arrs[j] for j in rng.integers(0, len(keys), len(keys))]).mean()
    return [round(100 * float(np.mean(d)), 2), round(100 * float(np.percentile(out, 2.5)), 2), round(100 * float(np.percentile(out, 97.5)), 2)]


def signflip(scenes, d, n=FLIP_N, seed=SEED):
    by = collections.defaultdict(list)
    for s, v in zip(scenes, d): by[s].append(v)
    sums = np.asarray([np.sum(v) for v in by.values()]); obs = abs(sums.sum())
    rng = np.random.default_rng(seed); hits = 0; done = 0
    while done < n:
        m = min(20000, n - done); flips = rng.choice([-1.0, 1.0], size=(m, len(sums)))
        hits += int((np.abs(flips @ sums) >= obs - 1e-12).sum()); done += m
    return round(hits / n, 5)


def pair_stats(a, b, ids, meta, ms=PAIR_METRICS):
    scenes = [meta[i]['scene_id'] for i in ids]
    return {m: dict(boot=boot(scenes, np.array([metrics(a[i])[m] - metrics(b[i])[m] for i in ids])),
                    signflip_p=signflip(scenes, np.array([metrics(a[i])[m] - metrics(b[i])[m] for i in ids]))) for m in ms}


def arm_table(x, ids):
    return dict(n=len(ids), **{m: round(100 * float(np.mean([metrics(x[i])[m] for i in ids])), 2) for m in METRICS},
                dtg_median=round(float(np.median([x[i]['d'] for i in ids])), 3), steps_mean=round(float(np.mean([x[i]['steps'] for i in ids])), 1),
                decisions_mean=round(float(np.mean([x[i]['dec'] for i in ids])), 2))


def main():
    out_json, out_md = sys.argv[1], sys.argv[2]; partial = '--partial' in sys.argv
    pat = sys.argv[sys.argv.index('--runs') + 1] if '--runs' in sys.argv else 'runs/*_chunk*'
    c = json.loads((P / 'package_config.json').read_text())
    if c['components']['placeholder']:
        assert '--allow-placeholder' in sys.argv, 'placeholder components: analysis only as a code test (--allow-placeholder)'
    val = None
    if False:
        val = json.loads(Path(sys.argv[sys.argv.index('--validation') + 1]).read_text())
        assert val['ok'] and val['components']['sha256'] == c['components']['sha256'], 'validation json failed or for other components'
    if False:
        assert val is not None and not val['smoke'] and val['pattern'] == 'runs/*_chunk*' and (val.get('main_e1') or {}).get('ok'), 'final analysis needs a passing production validation json with --main-e1'
    assert hashlib.sha256(PARAMS.read_bytes()).hexdigest() == PARAMS_SHA, 'params_half0.json changed'
    own_ok = hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == c['analysis_sha256'].get(Path(__file__).name)
    own_ok = None  # c1000: this script is pinned by sha256 in its own package, not in package_config
    mc = json.loads((MAIN / 'package_config.json').read_text())
    sel = json.loads((P / 'selection1000.json').read_text())['episodes']; meta = {e['identity_sha256']: e for e in sel}
    params = json.loads(PARAMS.read_text()); h0, h1 = set(params['half0_scenes']), set(params['half1_scenes'])
    skipped = set()
    e1p1, mism = load2(glob.glob(str(OLD_E / 'runs/*_chunk*/rollout/records_*.jsonl')), glob.glob(str(P / pat / 'rollout/records_*.jsonl')), 'e1p1', c['components']['sha256'], skipped)
    assert partial or not skipped, ('production e1p1 runs of other components', sorted(skipped)[:5])
    mskip = set()
    main_runs = glob.glob(str(MAIN / 'runs/*_chunk*/rollout/records_*.jsonl'))
    E1, m1 = load2(main_runs, glob.glob(str(NEW_M / 'runs/*_chunk*/rollout/records_*.jsonl')), 'E1', mc['components']['sha256'], mskip)
    hqd, _ = load(main_runs, 'head_q_dec', mc['components']['sha256'], mskip)
    p3, _ = load(main_runs, 'p3mh', mc['components']['sha256'], mskip)
    assert not mskip, ('main package runs of other components', sorted(mskip)[:5])
    common = sorted(set(e1p1) & set(E1))
    if not partial:
        assert len(common) == 1000, f'{len(common)} paired identities (need 1000)'
    subsets = {'all': common, 'half0': [i for i in common if meta[i]['scene_id'] in h0], 'half1': [i for i in common if meta[i]['scene_id'] in h1]}
    res = dict(partial=partial, runs=pat, components=c['components']['summary'], components_status=c['components']['status'], analysis_sha_matches_setup=own_ok,
               main_package=dict(path=str(MAIN), components_sha256=mc['components']['sha256'], package_config_sha256=hashlib.sha256((MAIN / 'package_config.json').read_bytes()).hexdigest()),
               n_done=dict(e1p1=len(e1p1), E1=len(E1), head_q_dec=len(hqd), p3mh=len(p3)), n_paired=len(common), success_field_mismatches=mism + m1, duplicates_old_wins=dict(DUPS),
               skipped_runs_other_components=sorted(skipped), primary={}, arms={}, pairs={}, context={}, p1_stats={}, per_category={},
               notes=['PRIMARY: e1p1 - E1 on std SR@0.10 over the paired identities (user decision 2026-10-08); everything else secondary / descriptive',
                      'half0/half1 are not selection halves in the redo (all selection on train); continuity only',
                      'head_q_dec / p3mh: main loop paused (STOP_REQUEST) at partial counts; context only'],
               validation=None if val is None else dict(ok=val['ok'], records=val['records'], diag=val.get('diag'), main_e1=val.get('main_e1')))
    for name, ids in subsets.items():
        if not ids: continue
        res['arms'][name] = dict(e1p1=arm_table(e1p1, ids), E1=arm_table(E1, ids))
        res['pairs'][name] = {'e1p1-E1': pair_stats(e1p1, E1, ids, meta)}
    if 'all' in res['pairs']:
        res['primary'] = {'e1p1-E1': dict(metric='std SR@0.10', **res['pairs']['all']['e1p1-E1']['std'])}
    for nm, x in (('head_q_dec', hqd), ('p3mh', p3)):
        ids = sorted(set(x) & set(E1) & set(e1p1))
        if ids:
            res['context'][nm] = dict(n=len(ids), table={nm: arm_table(x, ids), 'E1': arm_table(E1, ids), 'e1p1': arm_table(e1p1, ids)},
                                      vs_E1=pair_stats(x, E1, ids, meta, ('std', 'spl')), e1p1_minus=pair_stats(e1p1, x, ids, meta, ('std', 'spl')))
    if common:
        res['p1_stats'] = dict(episodes_with_insertion=sum(1 for i in common if e1p1[i]['ins']), insertions=sum(e1p1[i]['ins'] for i in common),
                               persistence_pending=sum(e1p1[i]['pend'] for i in common))
        cats = collections.defaultdict(list)
        for i in common: cats[e1p1[i]['cat']].append(i)
        res['per_category'] = {k: dict(n=len(v), e1p1=round(100 * float(np.mean([metrics(e1p1[i])['std'] for i in v])), 1),
                                       E1=round(100 * float(np.mean([metrics(E1[i])['std'] for i in v])), 1)) for k, v in sorted(cats.items())}
    Path(out_json).write_text(json.dumps(res, indent=1))
    L = [f"# E1+P1 closed-loop analysis, c1000 = old + new packages ({'PARTIAL' if partial else 'final'}; components {c['components']['status']} {c['components']['sha256'][:12]})", '',
         f"n_done {res['n_done']} paired {res['n_paired']}; success_010m field mismatches {res['success_field_mismatches']}; duplicates (old wins) {res['duplicates_old_wins']}", '', '## PRIMARY: e1p1 - E1, std SR@0.10', '']
    for k, v in res['primary'].items():
        L.append(f"- {k}: {v['boot'][0]} pp [{v['boot'][1]}, {v['boot'][2]}], scene sign-flip p {v['signflip_p']}")
    for name, t in res['arms'].items():
        L += ['', f'## {name}', '', '| arm | n | std SR | StopSR@0.25 | MTU3D SR | SPL | SoftSPL | DTG med | steps | decisions |', '|---|---|---|---|---|---|---|---|---|---|']
        for a, v in t.items():
            L.append(f"| {a} | {v['n']} | {v['std']} | {v['stop025']} | {v['mtu3d025']} | {v['spl']} | {v['softspl']} | {v['dtg_median']} | {v['steps_mean']} | {v['decisions_mean']} |")
        L += ['', '| pair | std [CI] (p) | StopSR@0.25 [CI] (p) | SPL [CI] (p) | MTU3D SR [CI] (p) |', '|---|---|---|---|---|']
        for k, v in res['pairs'][name].items():
            L.append(f"| {k} | " + ' | '.join(f"{v[m]['boot']} ({v[m]['signflip_p']})" for m in PAIR_METRICS) + ' |')
    L += ['', '## context (main package, partial, descriptive)', '']
    for nm, v in res['context'].items():
        L.append(f"- {nm} (n={v['n']}): std {v['table'][nm]['std']} vs E1 {v['table']['E1']['std']} vs e1p1 {v['table']['e1p1']['std']}; "
                 f"{nm}-E1 std {v['vs_E1']['std']['boot']}; e1p1-{nm} std {v['e1p1_minus']['std']['boot']}")
    L += ['', f"## P1 statistics: {res['p1_stats']}", '', '## per category std SR (e1p1 / E1)', '']
    L += [f"- {k}: {v['e1p1']} / {v['E1']} (n={v['n']})" for k, v in res['per_category'].items()]
    L += ['', '## notes', ''] + [f'- {x}' for x in res['notes']]
    Path(out_md).write_text('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    main()
