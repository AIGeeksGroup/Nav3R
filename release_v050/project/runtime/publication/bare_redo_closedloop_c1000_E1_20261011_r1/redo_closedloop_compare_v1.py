"""PREREG_REDO_CLOSEDLOOP analysis (fixed before the full run; read-only on records).  Derived from
bare_depthspin_rerun_20261006_r1/depthspin_compare_v1.py (same metric definitions, bootstrap and sign-flip code).
Arms (this package, runs/<arm>_chunk*): E1, head_q_dec, p3mh.  Per arm: n, std SR (STOP & final DTG to the view points
< 0.10 m), StopSR@0.25 (STOP & DTG <= 0.25), MTU3D SR (DTG <= 0.25, no STOP), SPL (spl_010m), SoftSPL, median final DTG,
mean steps / decisions / spins.
PRIMARY contrasts (both on std SR@0.10, all 1000 episodes): p3mh - head_q_dec and head_q_dec - E1.  Secondary metrics for
every pair: StopSR@0.25, SPL, MTU3D SR; p3mh - E1 reported as secondary.  Paired, scene-clustered bootstrap (10,000, 95 %
percentile CI, seed 20261007) + scene sign-flip test (200,000 random flips, two-sided).
Subsets: all | half0 | half1 (bare_analysis4_stop_rules_offline_20260919_r1/params_half0.json, sha pinned).  NOTE: in the
redo every parameter is selected on TRAIN, so half0 / half1 are no longer selection / dev halves; they are reported only for
continuity with the earlier closed loops.
Old (depthspin re-run, bare_depthspin_rerun_20261006_r1, OLD components) vs new per arm on the same identities: descriptive
(paired bootstrap CI, no test).  Per-category SR: descriptive.
Usage: redo_closedloop_compare_v1.py <out.json> <out.md> [--validation validate.json] [--partial] [--runs GLOB] [--allow-placeholder]
  final mode (no --partial) requires a passing production validation json for the same components sha and 1000 common episodes."""
import collections, glob, hashlib, json, sys
from pathlib import Path
import numpy as np

P = Path(__file__).resolve().parent; R = P.parents[1]; PUB = R / 'publication'
ARMS = ['E1', 'head_q_dec', 'p3mh']
PRIMARY = [('p3mh', 'head_q_dec'), ('head_q_dec', 'E1')]
PAIRS = PRIMARY + [('p3mh', 'E1')]
OLD_PKG = PUB / 'bare_depthspin_rerun_20261006_r1'
OLD_ARM = {'E1': 'E1', 'head_q_dec': 'head_q_dec', 'p3mh': 'p3mh_M5t09'}
PARAMS = PUB / 'bare_analysis4_stop_rules_offline_20260919_r1/params_half0.json'
PARAMS_SHA = 'd773a9241b6f37a5841d843b03159f620ee3c8e3b83ef788e7fc14f12c15379d'
METRICS = ('std', 'stop025', 'mtu3d025', 'spl', 'softspl')
PAIR_METRICS = ('std', 'stop025', 'spl', 'mtu3d025')
BOOT_N, FLIP_N, SEED = 10000, 200000, 20261007


def load(pattern, arm_of, want_sha=None, skipped=None):
    out = {a: {} for a in set(arm_of.values())}; dup = collections.Counter(); succ_mismatch = 0
    for f in sorted(glob.glob(pattern)):
        run = Path(f).parents[1]
        lj = json.loads((run / 'launch.json').read_text()); arm = arm_of.get(lj['arm'])
        if arm is None: continue
        if want_sha is not None and lj.get('components', {}).get('sha256') != want_sha:
            skipped.add(run.name); continue
        for l in open(f):
            if l.strip() and l.endswith('\n'):
                r = json.loads(l)
                if r.get('status') != 'complete': continue
                if r['identity_sha256'] in out[arm]: dup[arm] += 1; continue
                d = float(r['final_dtg_m']); s = bool(r.get('stop_called'))
                if 'success_010m' in r and r['success_010m'] is not None and bool(r['success_010m']) != (s and d < 0.10): succ_mismatch += 1
                out[arm][r['identity_sha256']] = dict(d=d, stop=s, spl=float(r.get('spl_010m') or 0.0), soft=float(r.get('soft_spl') or 0.0), steps=int(r['steps']),
                                                      dec=int(r.get('decision_count') or 0), spins=int((r.get('nav3r_protocol') or {}).get('spins_completed') or 0),
                                                      cat=r['object_category'], comp=(r.get('nav3r_component_sha256') or {}).get('components_sha256'))
    assert not dup, ('duplicate complete records', dict(dup))
    return out, succ_mismatch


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
    while done < n:  # chunked: 200,000 x n_scenes doubles at once is ~0.6 GB
        m = min(20000, n - done); flips = rng.choice([-1.0, 1.0], size=(m, len(sums)))
        hits += int((np.abs(flips @ sums) >= obs - 1e-12).sum()); done += m
    return round(hits / n, 5)


def main():
    out_json, out_md = sys.argv[1], sys.argv[2]; partial = '--partial' in sys.argv
    pat = sys.argv[sys.argv.index('--runs') + 1] if '--runs' in sys.argv else 'runs/*_chunk*'
    c = json.loads((P / 'package_config.json').read_text())
    if c['components']['placeholder']:
        assert '--allow-placeholder' in sys.argv, 'placeholder (OLD) components: analysis only as a code test (--allow-placeholder)'
    val = None
    if '--validation' in sys.argv:
        val = json.loads(Path(sys.argv[sys.argv.index('--validation') + 1]).read_text())
        assert val['ok'] and val['components']['sha256'] == c['components']['sha256'], 'validation json failed or for other components'
    if not partial:
        assert val is not None and not val['smoke'] and val['pattern'] == 'runs/*_chunk*', 'final analysis needs a passing production validation json'
    assert hashlib.sha256(PARAMS.read_bytes()).hexdigest() == PARAMS_SHA, 'params_half0.json changed'
    own_ok = hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == c['analysis_sha256'].get(Path(__file__).name)
    assert partial or own_ok, 'analysis script differs from the version pinned at setup (analysis_sha256)'
    sel = json.loads((P / 'selection1000.json').read_text())['episodes']; meta = {e['identity_sha256']: e for e in sel}
    params = json.loads(PARAMS.read_text()); h0, h1 = set(params['half0_scenes']), set(params['half1_scenes'])
    skipped = set()
    new, mism = load(str(P / pat / 'rollout/records_*.jsonl'), {a: a for a in ARMS}, want_sha=c['components']['sha256'], skipped=skipped)
    assert partial or not skipped, ('production runs of other components', sorted(skipped)[:5])
    comps = {a: sorted({v['comp'] for v in new[a].values()}, key=str) for a in ARMS}
    assert all(x == [c['components']['sha256']] for x in comps.values() if x), ('records from other components', comps)
    old, _ = load(str(OLD_PKG / 'runs/*_chunk*/rollout/records_*.jsonl'), {v: k for k, v in OLD_ARM.items()})
    common = sorted(set.intersection(*[set(new[a]) for a in ARMS]))
    if not partial:
        assert len(common) == 1000, f'{len(common)} common episodes (need 1000)'
    subsets = {'all': common, 'half0': [i for i in common if meta[i]['scene_id'] in h0], 'half1': [i for i in common if meta[i]['scene_id'] in h1]}
    res = dict(partial=partial, runs=pat, components=c['components']['summary'], components_status=c['components']['status'],
               analysis_sha_matches_setup=own_ok, n_done={a: len(new[a]) for a in ARMS}, n_common=len(common), success_field_mismatches=mism, skipped_runs_other_components=sorted(skipped), arms={}, pairs={}, primary={}, old_vs_new={}, per_category={},
               notes=['half0/half1 = seed-20260919 scene halves kept for continuity; all redo parameters were selected on TRAIN, so neither half is a selection or dev half',
                      'primary: p3mh - head_q_dec and head_q_dec - E1 on std SR@0.10 over all common episodes; everything else secondary / descriptive'],
               validation=None if val is None else dict(ok=val['ok'], records=val['records'], diag=val.get('diag')))
    for name, ids in subsets.items():
        if not ids: continue
        res['arms'][name] = {a: dict(n=len(ids), **{m: round(100 * float(np.mean([metrics(new[a][i])[m] for i in ids])), 2) for m in METRICS},
                                     dtg_median=round(float(np.median([new[a][i]['d'] for i in ids])), 3),
                                     steps_mean=round(float(np.mean([new[a][i]['steps'] for i in ids])), 1),
                                     decisions_mean=round(float(np.mean([new[a][i]['dec'] for i in ids])), 2),
                                     spins_mean=round(float(np.mean([new[a][i]['spins'] for i in ids])), 2)) for a in ARMS}
        scenes = [meta[i]['scene_id'] for i in ids]
        res['pairs'][name] = {f'{x}-{y}': {m: dict(boot=boot(scenes, np.array([metrics(new[x][i])[m] - metrics(new[y][i])[m] for i in ids])),
                                                    signflip_p=signflip(scenes, np.array([metrics(new[x][i])[m] - metrics(new[y][i])[m] for i in ids])))
                                           for m in PAIR_METRICS} for x, y in PAIRS}
    if 'all' in res['pairs']:
        res['primary'] = {f'{x}-{y}': dict(metric='std SR@0.10', **res['pairs']['all'][f'{x}-{y}']['std']) for x, y in PRIMARY}
    for a in ARMS:
        ids = [i for i in common if i in old[a]]
        if not ids: continue
        scenes = [meta[i]['scene_id'] for i in ids]
        res['old_vs_new'][a] = dict(old_arm=OLD_ARM[a], n=len(ids), **{m: dict(old_depthspin=round(100 * float(np.mean([metrics(old[a][i])[m] for i in ids])), 2),
                                                                               new=round(100 * float(np.mean([metrics(new[a][i])[m] for i in ids])), 2),
                                                                               delta=boot(scenes, np.array([metrics(new[a][i])[m] - metrics(old[a][i])[m] for i in ids])))
                                                                        for m in ('std', 'stop025', 'mtu3d025', 'spl')},
                                    steps_old=round(float(np.mean([old[a][i]['steps'] for i in ids])), 1), steps_new=round(float(np.mean([new[a][i]['steps'] for i in ids])), 1),
                                    decisions_old=round(float(np.mean([old[a][i]['dec'] for i in ids])), 2), decisions_new=round(float(np.mean([new[a][i]['dec'] for i in ids])), 2))
        cats = collections.defaultdict(list)
        for i in common: cats[new[a][i]['cat']].append(i)
        res['per_category'][a] = {k: dict(n=len(v), std=round(100 * float(np.mean([metrics(new[a][i])['std'] for i in v])), 1),
                                          std_old=round(100 * float(np.mean([metrics(old[a][i])['std'] for i in v if i in old[a]])), 1) if any(i in old[a] for i in v) else None)
                                  for k, v in sorted(cats.items())}
    Path(out_json).write_text(json.dumps(res, indent=1))
    L = [f"# REDO closed-loop analysis ({'PARTIAL' if partial else 'final'}; components {c['components']['status']} {c['components']['sha256'][:12]})", '',
         f"n_done {res['n_done']} common {res['n_common']}; success_010m field mismatches {mism}", '', '## primary (std SR@0.10, all common episodes)', '']
    for k, v in res['primary'].items():
        L.append(f"- {k}: {v['boot'][0]} pp [{v['boot'][1]}, {v['boot'][2]}], scene sign-flip p {v['signflip_p']}")
    for name, t in res['arms'].items():
        L += ['', f'## {name}', '', '| arm | n | std SR | StopSR@0.25 | MTU3D SR | SPL | SoftSPL | DTG med | steps | decisions | spins |', '|---|---|---|---|---|---|---|---|---|---|---|']
        for a, v in t.items():
            L.append(f"| {a} | {v['n']} | {v['std']} | {v['stop025']} | {v['mtu3d025']} | {v['spl']} | {v['softspl']} | {v['dtg_median']} | {v['steps_mean']} | {v['decisions_mean']} | {v['spins_mean']} |")
        L += ['', '| pair | std [CI] (p) | StopSR@0.25 [CI] (p) | SPL [CI] (p) | MTU3D SR [CI] (p) |', '|---|---|---|---|---|']
        for k, v in res['pairs'][name].items():
            L.append(f"| {k} | " + ' | '.join(f"{v[m]['boot']} ({v[m]['signflip_p']})" for m in PAIR_METRICS) + ' |')
    L += ['', '## new (redo) vs old (depthspin re-run, old components) per arm, same identities (descriptive)', '',
          '| arm | n | std old -> new [delta CI] | StopSR@0.25 old -> new | SPL old -> new | MTU3D SR old -> new | steps | decisions |', '|---|---|---|---|---|---|---|---|']
    for a, v in res['old_vs_new'].items():
        L.append(f"| {a} | {v['n']} | {v['std']['old_depthspin']} -> {v['std']['new']} {v['std']['delta']} | {v['stop025']['old_depthspin']} -> {v['stop025']['new']} | "
                 f"{v['spl']['old_depthspin']} -> {v['spl']['new']} | {v['mtu3d025']['old_depthspin']} -> {v['mtu3d025']['new']} | {v['steps_old']} -> {v['steps_new']} | {v['decisions_old']} -> {v['decisions_new']} |")
    L += ['', '## per category std SR (new / old), descriptive', '']
    for a, t in res['per_category'].items():
        L.append(f"- {a}: " + ', '.join(f"{k} {v['std']} / {v['std_old']} (n={v['n']})" for k, v in t.items()))
    L += ['', '## notes', ''] + [f'- {x}' for x in res['notes']]
    Path(out_md).write_text('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    main()
