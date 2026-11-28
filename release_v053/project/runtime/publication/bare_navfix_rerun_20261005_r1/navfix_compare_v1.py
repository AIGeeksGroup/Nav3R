"""PREREG_NAVFIX_RERUN_ZH.md analysis (fixed before the full run).  Read-only on records.
Per arm (navfix re-run, records of runs/<arm>_chunk*): n, std SR (success_010m: STOP & DTG < 0.10), StopSR@0.25
(STOP & final DTG <= 0.25), MTU3D SR (success_025m: DTG <= 0.25, no STOP), SPL (spl_010m), SoftSPL, final DTG.
Pairs head_q_dec-E1, p3mh_M5t09-head_q_dec, p3mh_M5t09-E1: scene-clustered paired bootstrap (10,000), 95% percentile CI.
Subsets: all 1000 | the old 983 | half0 | half1 (seed-20260919 scene halves).  Old vs new protocol per arm on the 983
(old = the published runs on the shipped navmesh; descriptive).  Validity: start snap, goal snap, initial DTG vs dataset
geodesic, navmesh audit coverage.  Usage: navfix_compare_v1.py <out.json> <out.md> [--partial]"""
import collections, glob, gzip, json, sys
from pathlib import Path
import numpy as np

P = Path(__file__).resolve().parent; R = P.parents[1]; PUB = R / 'publication'
ARMS = ['E1', 'head_q_dec', 'p3mh_M5t09']
PAIRS = [('head_q_dec', 'E1'), ('p3mh_M5t09', 'head_q_dec'), ('p3mh_M5t09', 'E1')]
OLD = {'E1': [PUB / 'bare_e1_full983_20260918_r1/runs/*'],
       'head_q_dec': [PUB / 'bare_decision_override_20260920_r1/runs/head_q_dec_chunk*', PUB / 'bare_p1_point_proposals_half0_20260920_r1/runs/head_q_dec_chunk*'],
       'p3mh_M5t09': [PUB / 'bare_p3mh_M5t09_half1_20261001_r1/runs/p3mh_M5t09_chunk*', PUB / 'bare_p3mh_M5t09_half0_20261002_r1/runs/p3mh_M5t09_chunk*']}
PARAMS = PUB / 'bare_analysis4_stop_rules_offline_20260919_r1/params_half0.json'
METRICS = ('std', 'stop025', 'mtu3d025', 'spl', 'softspl')


def load(globs):
    out = {}
    for g in globs:
        for f in glob.glob(str(g) + '/rollout/records_*.jsonl'):
            for l in open(f):
                if l.strip() and l.endswith('\n'):
                    r = json.loads(l)
                    if r.get('status') == 'complete':
                        out.setdefault(r['identity_sha256'], r)
    return out


def metrics(r):
    d = float(r['final_dtg_m']); stop = bool(r.get('stop_called'))
    # computed from final DTG / STOP so that old (09-18..10-02) and new records use identical definitions
    return dict(std=float(stop and d < 0.10), stop025=float(stop and d <= 0.25), mtu3d025=float(d <= 0.25), spl=float(r.get('spl_010m', r.get('spl', 0.0)) or 0.0),
                softspl=float(r.get('soft_spl') or 0.0), dtg=d)


def boot(scenes, d, n=10000, seed=20261005):
    by = collections.defaultdict(list)
    for s, v in zip(scenes, d):
        by[s].append(v)
    keys = sorted(by); arrs = [np.asarray(by[k], float) for k in keys]; rng = np.random.default_rng(seed); out = np.empty(n)
    for i in range(n):
        out[i] = np.concatenate([arrs[j] for j in rng.integers(0, len(keys), len(keys))]).mean()
    return [round(100 * float(np.mean(d)), 2), round(100 * float(np.percentile(out, 2.5)), 2), round(100 * float(np.percentile(out, 97.5)), 2)]


def main():
    out_json, out_md = sys.argv[1], sys.argv[2]; partial = '--partial' in sys.argv
    sel = json.loads((P / 'selection1000.json').read_text())['episodes']; meta = {e['identity_sha256']: e for e in sel}
    params = json.loads(PARAMS.read_text()); h0, h1 = set(params['half0_scenes']), set(params['half1_scenes'])
    new = {a: load([P / f'runs/{a}_chunk*']) for a in ARMS}
    common = sorted(set.intersection(*[set(new[a]) for a in ARMS]))
    subsets = {'all': common, 'old983': [i for i in common if meta[i]['in_selection983']], 'half0': [i for i in common if meta[i]['scene_id'] in h0],
               'half1': [i for i in common if meta[i]['scene_id'] in h1], 'new17': [i for i in common if not meta[i]['in_selection983']]}
    res = dict(partial=partial, n_done={a: len(new[a]) for a in ARMS}, n_common=len(common), arms={}, pairs={}, old_vs_new={}, validity={})
    for name, ids in subsets.items():
        if not ids:
            continue
        res['arms'][name] = {a: dict(n=len(ids), **{m: round(100 * float(np.mean([metrics(new[a][i])[m] for i in ids])), 2) for m in METRICS},
                                     dtg_median=round(float(np.median([metrics(new[a][i])['dtg'] for i in ids])), 3)) for a in ARMS}
        scenes = [meta[i]['scene_id'] for i in ids]
        res['pairs'][name] = {f'{x}-{y}': {m: boot(scenes, np.array([metrics(new[x][i])[m] - metrics(new[y][i])[m] for i in ids])) for m in ('std', 'stop025', 'mtu3d025', 'spl')}
                              for x, y in PAIRS}
    for a in ARMS:
        old = load(OLD[a]); ids = [i for i in common if i in old]
        if ids:
            scenes = [meta[i]['scene_id'] for i in ids]
            res['old_vs_new'][a] = dict(n=len(ids), **{m: dict(old=round(100 * float(np.mean([metrics(old[i])[m] for i in ids])), 2),
                                                               new=round(100 * float(np.mean([metrics(new[a][i])[m] for i in ids])), 2),
                                                               delta=boot(scenes, np.array([metrics(new[a][i])[m] - metrics(old[i])[m] for i in ids]), n=2000))
                                                         for m in ('std', 'stop025', 'mtu3d025', 'spl')})
    # validity
    cache = {}
    for a in ARMS:
        rows = list(new[a].values()); geo_ok = 0; n_geo = 0
        for r in rows:
            e = meta[r['identity_sha256']]
            if e['content_path'] not in cache:
                cache = {e['content_path']: json.loads(gzip.open(e['content_path'], 'rt').read())}
            ds = float(cache[e['content_path']]['episodes'][e['episode_index']]['info']['geodesic_distance'])
            n_geo += 1; geo_ok += abs(float(r['initial_dtg_m']) - ds) <= 0.02
        res['validity'][a] = dict(n=len(rows), start_snap_max=max(float(r['official_start_navmesh_snap_distance_m']) for r in rows) if rows else None,
                                  goal_snap_max=max(float(r['official_goal_navmesh_snap_distance_max_m']) for r in rows) if rows else None,
                                  initial_dtg_match_le_2cm=round(geo_ok / max(1, n_geo), 4),
                                  aligned_viewpoints_all=all(int(r['navmesh_aligned_official_goal_viewpoint_count']) == int(r['official_goal_viewpoint_count']) for r in rows))
    audits = [json.loads(l) for f in P.glob('runs/*_chunk*/navfix_navmesh_audit.jsonl') for l in open(f) if l.endswith('\n')]
    res['validity']['navmesh_audit_rows'] = len(audits)
    json.dump(res, open(out_json, 'w'), indent=1)
    L = ['# Navmesh-protocol re-run (PREREG_NAVFIX_RERUN_ZH.md)%s' % (' -- PARTIAL' if partial else ''), '',
         'done per arm: %s; common episodes: %d' % (res['n_done'], len(common)), '']
    for name in subsets:
        if name not in res['arms']:
            continue
        L += ['## %s (n %d)' % (name, res['arms'][name]['E1']['n']), '', '| arm | std SR | StopSR@0.25 | MTU3D SR (no stop) | SPL | SoftSPL | median final DTG |', '|---|---|---|---|---|---|---|']
        for a in ARMS:
            s = res['arms'][name][a]
            L.append('| %s | %.2f | %.2f | %.2f | %.2f | %.2f | %.3f |' % (a, s['std'], s['stop025'], s['mtu3d025'], s['spl'], s['softspl'], s['dtg_median']))
        L += ['', '| pair | std SR | StopSR@0.25 | MTU3D SR | SPL |', '|---|---|---|---|---|']
        for k, p in res['pairs'][name].items():
            f = lambda m: '%+.2f [%+.2f, %+.2f]' % tuple(p[m])
            L.append('| %s | %s | %s | %s | %s |' % (k, f('std'), f('stop025'), f('mtu3d025'), f('spl')))
        L.append('')
    L += ['## old protocol (shipped navmesh) vs new, same arm, paired', '', '| arm | n | std SR old -> new (delta) | StopSR@0.25 old -> new | MTU3D SR old -> new |', '|---|---|---|---|---|']
    for a, s in res['old_vs_new'].items():
        g = lambda m: '%.2f -> %.2f (%+.2f [%+.2f, %+.2f])' % (s[m]['old'], s[m]['new'], *s[m]['delta'])
        L.append('| %s | %d | %s | %s | %s |' % (a, s['n'], g('std'), g('stop025'), g('mtu3d025')))
    L += ['', '## validity', '', '```', json.dumps(res['validity'], indent=1), '```']
    Path(out_md).write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
