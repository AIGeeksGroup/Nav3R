"""PREREG_DEPTHSPIN_RERUN_ZH.md analysis (fixed before the full run; read-only on records).
Per arm (this package, runs/<arm>_chunk*): n, std SR (STOP & DTG < 0.10), StopSR@0.25, MTU3D SR (DTG <= 0.25, no STOP),
SPL (spl_010m), SoftSPL, median final DTG, mean steps / decisions / spins.  Pairs hqd-E1, p3mh-hqd, p3mh-E1: scene-clustered
paired bootstrap (10,000, 95 % percentile CI) + scene sign-flip test (exact over 2^36 is too many -> 200,000 random flips).
Subsets: all 1000 | half0 | half1 (seed-20260919 scene halves; half0 is the M1/M2 selection half, half1 the P3 dev half).
Old (navfix re-run, bare_navfix_rerun_20261005_r1) vs new per arm on the same identities (descriptive), per-category SR.
Usage: depthspin_compare_v1.py <out.json> <out.md> [--partial]"""
import collections, glob, json, sys
from pathlib import Path
import numpy as np

P = Path(__file__).resolve().parent; R = P.parents[1]; PUB = R / 'publication'
ARMS = ['E1', 'head_q_dec', 'p3mh_M5t09']
PAIRS = [('head_q_dec', 'E1'), ('p3mh_M5t09', 'head_q_dec'), ('p3mh_M5t09', 'E1')]
OLD_PKG = PUB / 'bare_navfix_rerun_20261005_r1'
PARAMS = PUB / 'bare_analysis4_stop_rules_offline_20260919_r1/params_half0.json'
METRICS = ('std', 'stop025', 'mtu3d025', 'spl', 'softspl')


def load(pkg, arm):
    out = {}; dup = 0
    for f in sorted(glob.glob(str(pkg / f'runs/{arm}_chunk*/rollout/records_*.jsonl'))):
        for l in open(f):
            if l.strip() and l.endswith('\n'):
                r = json.loads(l)
                if r.get('status') == 'complete':
                    if r['identity_sha256'] in out: dup += 1; continue
                    out[r['identity_sha256']] = dict(d=float(r['final_dtg_m']), stop=bool(r.get('stop_called')), spl=float(r.get('spl_010m') or 0.0),
                                                     soft=float(r.get('soft_spl') or 0.0), steps=int(r['steps']), dec=int(r.get('decision_count') or 0),
                                                     spins=int((r.get('nav3r_protocol') or {}).get('spins_completed') or 0), cat=r['object_category'])
    assert dup == 0, (arm, dup)
    return out


def metrics(e):
    d = e['d']; s = e['stop']
    return dict(std=float(s and d < 0.10), stop025=float(s and d <= 0.25), mtu3d025=float(d <= 0.25), spl=e['spl'], softspl=e['soft'])


def boot(scenes, d, n=10000, seed=20261006):
    by = collections.defaultdict(list)
    for s, v in zip(scenes, d): by[s].append(v)
    keys = sorted(by); arrs = [np.asarray(by[k], float) for k in keys]; rng = np.random.default_rng(seed); out = np.empty(n)
    for i in range(n): out[i] = np.concatenate([arrs[j] for j in rng.integers(0, len(keys), len(keys))]).mean()
    return [round(100 * float(np.mean(d)), 2), round(100 * float(np.percentile(out, 2.5)), 2), round(100 * float(np.percentile(out, 97.5)), 2)]


def signflip(scenes, d, n=200000, seed=20261006):
    by = collections.defaultdict(list)
    for s, v in zip(scenes, d): by[s].append(v)
    sums = np.asarray([np.sum(v) for v in by.values()]); obs = abs(sums.sum())
    rng = np.random.default_rng(seed); flips = rng.choice([-1.0, 1.0], size=(n, len(sums)))
    return round(float((np.abs(flips @ sums) >= obs - 1e-12).mean()), 5)


def main():
    out_json, out_md = sys.argv[1], sys.argv[2]; partial = '--partial' in sys.argv
    sel = json.loads((P / 'selection1000.json').read_text())['episodes']; meta = {e['identity_sha256']: e for e in sel}
    params = json.loads(PARAMS.read_text()); h0, h1 = set(params['half0_scenes']), set(params['half1_scenes'])
    new = {a: load(P, a) for a in ARMS}; old = {a: load(OLD_PKG, a) for a in ARMS}
    common = sorted(set.intersection(*[set(new[a]) for a in ARMS]))
    subsets = {'all': common, 'half0': [i for i in common if meta[i]['scene_id'] in h0], 'half1': [i for i in common if meta[i]['scene_id'] in h1]}
    res = dict(partial=partial, n_done={a: len(new[a]) for a in ARMS}, n_common=len(common), arms={}, pairs={}, old_vs_new={}, per_category={})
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
                                           for m in ('std', 'stop025', 'spl')} for x, y in PAIRS}
    for a in ARMS:
        ids = [i for i in common if i in old[a]]
        if not ids: continue
        scenes = [meta[i]['scene_id'] for i in ids]
        res['old_vs_new'][a] = dict(n=len(ids), **{m: dict(old_navfix=round(100 * float(np.mean([metrics(old[a][i])[m] for i in ids])), 2),
                                                            new=round(100 * float(np.mean([metrics(new[a][i])[m] for i in ids])), 2),
                                                            delta=boot(scenes, np.array([metrics(new[a][i])[m] - metrics(old[a][i])[m] for i in ids]), n=2000))
                                                     for m in ('std', 'stop025', 'mtu3d025', 'spl')},
                                    steps_old=round(float(np.mean([old[a][i]['steps'] for i in ids])), 1), steps_new=round(float(np.mean([new[a][i]['steps'] for i in ids])), 1),
                                    decisions_old=round(float(np.mean([old[a][i]['dec'] for i in ids])), 2), decisions_new=round(float(np.mean([new[a][i]['dec'] for i in ids])), 2))
        cats = collections.defaultdict(list)
        for i in common: cats[new[a][i]['cat']].append(i)
        res['per_category'][a] = {c: dict(n=len(v), std=round(100 * float(np.mean([metrics(new[a][i])['std'] for i in v])), 1),
                                          std_old=round(100 * float(np.mean([metrics(old[a][i])['std'] for i in v if i in old[a]])), 1) if any(i in old[a] for i in v) else None)
                                  for c, v in sorted(cats.items())}
    Path(out_json).write_text(json.dumps(res, indent=1))
    L = [f"# depthspin re-run analysis ({'PARTIAL' if partial else 'final'})", '', f"n_done {res['n_done']} common {res['n_common']}", '']
    for name, t in res['arms'].items():
        L += [f'## {name}', '', '| arm | n | std SR | StopSR@0.25 | MTU3D SR | SPL | SoftSPL | DTG med | steps | decisions | spins |', '|---|---|---|---|---|---|---|---|---|---|---|']
        for a, v in t.items():
            L.append(f"| {a} | {v['n']} | {v['std']} | {v['stop025']} | {v['mtu3d025']} | {v['spl']} | {v['softspl']} | {v['dtg_median']} | {v['steps_mean']} | {v['decisions_mean']} | {v['spins_mean']} |")
        L += ['', '| pair | std [CI] (p) | StopSR@0.25 [CI] (p) | SPL [CI] |', '|---|---|---|---|']
        for k, v in res['pairs'][name].items():
            L.append(f"| {k} | {v['std']['boot']} ({v['std']['signflip_p']}) | {v['stop025']['boot']} ({v['stop025']['signflip_p']}) | {v['spl']['boot']} |")
        L.append('')
    L += ['## new (depthspin) vs old (navfix) per arm', '', '| arm | n | std old -> new [delta CI] | StopSR@0.25 old -> new | SPL old -> new | steps | decisions |', '|---|---|---|---|---|---|---|']
    for a, v in res['old_vs_new'].items():
        L.append(f"| {a} | {v['n']} | {v['std']['old_navfix']} -> {v['std']['new']} {v['std']['delta']} | {v['stop025']['old_navfix']} -> {v['stop025']['new']} | {v['spl']['old_navfix']} -> {v['spl']['new']} | {v['steps_old']} -> {v['steps_new']} | {v['decisions_old']} -> {v['decisions_new']} |")
    L += ['', '## per category std SR (new / old)', '']
    for a, t in res['per_category'].items():
        L.append(f"- {a}: " + ', '.join(f"{c} {v['std']} / {v['std_old']} (n={v['n']})" for c, v in t.items()))
    Path(out_md).write_text('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    main()
