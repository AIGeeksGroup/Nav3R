"""Active-understanding analysis v1 (PREREG_ACTIVE_CONF360_ANALYSIS_ZH.md).  Read-only on score_active_ref_v1.py outputs.
PRIMARY: ref.category.overlap @ 0.10 m, cross-route (E1 route vs E1+P1 route), last natural decision, pairs whose last
states BOTH have >= 1 visible official target in the reference; per-pair difference; scene-cluster paired bootstrap
(36 scenes resampled, numpy default_rng(42).integers, 10000, scene-pooled mean) + scene sign-flip (200000, seed 20261007).
SECONDARY (all reported): ref category precision / recall, instance overlap; 0.05 / 0.15 m; all-visible-states episode mean;
same-state (E1+P1 route: MTU3D native vs point readout) last / all; unconditional last (0 when no visible target);
original geometric f1 / precision / recall and the original OSG success at the last decision.
Usage: analyze_active_ref_v1.py SCORES_DIR OUT_JSON [--expect-pairs N]"""
import collections, glob, json, sys
from pathlib import Path
import numpy as np


def ci_scene(d, sc, n=10000, seed=42):
    order = list(dict.fromkeys(sc)); pos = {s: k for k, s in enumerate(order)}
    sums = np.zeros(len(order)); cnt = np.zeros(len(order))
    for v, s in zip(d, sc): sums[pos[s]] += v; cnt[pos[s]] += 1
    ix = np.random.default_rng(seed).integers(0, len(order), (n, len(order)))
    rep = sums[ix].sum(1) / cnt[ix].sum(1)
    return np.quantile(rep, [.025, .975]).tolist()


def flip(d, sc, n=200000, seed=20261007):
    by = collections.defaultdict(float)
    for v, s in zip(d, sc): by[s] += v
    s_ = np.asarray(list(by.values())); obs = abs(s_.sum()); rng = np.random.default_rng(seed); hits = 0; done = 0
    while done < n:
        m = min(20000, n - done); hits += int((np.abs(rng.choice([-1., 1.], size=(m, len(s_))) @ s_) >= obs - 1e-12).sum()); done += m
    return hits / n


def load(d):
    rows = []
    for f in sorted(glob.glob(str(Path(d) / '*/*/*/state_scores_ref.jsonl'))):
        arm = Path(f).parts[-3]
        for l in open(f):
            r = json.loads(l); r['arm'] = arm; rows.append(r)
    by = collections.defaultdict(list)
    for r in rows: by[(r['arm'], r['identity'])].append(r)
    for k, v in by.items():
        assert len({x['decision'] for x in v}) == len(v), ('duplicate state', k)
        assert sum(x['last_natural_decision'] for x in v) == 1, ('last decision count', k)
    return by


def v_ref(r, which, scope, key, rad): return float(r['ref'][which][rad][scope][key])
def v_orig(r, which, key, rad): return float(r['orig'][rad][which][key])


def stat(pairs):
    a = np.array([p[1] for p in pairs]); b = np.array([p[2] for p in pairs]); sc = [p[0] for p in pairs]; d = b - a
    return dict(n=len(d), baseline=float(a.mean()), point=float(b.mean()), difference=float(d.mean()), ci95=ci_scene(d, sc), signflip_p=flip(d, sc),
                improved=int((d > 1e-12).sum()), worsened=int((d < -1e-12).sum()))


def design(by, ids, scene, getter, vis, mode):
    out = []
    for i in ids:
        if mode in ('X-last', 'X-all', 'X-last-uncond'):
            ea = [r for r in by[('E1', i)] if mode == 'X-all' or r['last_natural_decision']]
            eb = [r for r in by[('e1p1', i)] if mode == 'X-all' or r['last_natural_decision']]
            if mode == 'X-last-uncond':
                fa = np.mean([getter(r, 'deployed') if vis(r) else 0. for r in ea]); fb = np.mean([getter(r, 'deployed') if vis(r) else 0. for r in eb])
            else:
                ea = [r for r in ea if vis(r)]; eb = [r for r in eb if vis(r)]
                if not ea or not eb: continue
                fa = np.mean([getter(r, 'deployed') for r in ea]); fb = np.mean([getter(r, 'deployed') for r in eb])
        else:
            e = [r for r in by[('e1p1', i)] if vis(r) and (mode == 'S-all' or r['last_natural_decision'])]
            if not e: continue
            fa = np.mean([getter(r, 'native') for r in e]); fb = np.mean([getter(r, 'deployed') for r in e])
        out.append((scene[i], fa, fb))
    return stat(out)


def main():
    d, out = sys.argv[1], Path(sys.argv[2]); assert not out.exists()
    by = load(d)
    ids = sorted({i for a, i in by if a == 'E1'} & {i for a, i in by if a == 'e1p1'})
    unpaired = sorted({i for a, i in by} - set(ids))
    if '--expect-pairs' in sys.argv: assert len(ids) == int(sys.argv[sys.argv.index('--expect-pairs') + 1]), len(ids)
    scene = {i: by[('E1', i)][0]['scene'] for i in ids}
    visr = lambda r: r['visible_ref']; viso = lambda r: r['observed']
    res = dict(scores_dir=d, pairs=len(ids), unpaired_identities=unpaired, scenes=len(set(scene.values())),
               primary=design(by, ids, scene, lambda r, w: v_ref(r, w, 'category', 'overlap', '0.1'), visr, 'X-last'), secondary={})
    for rad in ('0.05', '0.1', '0.15'):
        for scope, key in (('category', 'overlap'), ('category', 'precision'), ('category', 'recall'), ('instance', 'overlap')):
            for mode in ('X-last', 'X-all', 'S-last', 'S-all', 'X-last-uncond'):
                if (rad, scope, key, mode) == ('0.1', 'category', 'overlap', 'X-last'): continue
                res['secondary'][f'ref.{scope}.{key}@{rad}/{mode}'] = design(by, ids, scene, lambda r, w, s=scope, k=key, rr=rad: v_ref(r, w, s, k, rr), visr, mode)
    for key in ('f1', 'precision', 'recall', 'success'):
        for mode in ('X-last', 'S-last'):
            res['secondary'][f'orig.{key}@0.1/{mode}'] = design(by, ids, scene, lambda r, w, k=key: v_orig(r, w, k, '0.1'), viso, mode)
    res['decision'] = dict(primary_ci_lower_gt_0=res['primary']['ci95'][0] > 0)
    out.write_text(json.dumps(res, indent=1))
    p = res['primary']
    print(json.dumps(dict(pairs=res['pairs'], primary_n=p['n'], baseline=round(100 * p['baseline'], 2), point=round(100 * p['point'], 2),
                          diff=round(100 * p['difference'], 2), ci=[round(100 * x, 2) for x in p['ci95']], p=p['signflip_p'], decision=res['decision'])))


if __name__ == '__main__':
    main()
