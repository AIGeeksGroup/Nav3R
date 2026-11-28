"""EXPLORATION v2 (dev data only: 396 active pairs, re-scored with score_active_ref_v1.py).  Read-only; exploratory.
Fixed-state metric (reference-surface selection, score_points.evaluate) on active routes, at 0.05/0.10/0.15 m:
  scope category / instance; overlap, precision, recall.
Designs (states: visible_ref = >= 1 official target instance in the cumulative reference):
  X-last : cross-route (E1 route vs e1p1 route), last natural decision (visible_ref only; else excluded from that pair)
  X-all  : cross-route, episode mean over each route's visible_ref slot states
  X-pool : cross-route, state-pooled (ratio estimator over all visible_ref slot states of both routes, scene bootstrap)
  S-last / S-all / S-pool : same-state on the e1p1 route (MTU3D native readout vs deployed point readout)
Also the original geometric metrics (orig.f1 etc.) for reference."""
import collections, glob, json, sys
from pathlib import Path
import numpy as np

X = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/active_redesign_20261012/rescore_dev')
R = sys.argv[1] if len(sys.argv) > 1 else '0.1'


def flip(d, sc):
    by = collections.defaultdict(float)
    for v, s in zip(d, sc): by[s] += v
    s_ = np.asarray(list(by.values())); obs = abs(s_.sum()); rng = np.random.default_rng(20261007)
    return float((np.abs(rng.choice([-1., 1.], size=(20000, len(s_))) @ s_) >= obs - 1e-12).mean())


def boot_mean(d, sc, n=10000, seed=42):
    order = list(dict.fromkeys(sc)); pos = {s: k for k, s in enumerate(order)}
    sums = np.zeros(len(order)); cnt = np.zeros(len(order))
    for v, s in zip(d, sc): sums[pos[s]] += v; cnt[pos[s]] += 1
    ix = np.random.default_rng(seed).integers(0, len(order), (n, len(order)))
    rep = sums[ix].sum(1) / cnt[ix].sum(1)
    return float(np.mean(d)), np.quantile(rep, [.025, .975]).tolist(), flip(d, sc)


def boot_ratio(a_tot, b_tot, cnt, scenes, n=10000, seed=42):
    """state-pooled: per scene totals of arm a / b and state counts (as score_actual.py: multinomial scene weights)."""
    keys = sorted(set(scenes)); A = np.array([a_tot[k] for k in keys]); B = np.array([b_tot[k] for k in keys]); C_ = np.array([cnt[k] for k in keys])
    w = np.random.default_rng(seed).multinomial(len(keys), np.ones(len(keys)) / len(keys), size=n)
    va, vb = A.sum() / C_.sum(), B.sum() / C_.sum()
    rep = (w @ B) / (w @ C_) - (w @ A) / (w @ C_)
    return float(va), float(vb), float(vb - va), np.quantile(rep, [.025, .975]).tolist()


rows = []
for f in glob.glob(str(X / '*/*/*/state_scores_ref.jsonl')):
    arm = Path(f).parts[-3]
    for l in open(f):
        r = json.loads(l); r['arm'] = arm; rows.append(r)
by = collections.defaultdict(list)
for r in rows: by[(r['arm'], r['identity'])].append(r)
ids = sorted({i for a, i in by if a == 'E1'} & {i for a, i in by if a == 'e1p1'})
scene = {i: by[('E1', i)][0]['scene'] for i in ids}
print(f'radius {R}; pairs {len(ids)}; states E1 {sum(len(by[("E1", i)]) for i in ids)} e1p1 {sum(len(by[("e1p1", i)]) for i in ids)}')

MET = [('ref', 'category', 'overlap'), ('ref', 'category', 'precision'), ('ref', 'category', 'recall'), ('ref', 'instance', 'overlap'),
       ('orig', None, 'f1'), ('orig', None, 'recall'), ('orig', None, 'precision')]


def val(r, which, kind, scope, key):
    return float(r['ref'][which][R][scope][key]) if kind == 'ref' else float(r['orig'][R][which][key])


out = {}
for kind, scope, key in MET:
    name = f'{kind}.{scope or "geo"}.{key}'; res = {}
    vis = (lambda r: r['visible_ref']) if kind == 'ref' else (lambda r: r['observed'])
    for des in ('X-last', 'X-all', 'S-last', 'S-all'):
        d, sc = [], []; A_, B_ = [], []
        for i in ids:
            if des.startswith('X'):
                ea = [r for r in by[('E1', i)] if vis(r) and (des == 'X-all' or r['last_natural_decision'])]
                eb = [r for r in by[('e1p1', i)] if vis(r) and (des == 'X-all' or r['last_natural_decision'])]
                if not ea or not eb: continue
                fa = np.mean([val(r, 'deployed', kind, scope, key) for r in ea]); fb = np.mean([val(r, 'deployed', kind, scope, key) for r in eb])
            else:
                e = [r for r in by[('e1p1', i)] if vis(r) and (des == 'S-all' or r['last_natural_decision'])]
                if not e: continue
                fa = np.mean([val(r, 'native', kind, scope, key) for r in e]); fb = np.mean([val(r, 'deployed', kind, scope, key) for r in e])
            d.append(fb - fa); sc.append(scene[i]); A_.append(fa); B_.append(fb)
        mu, ci, p = boot_mean(np.array(d), sc); res[des] = dict(n=len(d), base=float(np.mean(A_)), point=float(np.mean(B_)), diff=mu, ci=ci, p=p)
    for des in ('X-pool', 'S-pool'):
        at, bt, cn = collections.defaultdict(float), collections.defaultdict(float), collections.defaultdict(float)
        if des == 'X-pool':
            # cross-route pooled: each arm's own states; normalise by each arm's own state count -> two ratios
            ca, cb = collections.defaultdict(float), collections.defaultdict(float)
            for i in ids:
                for r in by[('E1', i)]:
                    if vis(r): at[scene[i]] += val(r, 'deployed', kind, scope, key); ca[scene[i]] += 1
                for r in by[('e1p1', i)]:
                    if vis(r): bt[scene[i]] += val(r, 'deployed', kind, scope, key); cb[scene[i]] += 1
            keys = sorted(set(scene.values())); A = np.array([at[k] for k in keys]); B = np.array([bt[k] for k in keys]); CA = np.array([ca[k] for k in keys]); CB_ = np.array([cb[k] for k in keys])
            w = np.random.default_rng(42).multinomial(len(keys), np.ones(len(keys)) / len(keys), size=10000)
            rep = (w @ B) / (w @ CB_) - (w @ A) / (w @ CA)
            res[des] = dict(n=int(CA.sum()), n_b=int(CB_.sum()), base=float(A.sum() / CA.sum()), point=float(B.sum() / CB_.sum()), diff=float(B.sum() / CB_.sum() - A.sum() / CA.sum()), ci=np.quantile(rep, [.025, .975]).tolist(), p=None)
        else:
            for i in ids:
                for r in by[('e1p1', i)]:
                    if vis(r):
                        at[scene[i]] += val(r, 'native', kind, scope, key); bt[scene[i]] += val(r, 'deployed', kind, scope, key); cn[scene[i]] += 1
            va, vb, dd, ci = boot_ratio(at, bt, cn, list(scene.values()))
            res[des] = dict(n=int(sum(cn.values())), base=va, point=vb, diff=dd, ci=ci, p=None)
    out[name] = res
for name, res in out.items():
    for des, v in res.items():
        p = '' if v['p'] is None else f" p={v['p']:.4f}"
        print(f"{name:26s} {des:7s} n={v['n']:5d}  {100*v['base']:6.2f} -> {100*v['point']:6.2f}  {100*v['diff']:+6.2f} [{100*v['ci'][0]:+6.2f},{100*v['ci'][1]:+6.2f}]{p}")
json.dump(out, open(X.parent / f'explore_v2_r{R}.json', 'w'), indent=1)
