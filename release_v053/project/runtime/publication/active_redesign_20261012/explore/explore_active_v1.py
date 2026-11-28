"""EXPLORATION (dev data only: the 396 active pairs already run = rank-0 36 + ranks 1-10 360).  Read-only.
Compares candidate active-understanding designs; nothing here is a confirmatory result.
Designs:
  X-last : cross-route (E1 route vs e1p1 route), last natural decision            [= current design]
  X-all  : cross-route, mean over each route's observed slot states (episode level)
  X-all0 : cross-route, mean over ALL slot states, unobserved target -> metric 0 (finding + understanding)
  S-last : same-state on the e1p1 route (MTU3D native readout vs deployed point readout), last natural decision
  S-all  : same-state on the e1p1 route, mean over observed slot states (episode level)
Metrics (score_active.measures, category level = all official target instances): f1, recall, precision, category_purity,
success (orig OSG), single_instance_purity.  Scene-cluster paired bootstrap (36 scenes, 10000, seed 42) + scene sign-flip."""
import collections, json, sys
from pathlib import Path
import numpy as np

PUB = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
FILES = [PUB / 'bare_active_osg_e1p1_20261011_r1/summary_r1/all_state_scores.jsonl', PUB / 'bare_active_osg_ext360_20261011_r1/summary_r1/all_state_scores.jsonl']
METRICS = ('f1', 'recall', 'precision', 'category_purity', 'single_instance_purity', 'success')
R = sys.argv[1] if len(sys.argv) > 1 else '0.1'


def boot(d, sc, n=10000, seed=42):
    order = list(dict.fromkeys(sc)); pos = {s: k for k, s in enumerate(order)}
    sums = np.zeros(len(order)); cnt = np.zeros(len(order))
    for v, s in zip(d, sc): sums[pos[s]] += v; cnt[pos[s]] += 1
    ix = np.random.default_rng(seed).integers(0, len(order), (n, len(order)))
    rep = sums[ix].sum(1) / cnt[ix].sum(1)
    by = collections.defaultdict(float)
    for v, s in zip(d, sc): by[s] += v
    s_ = np.asarray(list(by.values())); obs = abs(s_.sum()); rng = np.random.default_rng(20261007)
    p = float((np.abs(rng.choice([-1., 1.], size=(20000, len(s_))) @ s_) >= obs - 1e-12).mean())
    return float(np.mean(d)), np.quantile(rep, [.025, .975]).tolist(), p


rows = [json.loads(l) for f in FILES for l in open(f)]
by = collections.defaultdict(list)
for r in rows: by[(r['arm'], r['identity'])].append(r)
ids = sorted({i for a, i in by if a == 'E1'} & {i for a, i in by if a == 'e1p1'})
scene = {i: by[('E1', i)][0]['scene'] for i in ids}
val = lambda r, m, which='deployed': float(r['metrics'][R][which][m])
out = {}
for m in METRICS:
    res = {}
    # cross-route
    for name, sel, zero in (('X-last', lambda rr: [r for r in rr if r['last_natural_decision']], False),
                            ('X-all', lambda rr: [r for r in rr if r['observed']], False),
                            ('X-all0', lambda rr: rr, True)):
        d, sc, a_, b_ = [], [], [], []
        for i in ids:
            ea, eb = sel(by[('E1', i)]), sel(by[('e1p1', i)])
            if not ea or not eb: continue
            fa = np.mean([val(r, m) if (r['observed'] or not zero) else 0. for r in ea]); fb = np.mean([val(r, m) if (r['observed'] or not zero) else 0. for r in eb])
            d.append(fb - fa); sc.append(scene[i]); a_.append(fa); b_.append(fb)
        mu, ci, p = boot(np.array(d), sc); res[name] = dict(n=len(d), base=float(np.mean(a_)), point=float(np.mean(b_)), diff=mu, ci=ci, p=p)
    for name, sel in (('S-last', lambda rr: [r for r in rr if r['last_natural_decision'] and r['observed']]), ('S-all', lambda rr: [r for r in rr if r['observed']])):
        d, sc, a_, b_ = [], [], [], []
        for i in ids:
            e = sel(by[('e1p1', i)])
            if not e: continue
            fa = np.mean([val(r, m, 'native') for r in e]); fb = np.mean([val(r, m, 'deployed') for r in e])
            d.append(fb - fa); sc.append(scene[i]); a_.append(fa); b_.append(fb)
        mu, ci, p = boot(np.array(d), sc); res[name] = dict(n=len(d), base=float(np.mean(a_)), point=float(np.mean(b_)), diff=mu, ci=ci, p=p)
    out[m] = res
print(f'radius {R}; pairs {len(ids)}; e1p1 point-selected states {sum(r["point_selected"] for r in rows if r["arm"] == "e1p1")}')
for m, res in out.items():
    for name, v in res.items():
        print(f"{m:24s} {name:7s} n={v['n']:3d}  {100*v['base']:6.2f} -> {100*v['point']:6.2f}  {100*v['diff']:+6.2f} [{100*v['ci'][0]:+6.2f},{100*v['ci'][1]:+6.2f}] p={v['p']:.4f}")
json.dump(out, open(f'explore_active_r{R}.json', 'w'), indent=1)
