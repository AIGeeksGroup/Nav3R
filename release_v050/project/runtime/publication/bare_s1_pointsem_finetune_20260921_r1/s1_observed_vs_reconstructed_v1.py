"""Was the goal OBSERVED by the camera (GT semantic replay, accumulated) but ABSENT from the reconstruction at decision time?
For every covered bare episode: per decision, n_gt_target = accumulated GT points on any goal instance (semantic sensor replay,
stride 4), n_rec_target = target points in the reconstructed decision cloud (decision rows of the R1 analysis).
Episode classes: observed_and_reconstructed / observed_not_reconstructed (GT >= gt_min at some decision but recon < rec_min at
every decision) / never_observed.  Reported by recall-anatomy category and by goal.
CPU.  Usage: --r1 DIR --gt-root DIR --recall ft_e2_tau05_t09_mp30.json --out FILE [--gt-min 200 --rec-min 30]
"""
import argparse, collections, json
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--r1', required=True); ap.add_argument('--gt-root', required=True); ap.add_argument('--recall', required=True); ap.add_argument('--out', required=True); ap.add_argument('--gt-min', type=int, default=200); ap.add_argument('--rec-min', type=int, default=30)
    a = ap.parse_args()
    dec = json.load(open(Path(a.r1) / 'r1_proposals.json'))['decision_rows']; by_ep = collections.defaultdict(dict)
    for d in dec: by_ep[d['identity']][d['decision']] = d
    cats = {}
    for part, v in json.load(open(a.recall))['partitions'].items():
        for d in v['failure_detail']: cats[d['identity']] = d['cat']
    out_eps = []; agg = collections.defaultdict(collections.Counter); by_goal = collections.defaultdict(collections.Counter); ratio_rows = []
    for ident, dd in by_ep.items():
        d0 = next(iter(dd.values())); n = d0['bare_n_decisions']; s = d0['bare_success']
        if n is None or s is None or not all(i in dd for i in range(n)): continue
        cat = cats.get(ident, 'success' if s >= 0.5 else 'failure_uncovered'); gt_max = 0; rec_max = 0; per = []
        for i in range(n):
            f = Path(a.gt_root) / f'{ident}_{i:04d}.npz'
            if not f.exists(): per.append(None); continue
            z = np.load(f); n_gt = int(np.isin(z['instance'], z['targets']).sum()); n_rec = int(dd[i]['target_pts'])
            gt_max = max(gt_max, n_gt); rec_max = max(rec_max, n_rec); per.append((n_gt, n_rec))
            if n_gt >= a.gt_min: ratio_rows.append(dict(cat=cat, goal=d0['goal'], n_gt=n_gt, n_rec=n_rec))
        if gt_max >= a.gt_min and rec_max >= a.rec_min: cls = 'observed_and_reconstructed'
        elif gt_max >= a.gt_min: cls = 'observed_not_reconstructed'
        elif gt_max > 0: cls = 'barely_observed'
        else: cls = 'never_observed'
        agg[cat][cls] += 1; by_goal[d0['goal']][cls] += 1 if s < 0.5 else 0
        out_eps.append(dict(identity=ident, goal=d0['goal'], partition=d0['partition'], cat=cat, cls=cls, gt_max=gt_max, rec_max=rec_max, per_decision=per))
    # among decisions where the goal is observed (GT >= gt_min): distribution of recon/GT ratio, by category
    rr = collections.defaultdict(list)
    for r in ratio_rows: rr[r['goal']].append(r['n_rec'] / max(r['n_gt'], 1))
    ratio = {g: dict(n=len(v), median=float(np.median(v)), frac_rec_lt_30=float(np.mean([x * 1 < 0 for x in v]))) for g, v in rr.items()}
    zero = {g: float(np.mean([r['n_rec'] < a.rec_min for r in ratio_rows if r['goal'] == g])) for g in rr}
    res = dict(args=vars(a), by_category={k: dict(v) for k, v in agg.items()}, failures_by_goal={k: dict(v) for k, v in by_goal.items()}, recon_over_gt_ratio_by_goal=ratio, frac_decisions_observed_but_rec_lt_min_by_goal=zero, episodes=out_eps)
    json.dump(res, open(a.out, 'w'), default=float)
    print(json.dumps({k: res[k] for k in ('by_category', 'failures_by_goal', 'recon_over_gt_ratio_by_goal', 'frac_decisions_observed_but_rec_lt_min_by_goal')}, default=float, indent=1))


if __name__ == '__main__':
    main()
