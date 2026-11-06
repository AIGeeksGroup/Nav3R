"""R1 step 3: calibrate point-cloud proposals onto MTU3D's grounding-logit scale (TRAINING partition only).

(a) MTU3D Platt scale: P(true goal candidate | baseline ground logit) = sigmoid(a * logit + b), fitted on all real-object
    candidates of training decisions that have a true-instance label row (positives from the semantic labeller).
(b) Proposal scorer: P(correct proposal | x) = sigmoid(w . x + c) with x = [mean_p, max_p, log n_pts, frac(p>0.5)...]
    -> here the proposal rows of r1_proposal_analysis (training partition, chosen tau) provide mean_p, max_p, n, extent.
    'correct' = target purity >= 0.5 or centre within 1 m of a seen goal-instance centroid.
(c) pseudo-logit for a proposal: l_p = (logit(P_p) - b) / a, i.e. the MTU3D logit that would carry the same probability.
Outputs calibration.json with both fits and diagnostics (reliability tables, AUROC).  mtu3d env.
Usage: python r1_calibrate_proposals_v1.py --encoded DIR --labels DIR --gt-index DIR --proposal-rows FILE --tau 0.7 --out FILE
"""
import argparse, glob, json, os, collections
import numpy as np
from pathlib import Path

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
SPLIT = R / 'ptv3/bare_v182b_scene_split_S2_20260919.json'


def logistic_fit(X, y, l2=1e-3, iters=60):
    X = np.asarray(X, float); y = np.asarray(y, float); mu = X.mean(0); sd = X.std(0) + 1e-9; Z = np.c_[(X - mu) / sd, np.ones(len(X))]; w = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ w)); W = p * (1 - p) + 1e-9
        H = (Z * W[:, None]).T @ Z + l2 * len(y) * np.eye(Z.shape[1]); g = Z.T @ (p - y) + l2 * len(y) * w; H[-1, -1] -= l2 * len(y); g[-1] -= l2 * len(y) * w[-1]
        w = w - np.linalg.solve(H, g)
    return dict(w=w[:-1].tolist(), b=float(w[-1]), mu=mu.tolist(), sd=sd.tolist())


def logistic_predict(m, X):
    X = np.asarray(X, float); Z = (X - np.asarray(m['mu'])) / np.asarray(m['sd']); return 1 / (1 + np.exp(-(Z @ np.asarray(m['w']) + m['b'])))


def auroc(s, y):
    s = np.asarray(s, float); y = np.asarray(y, bool)
    if y.sum() == 0 or (~y).sum() == 0: return None
    order = np.argsort(s, kind='mergesort'); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    u, inv = np.unique(s, return_inverse=True); sums = np.bincount(inv, weights=ranks); cnt = np.bincount(inv); ranks = (sums / cnt)[inv]
    return float((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def reliability(p, y, bins=(0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01)):
    p = np.asarray(p); y = np.asarray(y, float); out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum(): out.append(dict(lo=lo, hi=min(hi, 1.0), n=int(m.sum()), mean_p=float(p[m].mean()), frac_pos=float(y[m].mean())))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--encoded', required=True); ap.add_argument('--labels', required=True); ap.add_argument('--gt-index', required=True); ap.add_argument('--proposal-rows', required=True)
    ap.add_argument('--tau', type=float, default=0.7); ap.add_argument('--out', required=True); ap.add_argument('--partition', default='training')
    a = ap.parse_args()
    split = json.load(open(SPLIT)); part = {s: k for k in ('training', 'selection', 'confirmation') for s in split[f'{k}_scenes']}
    ident_scene = {}
    for f in glob.glob(a.gt_index + '/index_*.jsonl'):
        for l in open(f):
            r = json.loads(l); ident_scene[r['identity']] = r['scene']
    labels = {}
    for f in glob.glob(a.labels + '/*/labels_*.jsonl'):
        for l in open(f):
            r = json.loads(l); labels[f"{r['identity']}:{r['decision_index']}"] = r
    # (a) MTU3D Platt on the training partition
    L = []; Y = []; n_dec = 0
    for f in sorted(glob.glob(a.encoded + '/encoded_*.npz')):
        base = os.path.basename(f)[len('encoded_'):-4]; ident, dec = base.rsplit('_', 1)
        if part.get(ident_scene.get(ident)) != a.partition: continue
        lab = labels.get(f'{ident}:{int(dec)}')
        if lab is None: continue
        z = np.load(f); lg = z['baseline_ground_logits']; real = z['real_obj_mask'].astype(bool); pos = set(lab['positives'])
        for i in np.nonzero(real)[0]: L.append(float(lg[i])); Y.append(int(i in pos))
        n_dec += 1
    L = np.asarray(L); Y = np.asarray(Y); platt = logistic_fit(L[:, None], Y)
    a_ = platt['w'][0] / platt['sd'][0]; b_ = platt['b'] - platt['w'][0] * platt['mu'][0] / platt['sd'][0]   # sigmoid(a*logit + b) in raw units
    p_m = 1 / (1 + np.exp(-(a_ * L + b_)))
    mtu = dict(a=float(a_), b=float(b_), n_candidates=int(len(L)), n_positive=int(Y.sum()), n_decisions=n_dec, auroc=auroc(L, Y), reliability=reliability(p_m, Y),
               logit_quantiles={q: float(np.quantile(L, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)})
    # (b) proposal scorer on the training-partition proposal rows at tau
    rows = [json.loads(l) for l in open(a.proposal_rows)]
    rows = [r for r in rows if r['partition'] == a.partition and abs(r['tau'] - a.tau) < 1e-9 and r['target_seen'] is not None]
    def feats(r): return [r['mean_p'], r['max_p'], np.log(r['n']), max(r['extent']), min(r['extent']), float(r['overlaps_candidate'])]
    X = np.array([feats(r) for r in rows]); yc = np.array([int(r['correct']) for r in rows]); ys = np.array([int(r['semantic_ok']) for r in rows])
    sc = logistic_fit(X, yc); p_c = logistic_predict(sc, X)
    prop = dict(tau=a.tau, n_rows=int(len(rows)), n_correct=int(yc.sum()), n_semantic_ok=int(ys.sum()), features=['mean_p', 'max_p', 'log_n', 'extent_max', 'extent_min', 'overlaps_candidate'], model=sc,
                auroc_model=auroc(p_c, yc), auroc_mean_p=auroc(X[:, 0], yc), reliability=reliability(p_c, yc), base_rate=float(yc.mean()))
    # (c) pseudo-logit table for reference probabilities
    table = {str(p): float((np.log(p / (1 - p)) - b_) / a_) for p in (0.1, 0.2, 0.3, 0.5, 0.7, 0.9)}
    json.dump(dict(mtu3d_platt=mtu, proposal_scorer=prop, pseudo_logit_for_probability=table, note='pseudo-logit l_p = (logit(P_p) - b) / a'), open(a.out, 'w'), indent=1)
    print(json.dumps(dict(mtu3d=dict(a=mtu['a'], b=mtu['b'], n=mtu['n_candidates'], pos=mtu['n_positive'], auroc=mtu['auroc'], q=mtu['logit_quantiles']), proposals=dict(n=prop['n_rows'], correct=prop['n_correct'], auroc_model=prop['auroc_model'], auroc_mean_p=prop['auroc_mean_p'], base_rate=prop['base_rate']), pseudo_logit=table), indent=0))
    print('MTU3D reliability', [(round(r['mean_p'], 2), round(r['frac_pos'], 2), r['n']) for r in mtu['reliability']])
    print('proposal reliability', [(round(r['mean_p'], 2), round(r['frac_pos'], 2), r['n']) for r in prop['reliability']])


if __name__ == '__main__':
    main()
