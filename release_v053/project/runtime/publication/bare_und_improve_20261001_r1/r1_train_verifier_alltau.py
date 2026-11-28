# CLONE of bare_r2_pointwise_semantics_20260920_r1/r1_train_verifier_v1.py (md5 3dbc3da03bddf9a447f783c5160b2560) with ONE edit: --tau -1 trains on the proposal rows of ALL taus (0.5/0.7/0.9) instead of one.
"""R1 second stage: CLUSTER-LEVEL VERIFIER for point-cloud goal proposals (the one head improvement allowed by the
R1/R2 preregistration).  The point-wise head has high recall but many confident false positives; a verifier scores each
proposal (connected component of p_goal > tau points) as 'goal instance or not' from cluster statistics.

Inputs: runs/<analysis>/proposal_rows.jsonl (+ cluster_feats.npz, mean PTv3 feature per proposal) from
r1_proposal_analysis_v1 --dump-cluster-feats over training/selection/confirmation, and r1_proposals.json (decision rows:
coverage / bare outcome).  Rows of one tau (default 0.5, the most inclusive) are used.
Features: probability statistics (mean, max, q10/50/90, log n, log n_hi), geometry (sorted extents, bottom/top/centre
height above floor, xz distance to camera), candidate overlap (flag, nearest-candidate distance), goal-category one-hot,
and (MLP only) the cluster-mean frozen PTv3 feature (LayerNorm -> 64).
Label: 'correct' (goal-instance purity >= 0.5 or centre within 1 m of a seen goal-instance centroid).
Models: logistic (hand features), MLP hidden 256 (hand + PTv3), 3 seeds each; best-of-seeds by selection AUROC.
Read-outs: AUROC / precision at recall 0.5, 0.7 on confirmation; the first-order episode policy (go to the top proposal
by verifier probability when >= theta; theta chosen on selection by net rescued-broken, ties -> higher theta) on
confirmation.  mtu3d env.  Usage: python r1_train_verifier_v1.py --analysis DIR --out DIR [--tau 0.5]
"""
import argparse, json, collections, random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GOAL_CATS = ['bed', 'chair', 'plant', 'sofa', 'toilet', 'tv_monitor']
THETAS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
HAND = ['mean_p', 'max_p', 'p_q10', 'p_q50', 'p_q90', 'log_n', 'log_n_hi', 'ext_max', 'ext_mid', 'ext_min', 'height_bottom', 'height_top', 'height_center', 'dist_cam_xz', 'overlaps_candidate', 'dist_nearest_candidate'] + [f'cat_{c}' for c in GOAL_CATS]


def hand_features(r, goal):
    ext = sorted(r['extent'], reverse=True); cat = [1.0 if goal == c else 0.0 for c in GOAL_CATS]
    return [r['mean_p'], r['max_p'], r['p_q10'], r['p_q50'], r['p_q90'], np.log(r['n']), np.log1p(r['n_hi']), ext[0], ext[1], ext[2], r['height_bottom'], r['height_top'], r['height_center'], r['dist_cam_xz'],
            float(r['overlaps_candidate']), (r['dist_nearest_candidate'] if r['dist_nearest_candidate'] is not None else -1.0)] + cat


def auroc(s, y):
    s = np.asarray(s, float); y = np.asarray(y, bool)
    if y.sum() == 0 or (~y).sum() == 0: return None
    order = np.argsort(s, kind='mergesort'); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    u, inv = np.unique(s, return_inverse=True); sums = np.bincount(inv, weights=ranks); cnt = np.bincount(inv); ranks = (sums / cnt)[inv]
    return float((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def prec_at_recall(s, y, rec):
    s = np.asarray(s); y = np.asarray(y, bool); order = np.argsort(-s); ys = y[order]; tp = np.cumsum(ys); recall = tp / max(y.sum(), 1); k = int(np.argmax(recall >= rec)) if (recall >= rec).any() else len(ys) - 1
    return float(tp[k] / (k + 1)), float(s[order][k])


class MLP(nn.Module):
    def __init__(self, n_hand, use_pt, hidden=256):
        super().__init__(); self.use_pt = use_pt; self.pt = nn.Sequential(nn.LayerNorm(1088), nn.Linear(1088, 64), nn.GELU()) if use_pt else None
        d = n_hand + (64 if use_pt else 0); self.net = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(0.2), nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(0.2), nn.Linear(hidden, 1))

    def forward(self, xh, xp=None):
        z = xh if not self.use_pt else torch.cat([xh, self.pt(xp)], -1); return self.net(z).squeeze(-1)


def train_mlp(Xh, Xp, y, Xh_s, Xp_s, y_s, use_pt, seed, device, epochs=40, lr=1e-3):
    torch.manual_seed(seed); m = MLP(Xh.shape[1], use_pt).to(device); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2)
    pos_w = torch.tensor(float((len(y) - y.sum()) / max(y.sum(), 1)), device=device).clamp(max=20.0)
    Xh_t = torch.tensor(Xh, dtype=torch.float32, device=device); Xp_t = torch.tensor(Xp, dtype=torch.float32, device=device) if use_pt else None; y_t = torch.tensor(y, dtype=torch.float32, device=device)
    best = (-1, None); n = len(y); bs = 512
    for ep in range(epochs):
        m.train(); perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]; logit = m(Xh_t[idx], Xp_t[idx] if use_pt else None); loss = F.binary_cross_entropy_with_logits(logit, y_t[idx], pos_weight=pos_w); opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad(): s = torch.sigmoid(m(torch.tensor(Xh_s, dtype=torch.float32, device=device), torch.tensor(Xp_s, dtype=torch.float32, device=device) if use_pt else None)).cpu().numpy()
        au = auroc(s, y_s) or 0
        if au > best[0]: best = (au, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}, ep)
    m.load_state_dict(best[1]); m.eval(); return m, best[0], best[2]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--analysis', required=True); ap.add_argument('--out', required=True); ap.add_argument('--tau', type=float, default=0.5); ap.add_argument('--seeds', default='42,123,777'); ap.add_argument('--label', default='correct', choices=['correct', 'purity30', 'purity50'], help='training/eval label: lenient correct, or goal-instance purity >= 0.3 / 0.5')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows_all = [json.loads(l) for l in open(Path(a.analysis) / 'proposal_rows.jsonl')]; feats_all = np.load(Path(a.analysis) / 'cluster_feats.npz')['feat']
    assert len(rows_all) == len(feats_all), (len(rows_all), len(feats_all))
    dec = {r['key']: r for r in json.load(open(Path(a.analysis) / 'r1_proposals.json'))['decision_rows']}
    sel = list(range(len(rows_all))) if a.tau < 0 else [i for i, r in enumerate(rows_all) if abs(r['tau'] - a.tau) < 1e-9]; rows = [rows_all[i] for i in sel]; feats = feats_all[sel].astype(np.float32)  # alltau: --tau -1 keeps every tau
    goal_of = {k: d['goal'] for k, d in dec.items()}
    lab = (lambda r: bool(r['correct'])) if a.label == 'correct' else ((lambda r: r['purity_target'] >= 0.3) if a.label == 'purity30' else (lambda r: r['purity_target'] >= 0.5))
    for r in rows: r['correct'] = lab(r)  # the policy read-out below uses r['correct'] as the outcome proxy
    Xh = np.array([hand_features(r, goal_of[r['key']]) for r in rows], np.float32); Xp = feats; y = np.array([int(r['correct']) for r in rows]); part = np.array([r['partition'] for r in rows])
    mu = Xh[part == 'training'].mean(0); sd = Xh[part == 'training'].std(0) + 1e-6; Xh = (Xh - mu) / sd
    tr = part == 'training'; se = part == 'selection'; co = part == 'confirmation'
    print(json.dumps(dict(rows={p: int((part == p).sum()) for p in ('training', 'selection', 'confirmation')}, positives={p: int(y[part == p].sum()) for p in ('training', 'selection', 'confirmation')})), flush=True)
    models = {}; scores = {}
    # logistic on hand features (closed form via torch for simplicity)
    from r1_calibrate_proposals_v1 import logistic_fit, logistic_predict
    lg = logistic_fit(Xh[tr], y[tr]); scores['logistic'] = logistic_predict(lg, Xh); models['logistic'] = lg
    for name, use_pt in (('mlp_hand', False), ('mlp_hand_ptv3', True)):
        best = None
        for seed in [int(s) for s in a.seeds.split(',')]:
            m, au, ep = train_mlp(Xh[tr], Xp[tr], y[tr], Xh[se], Xp[se], y[se], use_pt, seed, device)
            if best is None or au > best[1]: best = (m, au, seed, ep)
        m = best[0]
        with torch.no_grad(): s = torch.sigmoid(m(torch.tensor(Xh, dtype=torch.float32, device=device), torch.tensor(Xp, dtype=torch.float32, device=device) if use_pt else None)).cpu().numpy()
        scores[name] = s; models[name] = dict(seed=best[2], epoch=best[3], sel_auroc=best[1]); torch.save(dict(state=m.state_dict(), use_pt=use_pt, mu=mu, sd=sd, hand=HAND, tau=a.tau), out / f'verifier_{name}.pt')
    scores['mean_p'] = np.array([r['mean_p'] for r in rows])
    res = dict(args=vars(a), n_rows=int(len(rows)), models=models, readouts={})
    for name, s in scores.items():
        rd = {}
        for pn, msk in (('selection', se), ('confirmation', co)):
            rd[pn] = dict(auroc=auroc(s[msk], y[msk]), n=int(msk.sum()), pos=int(y[msk].sum()), prec_at_r50=prec_at_recall(s[msk], y[msk], 0.5), prec_at_r70=prec_at_recall(s[msk], y[msk], 0.7))
        res['readouts'][name] = rd
    # episode-level first-order policy with each scorer: top proposal by score; trigger when score >= theta
    def policy(name, pn, theta):
        s = scores[name]; by_dec = collections.defaultdict(list)
        for i, r in enumerate(rows):
            if r['partition'] == pn: by_dec[r['key']].append((s[i], r['correct']))
        by_ep = collections.defaultdict(dict)
        for k, d in dec.items():
            if d['partition'] != pn: continue
            by_ep[d['identity']][d['decision']] = d
        out_ = dict(covered=0, failures=0, successes=0, rescued=0, broken=0, triggered=0)
        for ident, dd in by_ep.items():
            n = next(iter(dd.values()))['bare_n_decisions']; succ = next(iter(dd.values()))['bare_success']
            if n is None or succ is None or not all(i in dd for i in range(n)): continue
            out_['covered'] += 1; out_['failures'] += int(succ < 0.5); out_['successes'] += int(succ >= 0.5); first = None
            for i in range(n):
                cands = by_dec.get(dd[i]['key'], [])
                if not cands: continue
                sc, ok = max(cands, key=lambda t: t[0])
                if sc >= theta: first = (i, ok); break
            if first is None: continue
            out_['triggered'] += 1
            if succ < 0.5 and first[1]: out_['rescued'] += 1
            if succ >= 0.5 and not first[1] and first[0] < n - 1: out_['broken'] += 1
        out_['net'] = out_['rescued'] - out_['broken']; out_['net_pp'] = 100.0 * out_['net'] / max(out_['covered'], 1); return out_
    res['policy'] = {}
    for name in scores:
        grid = {th: policy(name, 'selection', th) for th in THETAS}; th = max(THETAS, key=lambda t: (grid[t]['net'], t))
        res['policy'][name] = dict(selection_grid={str(t): grid[t] for t in THETAS}, theta=th, selection=grid[th], confirmation=policy(name, 'confirmation', th), confirmation_grid={str(t): policy(name, 'confirmation', t) for t in THETAS})
    json.dump(res, open(out / 'verifier_results.json', 'w'), indent=1, default=float)
    for name, rd in res['readouts'].items(): print(name, {pn: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()} for pn, d in rd.items()})
    for name, p in res['policy'].items(): print('policy', name, 'theta', p['theta'], 'sel', p['selection'], 'conf', p['confirmation'])


if __name__ == '__main__':
    main()
