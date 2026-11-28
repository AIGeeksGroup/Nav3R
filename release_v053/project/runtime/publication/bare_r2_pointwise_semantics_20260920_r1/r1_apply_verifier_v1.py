"""Apply a trained cluster verifier to the proposals of an r1_proposal_analysis run (any partition, e.g. val36) and report
the trigger statistics that matter for the P1 closed loop: per decision top q, fraction of decisions with q >= theta,
precision of those triggers (correct / semantic_ok), and the first-order episode policy (rescued/broken) at theta.
mtu3d env.  Usage: python r1_apply_verifier_v1.py --analysis DIR --verifier verifier_mlp_hand_ptv3.pt --theta 0.6 [--tau 0.5] --out FILE
"""
import argparse, json, collections
from pathlib import Path
import numpy as np
import torch
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from r1_train_verifier_v1 import hand_features, MLP, auroc  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--analysis', required=True); ap.add_argument('--verifier', required=True); ap.add_argument('--theta', type=float, default=0.6); ap.add_argument('--tau', type=float, default=0.5); ap.add_argument('--out', required=True); ap.add_argument('--partition', default=''); ap.add_argument('--persist', type=int, default=1, help='require the winning proposal to persist over this many consecutive decisions (centres within 1 m)'); ap.add_argument('--label', default='correct', choices=['correct', 'purity30', 'purity50'])
    a = ap.parse_args(); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows_all = [json.loads(l) for l in open(Path(a.analysis) / 'proposal_rows.jsonl')]; feats_all = np.load(Path(a.analysis) / 'cluster_feats.npz')['feat']
    assert len(rows_all) == len(feats_all)
    dec = {r['key']: r for r in json.load(open(Path(a.analysis) / 'r1_proposals.json'))['decision_rows'] if (not a.partition or r['partition'] == a.partition)}
    sel = [i for i, r in enumerate(rows_all) if abs(r['tau'] - a.tau) < 1e-9 and (not a.partition or r['partition'] == a.partition)]; rows = [rows_all[i] for i in sel]; feats = feats_all[sel].astype(np.float32)
    if a.label != 'correct':
        thr = 0.3 if a.label == 'purity30' else 0.5
        for r in rows: r['correct'] = bool(r['purity_target'] >= thr)
    v = torch.load(a.verifier, map_location='cpu', weights_only=False); use_pt = bool(v['use_pt']); m = MLP(len(v['hand']), use_pt).to(device); m.load_state_dict(v['state']); m.eval()
    Xh = (np.array([hand_features(r, dec[r['key']]['goal']) for r in rows], np.float32) - np.asarray(v['mu'], np.float32)) / np.asarray(v['sd'], np.float32)
    with torch.no_grad(): q = torch.sigmoid(m(torch.tensor(Xh, device=device), torch.tensor(feats, device=device) if use_pt else None)).cpu().numpy() if len(rows) else np.zeros(0)
    y = np.array([int(r['correct']) for r in rows]); ys = np.array([int(r['semantic_ok']) for r in rows])
    by_dec = collections.defaultdict(list)
    for i, r in enumerate(rows): by_dec[r['key']].append((float(q[i]), bool(r['correct']), bool(r['semantic_ok']), bool(r['target_seen']), r['center']))
    n_dec = len(dec); trig = [(k, max(v_, key=lambda t: t[0])) for k, v_ in by_dec.items()]; fired = [(k, t) for k, t in trig if t[0] >= a.theta]
    res = dict(args=vars(a), n_decisions=n_dec, n_decisions_with_proposal=len(by_dec), n_proposals=len(rows), auroc_correct=auroc(q, y) if len(rows) else None, auroc_semantic=auroc(q, ys) if len(rows) else None,
               top_q_quantiles={str(p): float(np.quantile([t[0] for _, t in trig], p)) for p in (0.5, 0.75, 0.9)} if trig else None,
               fired_decisions=len(fired), fire_rate_all_decisions=len(fired) / max(n_dec, 1), fired_correct=sum(t[1] for _, t in fired), fired_semantic_ok=sum(t[2] for _, t in fired), fired_target_seen=sum(t[3] for _, t in fired))
    # episode policy at theta (first trigger), StopSR-based bare outcome from decision rows
    by_ep = collections.defaultdict(dict)
    for k, d in dec.items(): by_ep[d['identity']][d['decision']] = d
    pol = dict(covered=0, failures=0, successes=0, rescued=0, broken=0, triggered=0, triggered_wrong_on_failure=0)
    for ident, dd in by_ep.items():
        n = next(iter(dd.values()))['bare_n_decisions']; succ = next(iter(dd.values()))['bare_success']
        if n is None or succ is None or not all(i in dd for i in range(n)): continue
        pol['covered'] += 1; pol['failures'] += int(succ < 0.5); pol['successes'] += int(succ >= 0.5); first = None; streak = []
        for i in range(n):
            c = by_dec.get(dd[i]['key'], [])
            if not c: streak = []; continue
            sc, ok, _, _, ctr = max(c, key=lambda t: t[0])
            if sc < a.theta: streak = []; continue
            if streak and np.linalg.norm(np.asarray(ctr) - np.asarray(streak[-1][2])) > 1.0: streak = []
            streak.append((i, ok, ctr))
            if len(streak) >= a.persist: first = (i, ok); break
        if first is None: continue
        pol['triggered'] += 1
        if succ < 0.5 and first[1]: pol['rescued'] += 1
        if succ < 0.5 and not first[1]: pol['triggered_wrong_on_failure'] += 1
        if succ >= 0.5 and not first[1] and first[0] < n - 1: pol['broken'] += 1
    pol['net'] = pol['rescued'] - pol['broken']; res['policy'] = pol
    json.dump(res, open(a.out, 'w'), indent=1, default=float); print(json.dumps(res, default=float))


if __name__ == '__main__':
    main()
