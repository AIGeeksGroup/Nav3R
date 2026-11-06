"""Recall anatomy of the point-cloud proposal pipeline (first-order, offline): where do the bare failure episodes go?

For every covered episode (all decision clouds encoded; bare outcome = StopSR proxy stored in the decision rows) the
decisions are walked in order with the P1 win rule (top-q proposal, q >= theta [, q > P_raw(best raw MTU3D logit)]);
the episode is classified as
  rescued              failure, first fired proposal correct (purity >= 0.3)
  wrong_fired_first    failure, first fired proposal wrong
  correct_below_theta  failure, never fired, but a correct proposal existed at some decision (max q of correct proposals reported)
  seen_no_correct      failure, never fired, target seen (>= min_pts labelled target points) at some decision but no correct proposal
  never_seen           failure, target never seen in any decision cloud (exploration failure; proposals at decision time cannot help)
  blocked_by_praw      failure, a correct proposal had q >= theta but lost to P_raw (only with --use-praw)
and successes as fired_correct / broken (wrong fired before the last decision) / wrong_fired_last / no_fire.
Also reports per-decision statistics among seen decisions and a theta sweep.
mtu3d env, CPU ok.  Usage: --analysis DIR --verifier PT --calibration JSON --encoded DIR [--tau 0.5 --theta 0.9 --min-pts 30 --partition confirmation] --out FILE
"""
import argparse, collections, glob, json, math, os
from pathlib import Path
import numpy as np
import torch
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_r2_pointwise_semantics_20260920_r1')
from r1_train_verifier_v1 import hand_features, MLP  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--analysis', required=True); ap.add_argument('--verifier', required=True); ap.add_argument('--calibration', required=True); ap.add_argument('--encoded', required=True)
    ap.add_argument('--tau', type=float, default=0.5); ap.add_argument('--theta', type=float, default=0.9); ap.add_argument('--min-pts', type=int, default=30); ap.add_argument('--partition', default=''); ap.add_argument('--purity', type=float, default=0.3); ap.add_argument('--out', required=True)
    a = ap.parse_args(); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cal = json.load(open(a.calibration))['mtu3d_platt']; pa, pb = float(cal['a']), float(cal['b'])
    rows_all = [json.loads(l) for l in open(Path(a.analysis) / 'proposal_rows.jsonl')]; feats_all = np.load(Path(a.analysis) / 'cluster_feats.npz')['feat']
    dec_all = json.load(open(Path(a.analysis) / 'r1_proposals.json'))['decision_rows']
    parts = sorted(set(r['partition'] for r in dec_all)) if not a.partition else [a.partition]
    v = torch.load(a.verifier, map_location='cpu', weights_only=False); use_pt = bool(v['use_pt']); m = MLP(len(v['hand']), use_pt).to(device); m.load_state_dict(v['state']); m.eval()
    out = dict(args=vars(a), partitions={})
    # P_raw per decision from the encoded clouds (baseline MTU3D logits among real candidates)
    praw_cache = {}

    def p_raw(key):
        if key not in praw_cache:
            ident, d = key.split(':'); f = Path(a.encoded) / f'encoded_{ident}_{int(d):04d}.npz'
            if not f.exists(): praw_cache[key] = None
            else:
                z = np.load(f); lg = np.asarray(z['baseline_ground_logits'], np.float64).reshape(-1); real = np.asarray(z['real_obj_mask']).reshape(-1).astype(bool)
                n = min(len(lg), len(real)); lg = lg[:n]; real = real[:n]
                praw_cache[key] = (1.0 / (1.0 + math.exp(-(pa * float(lg[real].max()) + pb)))) if real.any() else 0.0
        return praw_cache[key]

    for part in parts:
        dec = {r['key']: r for r in dec_all if r['partition'] == part}
        sel = [i for i, r in enumerate(rows_all) if abs(r['tau'] - a.tau) < 1e-9 and r['partition'] == part]; rows = [rows_all[i] for i in sel]; feats = feats_all[sel].astype(np.float32)
        for r in rows: r['correct'] = bool(r['purity_target'] >= a.purity)
        if rows:
            Xh = (np.array([hand_features(r, dec[r['key']]['goal']) for r in rows], np.float32) - np.asarray(v['mu'], np.float32)) / np.asarray(v['sd'], np.float32)
            with torch.no_grad(): q = torch.sigmoid(m(torch.tensor(Xh, device=device), torch.tensor(feats, device=device) if use_pt else None)).cpu().numpy()
        else: q = np.zeros(0)
        by_dec = collections.defaultdict(list)
        for i, r in enumerate(rows): by_dec[r['key']].append((float(q[i]), bool(r['correct']), r['center'], r['n']))
        # per-decision statistics among seen decisions
        seen_keys = [k for k, d in dec.items() if d['target_pts'] >= a.min_pts]
        st = dict(n_decisions=len(dec), n_seen=len(seen_keys), seen_with_any_proposal=0, seen_with_correct=0, seen_top_is_correct=0, seen_top_correct_q_ge_theta=0, seen_top_correct_q_ge_theta_and_gt_praw=0, seen_has_true_candidate=0,
                  correct_q_quantiles=None, wrong_q_quantiles=None, praw_quantiles_seen=None)
        cq, wq, pq = [], [], []
        for k in seen_keys:
            c = by_dec.get(k, []); st['seen_has_true_candidate'] += int(bool(dec[k]['has_true_candidate']))
            if not c: continue
            st['seen_with_any_proposal'] += 1; top = max(c, key=lambda t: t[0]); cc = [t for t in c if t[1]]
            if cc: st['seen_with_correct'] += 1; cq.append(max(t[0] for t in cc))
            wq.extend(t[0] for t in c if not t[1])
            if top[1]:
                st['seen_top_is_correct'] += 1
                if top[0] >= a.theta:
                    st['seen_top_correct_q_ge_theta'] += 1; pr = p_raw(k)
                    if pr is not None: pq.append(pr)
                    if pr is not None and top[0] > pr: st['seen_top_correct_q_ge_theta_and_gt_praw'] += 1
        qs = lambda x: {str(p): float(np.quantile(x, p)) for p in (0.1, 0.25, 0.5, 0.75, 0.9)} if len(x) else None
        st['correct_q_quantiles'] = qs(cq); st['wrong_q_quantiles'] = qs(wq); st['praw_quantiles_seen'] = qs(pq)
        # episode anatomy
        by_ep = collections.defaultdict(dict)
        for k, d in dec.items(): by_ep[d['identity']][d['decision']] = d

        def walk(theta, use_praw):
            fail = collections.Counter(); succ = collections.Counter(); detail = []; corr_q_below = []
            for ident, dd in by_ep.items():
                n = next(iter(dd.values()))['bare_n_decisions']; s = next(iter(dd.values()))['bare_success']
                if n is None or s is None or not all(i in dd for i in range(n)): continue
                fired = None; seen = False; had_correct = False; best_cq = -1.0; blocked = False
                for i in range(n):
                    k = dd[i]['key']; c = by_dec.get(k, [])
                    if dd[i]['target_pts'] >= a.min_pts: seen = True
                    if not c: continue
                    if any(t[1] for t in c): had_correct = True; best_cq = max(best_cq, max(t[0] for t in c if t[1]))
                    top = max(c, key=lambda t: t[0])
                    if top[0] < theta: continue
                    if use_praw:
                        pr = p_raw(k)
                        if pr is not None and top[0] <= pr:
                            if top[1]: blocked = True
                            continue
                    fired = (i, top[1]); break
                if s < 0.5:
                    if fired is not None: cat = 'rescued' if fired[1] else 'wrong_fired_first'
                    elif blocked: cat = 'blocked_by_praw'
                    elif had_correct: cat = 'correct_below_theta'; corr_q_below.append(best_cq)
                    elif seen: cat = 'seen_no_correct'
                    else: cat = 'never_seen'
                    fail[cat] += 1; detail.append(dict(identity=ident, goal=next(iter(dd.values()))['goal'], cat=cat, n=n, best_correct_q=best_cq if had_correct else None))
                else:
                    if fired is None: cat = 'no_fire'
                    elif fired[1]: cat = 'fired_correct'
                    elif fired[0] < n - 1: cat = 'broken'
                    else: cat = 'wrong_fired_last'
                    succ[cat] += 1
            return dict(failures=dict(fail), successes=dict(succ), n_failures=sum(fail.values()), n_successes=sum(succ.values()), net=fail.get('rescued', 0) - succ.get('broken', 0),
                        correct_q_below_theta_quantiles=qs(corr_q_below)), detail

        main_theta, detail = walk(a.theta, False); main_praw, _ = walk(a.theta, True)
        sweep = {str(t): walk(t, True)[0] for t in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)}
        sweep_noprw = {str(t): walk(t, False)[0] for t in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)}
        by_goal = collections.defaultdict(collections.Counter)
        for d in detail: by_goal[d['goal']][d['cat']] += 1
        out['partitions'][part] = dict(decision_stats=st, episode_theta_only=main_theta, episode_theta_and_praw=main_praw, theta_sweep_with_praw=sweep, theta_sweep_theta_only=sweep_noprw, failure_by_goal={g: dict(c) for g, c in by_goal.items()}, failure_detail=detail)
        print(part, json.dumps(dict(decision_stats=st, theta_only=main_theta, with_praw=main_praw), default=float), flush=True)
    json.dump(out, open(a.out, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
