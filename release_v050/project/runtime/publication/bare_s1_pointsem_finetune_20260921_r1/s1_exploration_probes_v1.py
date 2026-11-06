"""Three cheap exploration-side probes on existing artefacts (analysis only).
 A. MTU3D frontier-choice bias: regret of argmax(logit - lambda * dist_agent) for a lambda grid (selection picks, confirmation confirms),
    plus regret split by whether the chosen frontier is the nearest / farthest one.
 B. 'Near but unseen' never_seen failures: at the decision of closest approach, geodesic vs euclidean distance to the nearest goal
    viewpoint (ratio ~1 => same room / line of sight plausible; >>1 => behind walls => frontier-choice problem).
 C. Partial-evidence coverage for a 'go-look' rule: failure episodes with a goal-class cluster (any size, any q) whose purity >= 0.3
    at some decision, split by whether the P1 rule already fires (q >= theta) or not; and the analogous count on successes (risk).
mtu3d env, CPU.  Usage: --pooled DIR --anatomy exploration_anatomy_train600.json --recall ft_e2_tau05_t09_mp30.json
                        --proposal-rows r1_ft_e2/proposal_rows.jsonl --r1 r1_ft_e2 --verifier PT --out FILE
"""
import argparse, collections, json, sys
from pathlib import Path
import numpy as np
import torch

R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
sys.path.insert(0, str(R / 'publication/bare_r2_pointwise_semantics_20260920_r1'))
GOAL_CATS = ['bed', 'chair', 'plant', 'sofa', 'toilet', 'tv_monitor']


def regret_of(score_fn, meta, idx):
    by = collections.defaultdict(list)
    for i in idx: by[meta[i]['decision']].append(i)
    regs = []; top1 = []
    for ii in by.values():
        if len(ii) < 2: continue
        d = np.array([meta[i]['dist'] for i in ii]); pick = ii[int(np.argmax([score_fn(i) for i in ii]))]
        regs.append(meta[pick]['dist'] - d.min()); top1.append(float(meta[pick]['dist'] <= d.min() + 1e-6))
    return dict(n=len(regs), regret=float(np.mean(regs)), regret_median=float(np.median(regs)), top1=float(np.mean(top1)))


def probe_a(a, out):
    z = np.load(Path(a.pooled) / 'pooled.npz'); scal = z['scal']; meta = json.load(open(Path(a.pooled) / 'meta.json'))
    part = np.array([m['partition'] for m in meta]); se = np.where(part == 'selection')[0]; co = np.where(part == 'confirmation')[0]; tr = np.where(part == 'training')[0]
    dist_agent = scal[:, 0]; logit = scal[:, 11]; res = {}
    for lam in (0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 5.0):
        res[f'lam_{lam}'] = {p: regret_of(lambda i: logit[i] - lam * dist_agent[i], meta, idx) for p, idx in (('selection', se), ('confirmation', co), ('training', tr))}
    res['nearest_frontier'] = {p: regret_of(lambda i: -dist_agent[i], meta, idx) for p, idx in (('selection', se), ('confirmation', co))}
    res['farthest_frontier'] = {p: regret_of(lambda i: dist_agent[i], meta, idx) for p, idx in (('selection', se), ('confirmation', co))}
    # where does MTU3D's pick sit in the distance order, and how does regret depend on it
    by = collections.defaultdict(list)
    for i in range(len(meta)): by[meta[i]['decision']].append(i)
    rank_pos = collections.Counter(); reg_by_pos = collections.defaultdict(list); best_by_pos = collections.Counter()
    for ii in by.values():
        if len(ii) < 2 or meta[ii[0]]['partition'] == 'training': continue
        ch = [i for i in ii if meta[i]['chosen']]
        if not ch: continue
        order = np.argsort([dist_agent[i] for i in ii]); pos = int(np.where(np.array(ii)[order] == ch[0])[0][0]); q = 'nearest' if pos == 0 else ('farthest' if pos == len(ii) - 1 else 'middle')
        rank_pos[q] += 1; d = np.array([meta[i]['dist'] for i in ii]); reg_by_pos[q].append(meta[ch[0]]['dist'] - d.min())
        best = ii[int(np.argmin(d))]; bpos = int(np.where(np.array(ii)[order] == best)[0][0]); best_by_pos['nearest' if bpos == 0 else ('farthest' if bpos == len(ii) - 1 else 'middle')] += 1
    res['mtu3d_pick_position'] = {q: dict(n=rank_pos[q], regret=float(np.mean(reg_by_pos[q]))) for q in rank_pos}; res['oracle_best_position'] = dict(best_by_pos)
    out['A_frontier_bias'] = res; print('A', json.dumps({k: v for k, v in res.items() if k in ('lam_0.0', 'lam_0.3', 'lam_0.8', 'nearest_frontier', 'mtu3d_pick_position', 'oracle_best_position')}, default=float), flush=True)


def probe_b(a, out):
    an = json.load(open(a.anatomy)); res = collections.Counter(); ratios = []; rows = []
    for ep in an['episodes']:
        if ep['cat'] != 'never_seen': continue
        ds = [(d['d_agent'], d) for d in ep['decisions'] if d.get('d_agent') is not None]
        if not ds: res['no_pose'] += 1; continue
        dmin, dec = min(ds, key=lambda t: t[0])
        if dmin > 3.0: res['never_within_3m'] += 1; continue
        # euclidean distance from the agent pose to the nearest goal viewpoint is not stored; use the frontier geometry as a proxy:
        # if some frontier at that decision is within 1.5 m geodesic of a goal viewpoint AND was not chosen -> 'door not taken'
        fr = dec.get('frontier_dists') or []; near_fr = [x for x in fr if x is not None and x <= 1.5]
        chosen_near = dec.get('d_chosen') is not None and dec['d_chosen'] <= 1.5
        if near_fr and not chosen_near: res['near_frontier_available_not_taken'] += 1
        elif near_fr and chosen_near: res['near_frontier_taken_still_unseen'] += 1
        else: res['no_near_frontier_at_closest_approach'] += 1
        rows.append(dict(identity=ep['identity'], goal=ep['goal'], dmin=dmin, step=dec['step'], n_frontiers=len(fr), d_best=dec.get('d_best'), d_chosen=dec.get('d_chosen'), is_object=dec['is_object']))
    out['B_near_but_unseen'] = dict(counts=dict(res), rows=rows); print('B', dict(res), flush=True)


def probe_c(a, out):
    from r1_train_verifier_v1 import hand_features, MLP
    rows = [json.loads(l) for l in open(a.proposal_rows)]; dec = {r['key']: r for r in json.load(open(Path(a.r1) / 'r1_proposals.json'))['decision_rows']}
    feats = np.load(Path(a.r1) / 'cluster_feats.npz')['feat']
    sel = [i for i, r in enumerate(rows) if abs(r['tau'] - 0.5) < 1e-9]; rows5 = [rows[i] for i in sel]; f5 = feats[sel].astype(np.float32)
    v = torch.load(a.verifier, map_location='cpu', weights_only=False); m = MLP(len(v['hand']), bool(v['use_pt'])); m.load_state_dict(v['state']); m.eval()
    Xh = (np.array([hand_features(r, dec[r['key']]['goal']) for r in rows5], np.float32) - np.asarray(v['mu'], np.float32)) / np.asarray(v['sd'], np.float32)
    with torch.no_grad(): q = torch.sigmoid(m(torch.tensor(Xh), torch.tensor(f5) if v['use_pt'] else None)).numpy()
    by_dec = collections.defaultdict(list)
    for i, r in enumerate(rows5): by_dec[r['key']].append((float(q[i]), r['purity_target'] >= 0.3, r['n']))
    by_ep = collections.defaultdict(dict)
    for k, d in dec.items(): by_ep[d['identity']][d['decision']] = d
    res = {}
    for part in ('selection', 'confirmation', 'training'):
        c = collections.Counter()
        for ident, dd in by_ep.items():
            d0 = next(iter(dd.values()))
            if d0['partition'] != part: continue
            n = d0['bare_n_decisions']; s = d0['bare_success']
            if n is None or s is None or not all(i in dd for i in range(n)): continue
            fired_correct = fired_wrong = soft_correct = soft_wrong_only = False
            for i in range(n):
                cl = by_dec.get(dd[i]['key'], [])
                if not cl: continue
                top = max(cl, key=lambda t: t[0])
                if top[0] >= 0.9:
                    if top[1]: fired_correct = True
                    else: fired_wrong = True
                    break
                # soft evidence: best cluster with 0.5 <= q < 0.9
                soft = [t for t in cl if 0.5 <= t[0] < 0.9]
                if soft:
                    st = max(soft, key=lambda t: t[0])
                    if st[1]: soft_correct = True
                    else: soft_wrong_only = True
            key = 'failure' if s < 0.5 else 'success'; c[f'{key}_total'] += 1
            if fired_correct: c[f'{key}_hard_fires_correct'] += 1
            elif fired_wrong: c[f'{key}_hard_fires_wrong'] += 1
            elif soft_correct: c[f'{key}_soft_correct_available'] += 1
            elif soft_wrong_only: c[f'{key}_soft_wrong_only'] += 1
            else: c[f'{key}_no_evidence'] += 1
        res[part] = dict(c)
    out['C_go_look_coverage'] = res; print('C', json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--pooled', required=True); ap.add_argument('--anatomy', required=True); ap.add_argument('--proposal-rows', required=True); ap.add_argument('--r1', required=True); ap.add_argument('--verifier', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); out = {}
    probe_a(a, out); probe_b(a, out); probe_c(a, out)
    json.dump(out, open(a.out, 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
