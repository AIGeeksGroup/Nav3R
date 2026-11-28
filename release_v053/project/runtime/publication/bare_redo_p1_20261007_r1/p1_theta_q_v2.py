"""build-p1 step 4d: theta_q by the PREREGISTERED rule with a DEPLOYED-SEMANTICS first-order counterfactual (audit M2 / F5 / F1).

Prereg rule (PREREG_P1_CLOSEDLOOP_ZH.md; PREREG_R1R2_ZH.md; PREREG_S1_P1D_ZH.md; grid = r1_train_verifier_v1.THETAS):
  theta_q in {0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95}; choose the max episode-level net = rescued - broken on the S2
  SELECTION partition, ties -> the HIGHER theta; confirmation is reported only.  No step-A / half-1 override.
Counterfactual on the fixed bare trajectory (one row per decision of the record; first EFFECTIVE firing decides):
  deployed: at decision i the proposal set = TOP-16 clusters (by mean p); best = argmax verifier q; fires iff q_best >= theta
            AND q_best > P_raw(best raw MTU3D logit among real candidates, Platt a/b of p1_calibrate_v2) [AND rule D not fired,
            only with --rule-d] AND i >= 4 (MTU3D object decisions start at index 4; earlier insertions are inert, audit F1);
  rescued = bare failure and the firing proposal has purity_target >= 0.3; broken = bare success, firing proposal not
  purity30-correct and i < n_decisions - 1 (v1 definitions); covered = every decision of the record has a row.
  v1-semantics grid (no P_raw / index / rule-D condition, top-16 rows) is reported for comparison only.
Bare outcome key: --success-key (success_010m = standard SR@0.10, or success_025m); BOTH grids are always reported.
Usage: --rows DIR --verifier PT --calibration JSON --out FILE [--success-key success_010m] [--rule-d FILE.jsonl]
"""
import argparse, collections, json, math, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1v2_common as C  # noqa: E402
from p1_train_verifier_v2 import load_rows  # noqa: E402

THETAS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--rows', required=True); ap.add_argument('--verifier', required=True); ap.add_argument('--calibration', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--success-key', default='success_010m', choices=['success_010m', 'success_025m']); ap.add_argument('--purity', type=float, default=0.3)
    ap.add_argument('--rule-d', default='', help='jsonl rows {identity, decision, rule_d_fired} from the redo identity head (optional veto, as deployed)')
    a = ap.parse_args(); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sys.path.insert(0, str(C.P / 'bare_depthspin_rerun_20261006_r1')); import p1_proposals as PP  # deployed VerifierMLP
    dec, eps, cl, Xp = load_rows(a.rows)
    v = torch.load(a.verifier, map_location='cpu', weights_only=False); m = PP.VerifierMLP(PP.HAND_DIM, bool(v['use_pt'])).to(device); m.load_state_dict(v['state']); m.eval()
    mu = np.asarray(v['mu'], np.float32); sd = np.asarray(v['sd'], np.float32)
    with torch.no_grad():   # deployed inference: float32 hand features normalised in float32, fp32 cluster-mean PTv3 feature
        xh = torch.tensor((np.array([r['hand'] for r in cl], np.float32) - mu) / sd, dtype=torch.float32, device=device)
        q = torch.sigmoid(m(xh, torch.tensor(Xp, device=device) if v['use_pt'] else None)).cpu().numpy() if len(cl) else np.zeros(0)
    cal = json.load(open(a.calibration))['mtu3d_platt']; pa, pb = float(cal['a']), float(cal['b'])
    p_raw = lambda lg: 1.0 / (1.0 + math.exp(-(pa * float(lg) + pb))) if lg is not None else 0.0
    rule_d = {}
    if a.rule_d:
        for l in open(a.rule_d):
            x = json.loads(l); rule_d[f"{x['identity']}:{int(x['decision'])}"] = bool(x['rule_d_fired'])
    best_by_dec = {}
    for i, r in enumerate(cl):
        k = r['key']
        if k not in best_by_dec or q[i] > best_by_dec[k][0]:
            best_by_dec[k] = (float(q[i]), r.get('purity_target', 0.0) >= a.purity, r['rank'])
    by_ep = collections.defaultdict(dict)
    for k, d in dec.items():
        if d['identity'] in eps: by_ep[d['identity']][d['decision']] = d

    def policy(pn, theta, sem, skey):
        o = dict(covered=0, failures=0, successes=0, rescued=0, broken=0, triggered=0, triggered_inert_index_lt4=0, vetoed_p_raw=0, vetoed_rule_d=0)
        for ident, dd in by_ep.items():
            e = eps[ident]
            if e['partition'] != pn: continue
            n = int(e['n_decisions_record']); succ = e['outcome'].get(skey)
            if succ is None or not all(i in dd for i in range(n)): continue
            succ = bool(succ); o['covered'] += 1; o['failures'] += int(not succ); o['successes'] += int(succ); first = None
            for i in range(n):
                b = best_by_dec.get(dd[i]['key'])
                if b is None or b[0] < theta: continue
                if sem == 'deployed':
                    if b[0] <= p_raw(dd[i].get('best_raw_logit')): o['vetoed_p_raw'] += 1; continue
                    if rule_d.get(dd[i]['key'], False): o['vetoed_rule_d'] += 1; continue
                    if i < C.MIN_OBJECT_DECISION_INDEX: o['triggered_inert_index_lt4'] += 1; continue
                first = (i, b[1]); break
            if first is None: continue
            o['triggered'] += 1
            if not succ and first[1]: o['rescued'] += 1
            if succ and not first[1] and first[0] < n - 1: o['broken'] += 1
        o['net'] = o['rescued'] - o['broken']; o['net_pp'] = 100.0 * o['net'] / max(o['covered'], 1); return o

    res = dict(args=vars(a), platt=dict(a=pa, b=pb), n_clusters=len(cl), n_decisions=len(dec), n_episodes=len(eps), rule_d_rows=len(rule_d), grids={})
    for skey in ('success_010m', 'success_025m'):
        for sem in ('deployed', 'v1_semantics'):
            grid = {th: policy('selection', th, sem, skey) for th in THETAS}
            th = max(THETAS, key=lambda t: (grid[t]['net'], t))   # prereg: max net, ties -> higher theta
            res['grids'][f'{sem}|{skey}'] = dict(selection_grid={str(t): grid[t] for t in THETAS}, theta=th, selection=grid[th], confirmation=policy('confirmation', th, sem, skey),
                                                 confirmation_grid={str(t): policy('confirmation', t, sem, skey) for t in THETAS})
    res['theta_q'] = res['grids'][f'deployed|{a.success_key}']['theta']; res['theta_q_rule'] = 'max net on S2 selection, ties -> higher theta; deployed-semantics counterfactual; ' + a.success_key
    json.dump(res, open(a.out, 'w'), indent=1, default=float)
    for k, g in res['grids'].items(): print(k, 'theta', g['theta'], 'sel', {x: g['selection'][x] for x in ('covered', 'rescued', 'broken', 'net')}, 'conf', {x: g['confirmation'][x] for x in ('covered', 'rescued', 'broken', 'net')})
    print('theta_q =', res['theta_q'])


if __name__ == '__main__':
    main()
