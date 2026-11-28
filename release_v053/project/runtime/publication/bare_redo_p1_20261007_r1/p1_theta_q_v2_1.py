"""build-p1 step 4d v2_1 = p1_theta_q_v2.py + review-redo fixes:
  RISK-2: rows only via p1v2_1_rows.load_rows (atomic, run_id-consistent episodes).
  RISK-3: rule-D flags (p1_rule_d_flags_v2_1.py) are MANDATORY (--rule-d); a decision of an evaluated episode without a flag
          row is an ERROR (never False).  --rule-d-off-sensitivity runs without them: the output then carries theta_q = null
          and the grid only under 'sensitivity_rule_d_off' (report only, never selectable).
  RISK-4: the bare outcome is read from bare_outcomes_C.json (schema nav3r-redo-bare-outcomes-C/v1, export_outcomes_C_v1.py of
          bare_redo_confirm_select_20261007_r1) - the outcome under the ADOPTED confirmation rule C, not the record's C0
          success_010m.  Its confirm_rule.adopted must equal --expected-confirm-rule (the components' rule); a missing identity
          is an error.  If C stops the bare trajectory earlier (cf_step not null), only decisions with record step <= cf_step
          exist on the C trajectory (decision at cf_step precedes the STOP action of that step, cf_confirm_eval_v2_x); n and
          the 'broken' condition (i < n - 1) use the truncated decision list.
  MINOR-3: episodes excluded for coverage are reported per partition (count + identities).
Prereg rule unchanged: theta_q in {0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95}, max net = rescued - broken on S2 SELECTION, ties -> the
HIGHER theta; confirmation reported only; no step-A / half-1 override.  Deployed-semantics first-order counterfactual: at decision
i the best of the TOP-16 clusters by verifier q fires iff q >= theta AND rule D did not fire AND q > P_raw(best raw real logit)
AND i >= 4 (earlier insertions are inert, audit F1); rescued / broken / covered as in v2 (purity30 of the firing proposal).
Success keys: success_010m -> outcomes 'success_010m'; success_025m -> outcomes 'stop025' (StopSR@0.25).  Both are reported.
Usage: --rows DIR --verifier PT --calibration JSON --rule-d FILE.jsonl --outcomes bare_outcomes_C.json --expected-confirm-rule VNAME
       --out FILE [--success-key success_010m]   |   ... --rule-d-off-sensitivity (no --rule-d)
"""
import argparse, collections, glob, json, math, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1v2_common as C  # noqa: E402
import p1v2_1_rows as RW  # noqa: E402

THETAS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
OUTCOME_KEY = {'success_010m': 'success_010m', 'success_025m': 'stop025'}
DEPLOYED_P1 = C.P / 'bare_depthspin_rerun_20261006_r1'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--rows', required=True); ap.add_argument('--verifier', required=True); ap.add_argument('--calibration', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--rule-d', default=''); ap.add_argument('--rule-d-off-sensitivity', action='store_true')
    ap.add_argument('--outcomes', required=True); ap.add_argument('--expected-confirm-rule', required=True, help="components' adopted confirmation-rule variant name (confirm_rule.adopted)")
    ap.add_argument('--success-key', default='success_010m', choices=sorted(OUTCOME_KEY)); ap.add_argument('--purity', type=float, default=0.3)
    a = ap.parse_args(); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if bool(a.rule_d) == bool(a.rule_d_off_sensitivity):
        raise SystemExit('exactly one of --rule-d FILE (production) or --rule-d-off-sensitivity (report-only) is required')
    sys.path.insert(0, str(DEPLOYED_P1)); import p1_proposals as PP  # deployed VerifierMLP
    dep_cfg = json.load(open(DEPLOYED_P1 / 'package_config.json')); assert C.sha256_file(DEPLOYED_P1 / 'p1_proposals.py') == dep_cfg['code_sha256']['p1_proposals.py']
    dec, eps, cl, Xp = RW.load_rows(a.rows)
    # ---- RISK-4: bare outcomes under the adopted confirmation rule C
    oc = json.load(open(a.outcomes)); oc_sha = C.sha256_file(a.outcomes)
    if oc.get('schema') != 'nav3r-redo-bare-outcomes-C/v1': raise RuntimeError(f'outcomes schema {oc.get("schema")!r}')
    if oc['confirm_rule'].get('adopted') != a.expected_confirm_rule:
        raise RuntimeError(f'outcomes confirm_rule {oc["confirm_rule"]} != components rule {a.expected_confirm_rule!r}')
    missing = sorted(i[:12] for i in eps if i not in oc['episodes'])
    if missing: raise RuntimeError(f'{len(missing)} identities missing from {a.outcomes}: {missing[:5]}')
    recs, _ = C.load_records(sorted(glob.glob(str(C.CAP / 'runs/cap_train_chunk*'))))
    # ---- verifier q (deployed inference: fp32 hand normalised in fp32, fp32 cluster-mean PTv3 feature)
    v = torch.load(a.verifier, map_location='cpu', weights_only=False); m = PP.VerifierMLP(PP.HAND_DIM, bool(v['use_pt'])).to(device); m.load_state_dict(v['state']); m.eval()
    mu = np.asarray(v['mu'], np.float32); sd = np.asarray(v['sd'], np.float32)
    with torch.no_grad():
        xh = torch.tensor((np.array([r['hand'] for r in cl], np.float32) - mu) / sd, dtype=torch.float32, device=device)
        q = torch.sigmoid(m(xh, torch.tensor(Xp, device=device) if v['use_pt'] else None)).cpu().numpy() if len(cl) else np.zeros(0)
    cal = json.load(open(a.calibration))['mtu3d_platt']; pa, pb = float(cal['a']), float(cal['b'])
    p_raw = lambda lg: 1.0 / (1.0 + math.exp(-(pa * float(lg) + pb))) if lg is not None else 0.0
    # ---- RISK-3: rule-D flags (mandatory in production)
    rule_d = {}; rd_prov = None
    if a.rule_d:
        with open(a.rule_d) as f:
            rd_prov = json.loads(f.readline())['provenance']
            for l in f:
                x = json.loads(l); k = f"{x['identity']}:{int(x['decision'])}"
                if k in rule_d: raise RuntimeError(f'duplicate rule-D row {k[:20]}')
                rule_d[k] = bool(x['rule_d_fired'])
        if rd_prov.get('test_theta_d') and '/tests/' not in str(Path(a.out).resolve()):
            raise RuntimeError('rule-D flags from --test-theta-d are only allowed for test outputs')
    best_by_dec = {}
    for i, r in enumerate(cl):
        k = r['key']
        if k not in best_by_dec or q[i] > best_by_dec[k][0]:
            best_by_dec[k] = (float(q[i]), r['purity_target'] >= a.purity, r['rank'])
    by_ep = collections.defaultdict(dict)
    for k, d in dec.items(): by_ep[d['identity']][d['decision']] = d

    def trajectory(ident):
        """decisions of the bare trajectory under rule C: record decisions with step <= cf_step (all when cf_step is null)."""
        o = oc['episodes'][ident]; trace = recs[ident]['decision_trace']; cf = o.get('cf_step')
        n = len(trace) if cf is None else sum(1 for t in trace if int(t['step']) <= int(cf))
        assert all(int(trace[i]['step']) <= int(cf) for i in range(n)) if cf is not None else True
        return n, o

    def policy(pn, theta, sem, skey, use_rule_d):
        o_ = dict(covered=0, failures=0, successes=0, rescued=0, broken=0, triggered=0, triggered_inert_index_lt4=0, vetoed_p_raw=0, vetoed_rule_d=0, truncated_by_C=0)
        for ident, dd in by_ep.items():
            e = eps[ident]
            if e['partition'] != pn: continue
            n, oc_e = trajectory(ident); succ = oc_e[OUTCOME_KEY[skey]]
            if succ is None: raise RuntimeError(f'outcome {skey} missing for {ident[:12]}')
            if not all(i in dd for i in range(n)): continue
            succ = bool(succ); o_['covered'] += 1; o_['failures'] += int(not succ); o_['successes'] += int(succ); o_['truncated_by_C'] += int(n < int(e['n_decisions_record'])); first = None
            for i in range(n):
                key = dd[i]['key']
                if use_rule_d and key not in rule_d: raise RuntimeError(f'rule-D flag missing for {key[:20]} (never treated as False)')
                b = best_by_dec.get(key)
                if b is None or b[0] < theta: continue
                if sem == 'deployed':
                    if use_rule_d and rule_d[key]: o_['vetoed_rule_d'] += 1; continue
                    if b[0] <= p_raw(dd[i].get('best_raw_logit')): o_['vetoed_p_raw'] += 1; continue
                    if i < C.MIN_OBJECT_DECISION_INDEX: o_['triggered_inert_index_lt4'] += 1; continue
                first = (i, b[1]); break
            if first is None: continue
            o_['triggered'] += 1
            if not succ and first[1]: o_['rescued'] += 1
            if succ and not first[1] and first[0] < n - 1: o_['broken'] += 1
        o_['net'] = o_['rescued'] - o_['broken']; o_['net_pp'] = 100.0 * o_['net'] / max(o_['covered'], 1); return o_

    excluded = {}
    for pn in ('training', 'selection', 'confirmation'):
        ex = []
        for ident, dd in by_ep.items():
            if eps[ident]['partition'] != pn: continue
            n, _ = trajectory(ident); miss = [i for i in range(n) if i not in dd]
            if miss: ex.append(dict(identity=ident, n_decisions_C=n, missing_decisions=miss[:10]))
        excluded[pn] = dict(n_episodes=sum(1 for i in by_ep if eps[i]['partition'] == pn), n_excluded=len(ex), excluded=ex)
    use_rd = bool(a.rule_d)
    res = dict(args=vars(a), platt=dict(a=pa, b=pb), n_clusters=len(cl), n_decisions=len(dec), n_episodes=len(eps), rows_run_ids=sorted({e['run_id'] for e in eps.values()}),
               label_stub=sorted({bool(e.get('label_stub')) for e in eps.values()}), coverage_exclusions=excluded,
               outcomes=dict(path=a.outcomes, sha256=oc_sha, confirm_rule=oc['confirm_rule'], confirm_select_sha256=oc.get('confirm_select_sha256'), changed_vs_C0=oc.get('changed_vs_C0')),
               rule_d=dict(path=a.rule_d or None, sha256=C.sha256_file(a.rule_d) if a.rule_d else None, provenance=rd_prov, used=use_rd),
               script_sha256=C.sha256_file(Path(__file__).resolve()), grids={})
    for skey in sorted(OUTCOME_KEY):
        for sem in ('deployed', 'v1_semantics'):
            grid = {th: policy('selection', th, sem, skey, use_rd) for th in THETAS}
            th = max(THETAS, key=lambda t: (grid[t]['net'], t))   # prereg: max net, ties -> higher theta
            res['grids'][f'{sem}|{skey}'] = dict(selection_grid={str(t): grid[t] for t in THETAS}, theta=th, selection=grid[th], confirmation=policy('confirmation', th, sem, skey, use_rd),
                                                 confirmation_grid={str(t): policy('confirmation', t, sem, skey, use_rd) for t in THETAS})
    chosen = res['grids'][f'deployed|{a.success_key}']['theta']
    if use_rd:
        res['theta_q'] = chosen; res['theta_q_rule'] = f'max net on S2 selection, ties -> higher theta; deployed semantics incl. rule-D veto; outcome {a.success_key} under rule {a.expected_confirm_rule}'
    else:
        res['theta_q'] = None; res['sensitivity_rule_d_off'] = dict(theta=chosen, note='REPORT ONLY - rule-D veto omitted; not selectable')
    json.dump(res, open(a.out, 'w'), indent=1, default=float)
    for k, g in res['grids'].items(): print(k, 'theta', g['theta'], 'sel', {x: g['selection'][x] for x in ('covered', 'rescued', 'broken', 'net')}, 'conf', {x: g['confirmation'][x] for x in ('covered', 'rescued', 'broken', 'net')})
    print('coverage exclusions', {p: (v['n_excluded'], v['n_episodes']) for p, v in excluded.items()}); print('theta_q =', res['theta_q'], '' if use_rd else '(rule-D-off sensitivity only)')


if __name__ == '__main__':
    main()
