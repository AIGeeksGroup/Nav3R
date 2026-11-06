"""build-p1 (user decision 2026-10-08, PREREG_P1_E1P1_SELECT_ZH.md): (theta_q, persist) of P1 for the NO-HEAD primary contrast
'MTU3D + P1' vs 'MTU3D' (no identity head, no rule D, no M1/M2; E1 stop logic = C0 confirmation).  TRAIN only.
Reuses p1_theta_q_v2_1 logic (rows via p1v2_1_rows.load_rows, deployed VerifierMLP inference, Platt P_raw, bare_outcomes_C.json
with confirm_rule.adopted == C0) with the E1 deployed semantics: NO rule-D veto; a decision QUALIFIES iff the best of the top-16
clusters by verifier q has q >= theta_q and q > P_raw; persistence exactly as p1_proposals.PointProposer (streak +1 if the
previous decision index qualified and the qualifying centre moved <= persist_radius_m 1.0, else 1; non-qualifying decisions do not
touch the streak; insertion at every decision with streak >= persist); an insertion takes effect only at decision index >= 4
(MTU3D min_decision_num, audit F1), earlier ones are inert.  First effective insertion -> rescued (bare failure, purity30) /
broken (bare success, not purity30, i < n - 1).  Grid theta_q {0.3..0.95} x persist {1, 2}; PREREGISTERED choice on S2 SELECTION:
max net, ties -> higher theta_q, then persist 2; confirmation report only.  Also: first-trigger precision, trigger / inert / veto /
pending counts, scene-cluster bootstrap of the selection net (10,000, seed 20260919), and a diagnostic (no selection) of the
precision of accepted first triggers by category and regime at the chosen cell.
Usage: --rows DIR --verifier PT --calibration JSON --outcomes JSON --labels DIR --prereg MD --prereg-sha256 HEX --out FILE
"""
import argparse, collections, glob, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1v2_common as C  # noqa: E402
import p1v2_1_rows as RW  # noqa: E402

THETAS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]; PERSISTS = [1, 2]; PERSIST_RADIUS_M = 1.0
DEPLOYED_P1 = C.P / 'bare_depthspin_rerun_20261006_r1'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--rows', required=True); ap.add_argument('--verifier', required=True); ap.add_argument('--calibration', required=True)
    ap.add_argument('--outcomes', required=True); ap.add_argument('--labels', required=True); ap.add_argument('--prereg', required=True); ap.add_argument('--prereg-sha256', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--purity', type=float, default=0.3); ap.add_argument('--n-boot', type=int, default=10000); ap.add_argument('--sens-ref', default='')
    a = ap.parse_args(); out = Path(a.out)
    if out.exists(): raise SystemExit(f'refusing to overwrite {out}')
    if C.sha256_file(a.prereg) != a.prereg_sha256: raise SystemExit('prereg file changed after its sha was recorded')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sys.path.insert(0, str(DEPLOYED_P1)); import p1_proposals as PP
    dep_cfg = json.load(open(DEPLOYED_P1 / 'package_config.json')); assert C.sha256_file(DEPLOYED_P1 / 'p1_proposals.py') == dep_cfg['code_sha256']['p1_proposals.py']
    dec, eps, cl, Xp = RW.load_rows(a.rows)
    oc = json.load(open(a.outcomes))
    if oc.get('schema') != 'nav3r-redo-bare-outcomes-C/v1' or oc['confirm_rule'].get('adopted') != 'C0': raise RuntimeError(f'outcomes must be the C0 file: {oc.get("schema")} {oc.get("confirm_rule")}')
    missing = [i[:12] for i in eps if i not in oc['episodes']]
    if missing: raise RuntimeError(f'identities missing from outcomes: {missing[:5]}')
    recs, _ = C.load_records(sorted(glob.glob(str(C.CAP / 'runs/cap_train_chunk*'))))
    v = torch.load(a.verifier, map_location='cpu', weights_only=False); m = PP.VerifierMLP(PP.HAND_DIM, bool(v['use_pt'])).to(device); m.load_state_dict(v['state']); m.eval()
    mu = np.asarray(v['mu'], np.float32); sd = np.asarray(v['sd'], np.float32)
    with torch.no_grad():
        xh = torch.tensor((np.array([r['hand'] for r in cl], np.float32) - mu) / sd, dtype=torch.float32, device=device)
        q = torch.sigmoid(m(xh, torch.tensor(Xp, device=device) if v['use_pt'] else None)).cpu().numpy() if len(cl) else np.zeros(0)
    cal = json.load(open(a.calibration))['mtu3d_platt']; pa, pb = float(cal['a']), float(cal['b'])
    p_raw = lambda lg: 1.0 / (1.0 + math.exp(-(pa * float(lg) + pb))) if lg is not None else 0.0
    best_by_dec = {}
    for i, r in enumerate(cl):   # deployed: best = argmax q among the (top-16) proposals; its centre is meta[best]['center_habitat']
        k = r['key']
        if k not in best_by_dec or q[i] > best_by_dec[k]['q']:
            best_by_dec[k] = dict(q=float(q[i]), ok=r['purity_target'] >= a.purity, ctr=np.asarray(r['center'], np.float64), rank=r['rank'], purity=r['purity_target'],
                                  target_seen=r.get('target_seen'), overlaps=r.get('overlaps_candidate'), n_pts=r['n'])
    by_ep = collections.defaultdict(dict)
    for k, d in dec.items(): by_ep[d['identity']][d['decision']] = d
    labels = {}
    for f in sorted(glob.glob(a.labels + '/*/labels_*.jsonl')):
        for l in open(f):
            if l.strip():
                x = json.loads(l); labels[f"{x['identity']}:{x['decision_index']}"] = x

    def episode(ident, theta, persist):
        """-> (status, first) ; status None if not covered.  first = dict or None; counters for the cell."""
        dd = by_ep[ident]; n = len(recs[ident]['decision_trace']); o = oc['episodes'][ident]
        if o.get('cf_step') is not None: raise RuntimeError('C0 outcomes must have cf_step null')
        if not all(i in dd for i in range(n)): return None, None, None
        cnt = collections.Counter(); streak = None   # (last qualifying index, length, centre)
        for i in range(n):
            b = best_by_dec.get(dd[i]['key'])
            if b is None or b['q'] < theta: continue
            if b['q'] <= p_raw(dd[i].get('best_raw_logit')): cnt['vetoed_p_raw'] += 1; continue
            if streak is not None and streak[0] == i - 1 and float(np.linalg.norm(b['ctr'] - streak[2])) <= PERSIST_RADIUS_M:
                streak = (i, streak[1] + 1, b['ctr'])
            else:
                streak = (i, 1, b['ctr'])
            if streak[1] < persist: cnt['persistence_pending'] += 1; continue
            if i < C.MIN_OBJECT_DECISION_INDEX: cnt['inert_index_lt4'] += 1; continue
            return bool(o['success_010m']), dict(i=i, n=n, **{k: b[k] for k in ('q', 'ok', 'rank', 'purity', 'target_seen', 'overlaps', 'n_pts')}), cnt
        return bool(o['success_010m']), None, cnt

    def cell(pn, theta, persist):
        res = dict(covered=0, failures=0, successes=0, rescued=0, broken=0, triggered=0, first_trigger_correct=0, vetoed_p_raw=0, persistence_pending=0, inert_index_lt4=0)
        per_scene = collections.defaultdict(int); firsts = []
        for ident in sorted(by_ep):
            if eps[ident]['partition'] != pn: continue
            succ, first, cnt = episode(ident, theta, persist)
            if succ is None: continue
            res['covered'] += 1; res['failures'] += int(not succ); res['successes'] += int(succ)
            for k_ in ('vetoed_p_raw', 'persistence_pending', 'inert_index_lt4'): res[k_] += cnt[k_]
            per_scene[eps[ident]['scene']] += 0
            if first is None: continue
            res['triggered'] += 1; res['first_trigger_correct'] += int(first['ok']); firsts.append(dict(first, identity=ident, bare_success=succ))
            if not succ and first['ok']: res['rescued'] += 1; per_scene[eps[ident]['scene']] += 1
            if succ and not first['ok'] and first['i'] < first['n'] - 1: res['broken'] += 1; per_scene[eps[ident]['scene']] -= 1
        res['net'] = res['rescued'] - res['broken']; res['net_pp'] = 100.0 * res['net'] / max(res['covered'], 1)
        res['first_trigger_precision'] = res['first_trigger_correct'] / res['triggered'] if res['triggered'] else None
        return res, per_scene, firsts

    def boot(per_scene):
        sc = np.array(list(per_scene.values()), np.float64); rng = np.random.default_rng(20260919)
        if not len(sc): return None
        bs = sc[rng.integers(0, len(sc), (a.n_boot, len(sc)))].sum(1)
        return dict(n_scenes=int(len(sc)), net=float(sc.sum()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], p_net_le_0=float((bs <= 0).mean()))

    grid = {}
    for th in THETAS:
        for ps in PERSISTS:
            sel, sel_sc, _ = cell('selection', th, ps); con, _, _ = cell('confirmation', th, ps); tra, _, _ = cell('training', th, ps)
            grid[f'{th}|{ps}'] = dict(theta_q=th, persist=ps, selection=sel, selection_boot=boot(sel_sc), confirmation=con, training_report=tra)
    choice = max(grid.values(), key=lambda g: (g['selection']['net'], g['theta_q'], g['persist']))   # prereg: max net, ties -> higher theta, then persist 2
    th, ps = choice['theta_q'], choice['persist']
    # consistency check vs the v2_1 rule-D-off sensitivity (persist 1 must reproduce it exactly)
    sens_check = None
    if a.sens_ref:
        ref = json.load(open(a.sens_ref))['grids']['deployed|success_010m']['selection_grid']
        sens_check = {t: dict(ref=(ref[str(t)]['rescued'], ref[str(t)]['broken'], ref[str(t)]['triggered']), mine=(grid[f'{t}|1']['selection']['rescued'], grid[f'{t}|1']['selection']['broken'], grid[f'{t}|1']['selection']['triggered'])) for t in THETAS}
        sens_check = dict(rows=sens_check, all_equal=all(v_['ref'] == v_['mine'] for v_ in sens_check.values()))
    # diagnostic (no selection): precision of accepted first triggers at the chosen cell, by category and regime, per partition
    diag = {}
    for pn in ('training', 'selection', 'confirmation'):
        _, _, firsts = cell(pn, th, ps); D = collections.defaultdict(lambda: [0, 0])
        for f_ in firsts:
            ident = f_['identity']; key = f"{ident}:{f_['i']}"; lab = labels.get(key); cat = str(recs[ident]['object_category']).strip().lower()
            has_true = (bool(lab['positives']) if lab is not None else None)
            for g_, val in (('category', cat), ('bare_outcome', 'bare_success' if f_['bare_success'] else 'bare_failure'), ('mtu3d_has_true_candidate', has_true),
                            ('target_seen_at_trigger', f_['target_seen']), ('proposal_overlaps_mtu3d_candidate', f_['overlaps']), ('winner_rank_top16', 'rank0' if f_['rank'] == 0 else 'rank1+'),
                            ('trigger_index', '4-6' if f_['i'] <= 6 else ('7-12' if f_['i'] <= 12 else '13+'))):
                D[f'{g_}={val}'][0] += 1; D[f'{g_}={val}'][1] += int(f_['ok'])
        diag[pn] = {k_: dict(n=v_[0], correct=v_[1], precision=(v_[1] / v_[0] if v_[0] else None)) for k_, v_ in sorted(D.items())}
    prov = dict(rows=str(Path(a.rows).resolve()), rows_run_ids=sorted({e['run_id'] for e in eps.values()}), n_episodes=len(eps), label_stub=sorted({bool(e.get('label_stub')) for e in eps.values()}),
                verifier=a.verifier, verifier_sha256=C.sha256_file(a.verifier), calibration=a.calibration, calibration_sha256=C.sha256_file(a.calibration), platt=dict(a=pa, b=pb),
                outcomes=a.outcomes, outcomes_sha256=C.sha256_file(a.outcomes), confirm_rule=oc['confirm_rule'], confirm_select_sha256=oc.get('confirm_select_sha256'),
                labels=a.labels, prereg=a.prereg, prereg_sha256=a.prereg_sha256, script_sha256=C.sha256_file(Path(__file__).resolve()), rows_module_sha256=C.sha256_file(Path(RW.__file__).resolve()),
                p1_proposals_sha256=C.sha256_file(DEPLOYED_P1 / 'p1_proposals.py'), created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    res = dict(schema='nav3r-p1-e1p1-select/v1', theta_q=th, persist=ps, persist_radius_m=PERSIST_RADIUS_M,
               theta_q_source=dict(cell=f'{th}|{ps}', rule='PREREG_P1_E1P1_SELECT_ZH.md: max selection net (rescued - broken), ties -> higher theta_q, then persist 2', selection=choice['selection'], selection_boot=choice['selection_boot'], confirmation=choice['confirmation']),
               persist_source='same cell as theta_q (joint grid choice)', semantics=dict(rule_d=False, min_object_decision_index=C.MIN_OBJECT_DECISION_INDEX, top_k=C.P1_FIXED['max_proposals'], p_raw=True, outcome='success_010m (C0, bare_outcomes_C.json)', purity=a.purity),
               grid=grid, sens_check_vs_v2_1_rule_d_off=sens_check, diagnostic_first_trigger_precision=diag, provenance=prov)
    tmp = out.with_name(out.name + '.tmp'); json.dump(res, open(tmp, 'w'), indent=1, default=float); tmp.rename(out)
    print('cell        sel(cov,resc,brok,net,trig,prec,inert)        boot95             conf(cov,resc,brok,net,trig,prec)')
    for k_, g in grid.items():
        s_, c_, b_ = g['selection'], g['confirmation'], g['selection_boot']
        print(f"{k_:8s} {s_['covered']:3d} {s_['rescued']:2d} {s_['broken']:2d} {s_['net']:+3d} {s_['triggered']:3d} {(s_['first_trigger_precision'] or 0):.2f} {s_['inert_index_lt4']:3d}   [{b_['ci95'][0]:+.0f},{b_['ci95'][1]:+.0f}]   {c_['covered']:3d} {c_['rescued']:2d} {c_['broken']:2d} {c_['net']:+3d} {c_['triggered']:3d} {(c_['first_trigger_precision'] or 0):.2f}")
    print('CHOSEN theta_q', th, 'persist', ps, '| sens check', None if sens_check is None else sens_check['all_equal'])


if __name__ == '__main__':
    main()
