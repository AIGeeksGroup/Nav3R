"""v1.1 (build-readout 2026-10-07, lead request after the route v1.2 repair): = r5_aligned_readout_v1.py with ONE change - label / GT dirs of
every run come from the run's newest validated completion file (und_readout_common_v1_1.route_index; completion_post_v1_2_*
if present and validated, else completion.json if validated, else hard error; label schemas v3.1 / v3.2), and the
completion file used per run is recorded.  The --gt-subdir / --label-subdir options of v1 are removed.

R5 (build-readout, redo 2026-10-07): navigation-ALIGNED understanding read-out on every slot state of the route, with
state-match assertions.  CPU or one GPU (5); reads only.

Decision logic = the original aligned read-out, unchanged:
  bare_paper_metrics_20260929_r1/e7_aligned_v2.py  sha256 6d427908945cf7e7430dbc7aa4d47fdaea63bd1c374991bba31f66d8715dc47c
  (= e7_aligned_v1.py 432d8a0068b54e063380c3ebfab132c90b46659a6c8926045afbe398ada2e63d with argv file names), lines 68-76:
      fused, audit = head.apply(...)  -> id_arg = audit['fused_argmax_real'], raw_arg = audit['baseline_argmax_real'],
                                         rule_d = audit['decision_overridden']   (F3Head with decision_override_theta = theta_D)
      took_al = q >= THETA_Q and q > p_raw and not rule_d            (q = best-q proposal, p_raw = Platt(best raw real logit))
      idhead_P1 = prop_ok if took_al else id_ok ;  raw_P1 = prop_ok if took_raw else raw_ok   (took_raw: no rule-D term)
  and its memory-policy form bare_memhorizon_20261001_r1/mh_val_eval_v1.py sha256
  f13a28d52890a4adde7fcd47cf4930f76d6e3330fba84bf658028818bea6d1e7 (lines 62-65: best = max q over the replayed policy's
  proposals; took = q >= THETA and q > p_raw and not rule_d).
Changes (all from the redo plan / audit, none outcome-driven):
  * components from components.json (new identity head + theta_D, new P1, adopted memory) instead of hard-coded paths;
  * F4: the head's query features are the slim cache's fp16 qfeat -> .half().float() (asserted fp16), i.e. the deployed
    precision after the redo (training precision);
  * proposals = R4 rows: deployed preprocessing, TOP-16 (deployed max_proposals; e7x_diag_v1 used ALL tau-0.5 clusters),
    q from the deployed PointProposer.propose; purity from the stored GT instance histograms under every rule of
    und_readout_common.READOUT_RULES (primary: symmetric single instance > 50 % with >= 50 support points);
  * no 1e-3 logit filter (F5): states are never dropped by an outcome-adjacent filter; instead every state is ASSERTED to
    be the capture's same state (F4):
      A1 label v3 row <-> same-state pair (head-cache sha, support sha, category, scene, decision, long-history row)
      A2 pair: executed logits == raw bare logits (flag AND element-wise bare == raw_bare), same_state, executed_arm bare
      A3 head cache sha == pair == und_audit; und_audit candidate counts; und_audit executed == raw
      A4 head cache logits / decision logits / real mask == pair raw_bare (exact fp32) ; identity / decision / goal
      A5 candidate_snapshot_sha256 recomputed (deployed objectnav_shared_counterfactual_v152 function) from the cache
         == pair == record decision_trace details
      A6 raw argmax (valid & real) == label v3 bare prediction == F3Head baseline_argmax_real
      A7 record decision step == label long-history action_count
      A8 R4 rows present (accepted attempt), inflow sha == pair, inflow logits/candidates sha == head cache, GT targets
         == label official target ids; no inflow -> R4 'no_point_cache'
      A9 R4 internal: P_raw (deployed propose) == P_raw(components Platt, head-cache logits) exactly; best_q == max q;
         deployed reason 'proposal_wins' <=> q >= theta_q and q > P_raw
    Any failure aborts (r5_assert_failures.json); a read-out with failed asserts is never written.
Usage: [CUDA_VISIBLE_DEVICES=5] python r5_aligned_readout_v1_1.py --components C.json --r4 DIR --out DIR [--runs GLOB] [--device cuda|cpu]
"""
import argparse, collections, glob, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import und_readout_common_v1_1 as U  # noqa: E402

SCHEMA = 'nav3r-und-readout-r5/v1.1'
ORIGINAL_ALIGNED = dict(e7_aligned_v2='6d427908945cf7e7430dbc7aa4d47fdaea63bd1c374991bba31f66d8715dc47c',
                        e7_aligned_v1='432d8a0068b54e063380c3ebfab132c90b46659a6c8926045afbe398ada2e63d',
                        mh_val_eval_v1='f13a28d52890a4adde7fcd47cf4930f76d6e3330fba84bf658028818bea6d1e7')
MASK_DTYPE = torch.bool   # batch query_pad_masks / real_obj_pad_masks dtype (data_utils.py: torch.bool), verified by A5 on the smoke run


def scores(values):
    return np.array([np.nan if v is None else v for v in values], np.float32)


def same_floats(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    return a.shape == b.shape and bool(np.array_equal(np.isfinite(a), np.isfinite(b))) and bool(np.array_equal(a[np.isfinite(a)], b[np.isfinite(b)]))


def check_state(e, dec, lab, prow, aud, head, head_sha, r4rows, comp, cand_sha_fn, adopted, f3_audit=None, r4_expected=True):
    """state-match assertions A1-A9 (A6 F3Head part needs f3_audit).  Returns a list of failure strings (empty = pass).
    r4_expected=False (R4 marker missing / episode replay failure -> technical exclusion of the P1 side) skips A8/A9."""
    fail = []
    ok = lambda cond, msg: (None if cond else fail.append(msg))
    pair, sup = prow['pair'], prow['support']; ident = e['record']['identity_sha256']; rec = e['record']
    # A1
    ok(lab['identity'] == ident and int(lab['decision_index']) == dec == int(pair['decision_index']) and pair['episode_identity_sha256'] == ident, 'A1 key')
    ok(lab['source_pair_sha256'] == pair['cache_sha256'], 'A1 label source_pair_sha256 != pair cache sha')
    ok(lab['support_sha256'] == sup['support_sha256'], 'A1 label support sha != pair-row support sha')
    ok(lab['category'] == prow['object_category'] == e['category'], 'A1 category')
    ok(lab['scene'] == prow['scene_id'] == e['scene'] == pair['scene_id'], 'A1 scene')
    ok(lab['long_history'] == prow['long_history'], 'A1 long-history row differs')
    # A2
    ok(pair['executed_equals_raw_bare_logits'] is True and pair['same_state'] is True and pair['executed_arm'] == 'bare' and not pair['teacher_used_by_model'], 'A2 pair flags')
    ok(pair['bare'] == pair['raw_bare'], 'A2 executed logits != raw bare logits (element-wise)')
    # A3
    ok(head_sha == pair['cache_sha256'] == (aud or {}).get('cache_sha256'), 'A3 head cache sha != pair / und_audit')
    ok(aud is not None and aud.get('executed_equals_raw_bare_logits') is True, 'A3 und_audit executed != raw')
    n = int(len(head['baseline_ground_logits'])); real = np.asarray(head['real_obj_mask'], bool)
    ok(aud is not None and int(aud['candidate_count']) == n and int(aud['object_candidate_count']) == int(real.sum()), 'A3 und_audit candidate counts')
    ok(aud is not None and aud.get('inflow_path') == pair['inflow_path'], 'A3 und_audit inflow path != pair')
    # A4
    ok(same_floats(head['baseline_ground_logits'], scores(pair['raw_bare']['ground_logits'])), 'A4 head logits != pair raw_bare ground logits')
    ok(same_floats(head['baseline_decision_logits'], scores(pair['raw_bare']['decision_logits'])), 'A4 head decision logits != pair raw_bare decision logits')
    ok(np.array_equal(real, np.asarray(pair['candidate_is_object'], bool)) and n == len(pair['candidate_valid']), 'A4 real mask / candidate count')
    ok(str(head['identity']) == ident and int(head['decision_index']) == dec and str(head['goal_category']).strip().lower() == e['category'], 'A4 head identity / decision / goal')
    # A5
    valid = np.asarray(pair['candidate_valid'], bool)
    try:
        csha = cand_sha_fn(valid, real, np.asarray(head['query_locs_mtu3d'], np.float32))
    except Exception as err:  # noqa: BLE001
        csha = f'error {err}'
    ok(csha == pair['candidate_snapshot_sha256'], 'A5 candidate_snapshot_sha256 recomputed from the head cache != pair')
    det = (rec['decision_trace'][dec].get('details') or {}).get('understanding_pair') or {}
    ok(det.get('candidate_snapshot_sha256') == pair['candidate_snapshot_sha256'], 'A5 record decision_trace candidate sha != pair')
    # A6
    lg = np.asarray(head['baseline_ground_logits'], np.float32); act = valid & real
    raw_arg = int(np.argmax(np.where(act, lg, -np.inf))) if act.any() else -1
    ok(raw_arg == int(lab['arms']['bare']['predicted_candidate']), 'A6 raw argmax != label bare prediction')
    if f3_audit is not None:
        ok(int(f3_audit['baseline_argmax_real']) == raw_arg, 'A6 F3Head baseline argmax != raw argmax')
    # A7
    ok(int(rec['decision_trace'][dec]['step']) == int(lab['long_history']['action_count']), 'A7 record step != label action_count')
    # A8 / A9
    hsha = U.sha256_arrays(np.asarray(head['query_locs_mtu3d'], np.float32), real, lg, np.asarray(head['baseline_decision_logits'], np.float32))
    p1 = comp['p1']; a_, b_ = float(p1['platt']['a']), float(p1['platt']['b'])
    p_raw = 1.0 / (1.0 + math.exp(-(a_ * float(lg[real].max()) + b_))) if real.any() else 0.0
    for pol in (('M0', adopted) if r4_expected else ()):
        r = r4rows.get(pol)
        if r is None:
            fail.append(f'A8 R4 slot row missing ({pol})'); continue
        if pair['inflow_path'] is None:
            ok(r['inflow'] is False and r['has_cloud'] is False and r['reason'] == 'no_point_cache', f'A8 no inflow but R4 row is not no_point_cache ({pol})')
            continue
        ok(r['inflow'] is True and r.get('inflow_sha256') == pair['inflow_sha256'], f'A8 R4 inflow sha != pair ({pol})')
        ok(r.get('inflow_logits_sha256') == hsha, f'A8 inflow candidates / logits != head cache ({pol})')
        if r.get('gt') is not None:
            ok(r['gt']['targets'] == sorted(int(t) for t in lab['official_target_instance_ids']), f'A8 GT targets != label official targets ({pol})')
        if r.get('has_cloud'):
            qs = [x['q'] for x in r['proposals']]
            ok((r['best_q'] is None and not qs) or (bool(qs) and r['best_q'] == max(qs)), f'A9 best_q != max q ({pol})')
            if qs:  # deployed propose computes P_raw only once it has scored proposals
                ok(r['p_raw_best'] == p_raw, f'A9 P_raw deployed {r["p_raw_best"]} != components Platt {p_raw} ({pol})')
                q = max(qs); wins = q >= float(p1['theta_q']) and q > p_raw
                ok((r['reason'] == 'proposal_wins') == wins, f'A9 deployed reason {r["reason"]} inconsistent with q {q:.4f} / P_raw {p_raw:.4f} ({pol})')
    return fail, dict(raw_arg=raw_arg, p_raw=p_raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--components', required=True); ap.add_argument('--r4', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--runs', default=str(U.ROUTE / 'runs/*_chunk*')); ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    if a.device == 'cuda':
        U.check_gpu_env()
    t_start = time.time()
    comp = U.load_components(a.components)
    device = torch.device(a.device)
    h = comp['identity_head']; p1 = comp['p1']
    F3 = U.load_pinned_module('f3_head_infer', h['infer_code']['path'], h['infer_code']['sha256'])
    CF = U.load_pinned_module('objectnav_shared_counterfactual_v152', comp['code']['pins']['objectnav_shared_counterfactual_v152']['path'],
                              comp['code']['pins']['objectnav_shared_counterfactual_v152']['sha256'])
    head_model = F3.F3Head(h['checkpoint']['path'], h['inputs'], int(h['hidden']), device, decision_override_theta=float(h['theta_D']))

    def cand_sha(valid, real, ql):
        return CF.candidate_snapshot_sha256(dict(query_pad_masks=torch.from_numpy(valid).to(MASK_DTYPE)[None], real_obj_pad_masks=torch.from_numpy(real).to(MASK_DTYPE)[None],
                                                 query_locs=torch.from_numpy(ql)[None]))

    adopted = U.policy_spec(comp, 'adopted')['name']
    eps4, slot4, n_orphan, metas = U.load_r4(a.r4)
    for m in metas:
        if m.get('schema') != 'nav3r-und-readout-r4/v1.1':
            raise RuntimeError(f'R4 shard is not v1.1: {m.get("schema")}')
        if m['components_sha256'] != comp['_sha256']:
            raise RuntimeError(f'R4 shard ran with other components ({m["components_sha256"][:12]} != {comp["_sha256"][:12]})')
    selection, _ = U.load_selection()
    idx = U.route_index(sorted(glob.glob(a.runs)), selection)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if (out / 'readout_rows.jsonl').exists():
        raise FileExistsError(out / 'readout_rows.jsonl')
    rows = []; failures = []; counts = collections.Counter()
    for ident in sorted(idx):
        e = idx[ident]
        if not e['labels']:
            counts['episodes_without_label_rows'] += 1; continue
        ep4 = eps4.get(ident)
        r4_expected = ep4 is not None and ep4['m0_ok']
        slots = U.slot_decisions(e)
        # episode-level P1 exclusions (outcome-independent, prereg technical exclusions)
        ep_excl = None
        if ep4 is None:
            ep_excl = 'r4_missing'
        elif not ep4['m0_ok']:
            ep_excl = 'm0_replay_fail'
        elif ep4['highres_mismatch']:
            ep_excl = 'highres_mismatch'
        elif ep4.get('gt_problems'):
            ep_excl = 'gt:' + ','.join(sorted({str(p[1]) for p in ep4['gt_problems']}))   # missing / degenerate GT cloud -> whole episode out of P1 contrasts
        elif any(slot4.get((ident, d, 'M0')) is not None and slot4[(ident, d, 'M0')]['inflow'] and slot4[(ident, d, 'M0')].get('gt') is None for d in slots):
            ep_excl = 'gt_missing'   # GT replay failure of the episode -> excluded from every P1 contrast (whole episode)
        for dec in slots:
            lab = e['labels'][dec]; prow = e['pairs'].get(dec); aud = e['audit'].get(dec)
            if prow is None:
                failures.append(dict(identity=ident, decision=dec, fail=['A1 no same-state pair row'])); continue
            hp = prow['pair']['cache_path']; hsha = U.sha256_file(hp); head = dict(np.load(hp))
            assert head['qfeat'].dtype == np.float16, head['qfeat'].dtype
            r4rows = {pol: slot4.get((ident, dec, pol)) for pol in ('M0', adopted)}
            # identity head (deployed F3Head.apply with the slim cache; F4: fp16 query features -> .half().float())
            n = len(head['baseline_ground_logits'])
            lg = torch.from_numpy(np.asarray(head['baseline_ground_logits'], np.float32))[None]
            dl = torch.from_numpy(np.asarray(head['baseline_decision_logits'], np.float32))[None]
            qf = torch.from_numpy(head['qfeat']).half().float()[None]
            real_t = torch.from_numpy(np.asarray(head['real_obj_mask'], bool))[None]
            output = dict(ground_logits=lg.clone(), og3d_logits=lg.clone(), decision_logits=dl.clone())
            baseline = dict(ground_logits=lg.clone(), decision_logits=dl.clone(), mtu3d_query_features=qf)
            _, f3a = head_model.apply(output, baseline, dict(real_obj_pad_masks=real_t), None, e['category'])
            fail, aux = check_state(e, dec, lab, prow, aud, head, hsha, r4rows, comp, cand_sha, adopted, f3_audit=f3a, r4_expected=r4_expected)
            counts['states'] += 1
            if fail:
                failures.append(dict(identity=ident, decision=dec, fail=fail)); continue
            id_arg = int(f3a['fused_argmax_real']); raw_arg = aux['raw_arg']; rule_d = bool(f3a['decision_overridden']); p_raw = aux['p_raw']
            fused_best = float(f3a['fused_ground_logits'][id_arg]) if real_t.any() else None
            # P1 evaluability (outcome-independent): R4 episode ok, policy valid (no policy-dependent rollback), GT present
            ev = {}
            for pol in ('M0', adopted):
                r = r4rows[pol]
                if ep_excl is not None:
                    ev[pol] = ep_excl
                elif pol in ep4['invalid']:
                    ev[pol] = 'policy_dependent_rollback'   # whole episode for that policy (set from the first policy-dependent rollback)
                else:
                    assert r is not None
                    ev[pol] = None
                if r is None or ev[pol] is not None and r.get('reason') == 'policy_invalid':
                    r4rows[pol] = dict(has_cloud=False, reason='r4_unavailable', proposals=[], inflow=None)
            row = dict(schema=SCHEMA, completion_file=e['completion']['file'], label_schema=e['completion']['label_schema'], key=f'{ident}:{dec}', identity=ident, decision=dec, scene=e['scene'], subset=e['subset'], category=e['category'],
                       stage=lab['long_history'].get('stage'), slot=lab['long_history'].get('slot'), action_count=int(lab['long_history']['action_count']),
                       observed_target=bool(lab['observed_target']), observed_target_mtu3d_input_only=bool(lab['observed_target_mtu3d_input_only']),
                       n_candidates=n, n_real=int(real_t.sum()), raw_arg=raw_arg, id_arg=id_arg, rule_d=rule_d, fused_best_logit=fused_best,
                       rule_d_margin=(None if fused_best is None else fused_best - float(h['theta_D'])), p_raw=p_raw,
                       positives_by_rule=lab['positives_by_rule'], p1_exclusion=ev, policies={}, rules={})
            for pol in ('M0', adopted):
                r = r4rows[pol]; pr = dict(has_cloud=bool(r['has_cloud']), reason=r['reason'], n_proposals=len(r['proposals']))
                if r['has_cloud'] and r['proposals']:
                    qs = [x['q'] for x in r['proposals']]; b = int(np.argmax(qs)); best = r['proposals'][b]; q = float(qs[b])
                    pr.update(best_rank=b, q=q, took_raw=bool(q >= float(p1['theta_q']) and q > p_raw))
                    pr['took'] = bool(pr['took_raw'] and not rule_d)
                    if 'gt' in best:
                        st = U.prop_stats(best, r['gt']['targets']); pr['best_stats'] = st
                        pr['prop_ok'] = {k: bool(fn(st, U.MIN_SUPPORT)) for k, fn in U.PROPOSAL_RULES.items()}
                        pr['any_correct_proposal'] = {k: any(bool(fn(U.prop_stats(x, r['gt']['targets']), U.MIN_SUPPORT)) for x in r['proposals']) for k, fn in U.PROPOSAL_RULES.items()}
                    pr['n_target_points'] = r.get('n_target_points')
                else:
                    pr.update(took=False, took_raw=False)
                row['policies'][pol] = pr
            for rn, (ckey, pkey, obs_key) in U.READOUT_RULES.items():
                pos = set(int(i) for i in lab['positives_by_rule'][ckey])
                x = dict(raw_ok=raw_arg in pos, id_ok=id_arg in pos, observed=bool(lab[obs_key]))
                for pol in ('M0', adopted):
                    pr = row['policies'][pol]
                    if pr.get('took_raw') or pr.get('took'):
                        if 'prop_ok' not in pr:
                            assert ev[pol] is not None, ('accepted proposal without GT but state counted evaluable', ident[:12], dec, pol)
                            x[f'idP1_ok[{pol}]'] = None; x[f'rawP1_ok[{pol}]'] = None; continue
                        pok = pr['prop_ok'][pkey]
                    else:
                        pok = None
                    x[f'idP1_ok[{pol}]'] = bool(pok) if pr.get('took') else x['id_ok']
                    x[f'rawP1_ok[{pol}]'] = bool(pok) if pr.get('took_raw') else x['raw_ok']
                row['rules'][rn] = x
            rows.append(row); counts['rows'] += 1
    meta = dict(schema=SCHEMA, components=comp['_path'], components_sha256=comp['_sha256'], components_status=comp['status'], adopted=adopted,
                theta_D=float(h['theta_D']), theta_q=float(p1['theta_q']), platt=p1['platt'], device=str(device), runs=a.runs, r4=a.r4,
                r4_orphan_rows=n_orphan, original_aligned_readout_sha256=ORIGINAL_ALIGNED, script_sha256=U.sha256_file(__file__),
                common_sha256=U.sha256_file(U.PKG / 'und_readout_common.py'), common_v1_1_sha256=U.sha256_file(U.PKG / 'und_readout_common_v1_1.py'),
                run_resolution=dict(U.RESOLUTION), counts=dict(counts), n_failures=len(failures), seconds=round(time.time() - t_start, 1))
    if failures:
        (out / 'r5_assert_failures.json').write_text(json.dumps(dict(meta=meta, failures=failures), indent=1))
        print(json.dumps(dict(status='ASSERT_FAILURES', n=len(failures), first=failures[:3])))
        sys.exit(2)
    with open(out / 'readout_rows.jsonl', 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, allow_nan=False) + '\n')
    obs = [r for r in rows if r['observed_target']]
    summ = dict(meta, status='ok', asserts='A1-A9 passed on every slot state', n_rows=len(rows), n_observed=len(obs),
                rule_d_rate_observed=(float(np.mean([r['rule_d'] for r in obs])) if obs else None),
                boundary_rule_d=sum(1 for r in rows if r['rule_d_margin'] is not None and abs(r['rule_d_margin']) < 1e-3),
                took={pol: dict(aligned=sum(1 for r in obs if r['policies'][pol].get('took')), raw=sum(1 for r in obs if r['policies'][pol].get('took_raw'))) for pol in ('M0', adopted)},
                p1_exclusion={pol: dict(collections.Counter(str(r['p1_exclusion'][pol]) for r in rows)) for pol in ('M0', adopted)})
    (out / 'r5_summary.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(dict(status='ok', rows=len(rows), observed=len(obs), took=summ['took'], seconds=meta['seconds'])))


if __name__ == '__main__':
    main()
