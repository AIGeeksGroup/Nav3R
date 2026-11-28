"""v2_3 of mh_eval_v2_2.py (lead decision 2026-10-07, PREREG_M5SELECT_DRAFT_v2_3_ZH.md D10): the per-decision OSG is ALSO
truncated at the adopted rule's counterfactual STOP -- TA states with record step > cf_step do not exist on the deployed
trajectory and are dropped from every policy (counted as alignment drop 'after_cf_stop (D10)').  Everything else is
identical to mh_eval_v2_2.py.
--- mh_eval_v2_2.py docstring ---
v2_2 of mh_eval_v2_1.py (review RISK-4, PREREG_M5SELECT_DRAFT_v2_2_ZH.md D9): the bare episode outcome of the navigation
proxy is read from the stage-C confirmation-rule selection (bare_outcomes_C.json, sha-pinned in components.bare_outcomes,
rule asserted == components.confirm_rule == confirm_select.json choice) instead of the capture record (= the C0 outcome).
If the adopted rule stops an episode earlier (cf_step not null), the proxy only scans the decisions that still exist
(record step <= cf_step); [v2_2 only: the per-decision OSG used all captured TA states -- superseded by v2_3 D10].  With C0 adopted, every TA outcome
must equal the record (cf_step null, same success_010m) -- hard check.  Everything else is identical to mh_eval_v2_1.py.
--- mh_eval_v2_1.py docstring ---
v2_1 of mh_eval_v2.py (lead decision 2026-10-07, PREREG_M5SELECT_DRAFT_v2_1_ZH.md): the navigation-proxy GATE uses the
audit-F1 / deployed semantics -- a proposal at decision index < 4 is inert in the closed loop (MTU3D min_decision_num) and is
skipped when searching the first effective insertion, exactly as build-p1's theta_q counterfactual; the v1 semantics is
reported only (nav_gated_v1).  --allow-missing-ta is refused with selection components (lead decides missing TA episodes).
Everything else is identical to mh_eval_v2.py.
--- mh_eval_v2.py docstring ---
build-m5 step 3 (PREREG_M5SELECT_DRAFT_ZH.md): TA evaluation, selection and confirmation gate of the replayed memory
policies -- v2 of bare_memhorizon_20261001_r1/mh_eval_v1.py with the SAME definitions, constants and rules; only the inputs
are new and every one of them comes from components.json (no hard-coded package paths; v1 hard-coded U / S / L / AN / THETA /
THETA_D).
  aligned read-out  components identity head choice (argmax fused over real candidates); rule D (best fused >= theta_D);
                    best-q proposal among the replayed in-loop P1 proposals (top-16 by mean p); accepted iff q >= theta_q and
                    q > Platt(best raw logit) and not rule D; correct = accepted ? GT goal-instance purity >= 0.5 : identity
                    choice in the positive set (labels v2 'positives').  OSG over observed decisions (labels v2 observed_so_far).
  recall            target in the PTv3 input (>= 50 GT goal-instance points); a correct proposal (purity >= 0.5) exists.
  navigation proxy  first-order episode policy on the bare trajectory (first decision whose best proposal passes), gated
                    (deployed acceptance chain) and ungated, outcome purity >= 0.3, episodes whose every decision has a
                    non-error replay row for every policy and an aligned TA row; bare success = components nav.success_key
                    (user decision 2026-10-07: standard SR@0.10).  Reported variants: purity 0.5, the other success key,
                    and audit-F1 semantics (insertions at decision index < 4 are inert and skipped).
  cost              mean PTv3 input points, prepare / encode seconds, merge seconds per update.
Alignment (drop rule, counted per reason): the episode passed the M0 replay checks (sha / step / count / PTv3 size at every
decision) and has an episode_done row; the TA head row exists and matches the inflow (v1 rule: same real count, raw logits
within 1e-3); the label row exists with len(candidates) == real count and the same step.
Selection (TA selection only): feasible (mean PTv3 points <= 262,144 and mean merge time <= 3 x M0) and gated selection nav
proxy net >= M0; rank by selection OSG, ties by simplicity order.  Confirmation gate (first passing among the top 3):
confirmation OSG - M0 point estimate >= +1.0 pp and gated confirmation nav proxy net >= M0 - 3.
ADOPTION (user decision 2026-10-07): the first policy passing the TA confirmation gate is adopted; none -> M0 stays (no
memory-policy patch).  The val closed loop is a report-only test.
Usage: mh_eval_v2_3.py --components C.json --replay-dir DIR --ta-rows FILE --out FILE [--labels-stub] [--allow-missing-ta (tests only)]
       [--test-outcomes F --test-confirm-select F (code-test components only)]
       [--allow-code-test-components]       (numpy only; CPU)
"""
import argparse, collections, glob, json, sys, time
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_common_v2 as M  # noqa: E402
import m5_common_v2_2 as M2  # noqa: E402


def read_replay(replay_dir, comp_sha):
    """rows[policy][key] of COMPLETED episodes only (rows of the run that wrote the episode_done row), episode_done rows,
    provenance lines."""
    prov = []; done = {}; raw = collections.defaultdict(list)
    for f in sorted(Path(replay_dir).glob('shard_*.jsonl')):
        for l in open(f):
            if not l.endswith('\n'):
                continue
            x = json.loads(l)
            if 'provenance' in x:
                prov.append(x['provenance']); continue
            if x.get('episode_done'):
                if x['identity'] in done:
                    raise RuntimeError(f'two episode_done rows for {x["identity"][:12]}')
                done[x['identity']] = x; continue
            raw[(x['identity'], x['run_id'])].append(x)
    bad = [p for p in prov if p['components_sha256'] != comp_sha]
    if bad:
        raise RuntimeError(f'replay rows were produced with other components ({bad[0]["components"]})')
    rows = collections.defaultdict(dict)
    for ident, d in done.items():
        for x in raw.get((ident, d['run_id']), []):
            rows[x['policy']]['%s:%d' % (ident, x['decision'])] = x
    return rows, done, prov


def stub_labels(ta_rows):
    """TEST ONLY (synthetic): observed from decision 1 on; positive = best raw real candidate on even decisions."""
    out = {}
    for k, r in ta_rows.items():
        best = [r['real_idx'][int(np.argmax(r['raw']))]] if (r['real_idx'] and r['decision'] % 2 == 0) else []
        out[k] = dict(identity=r['identity'], decision_index=r['decision'], step=r['step'], candidates=list(r['real_idx']), positives=best,
                      observed_so_far=r['decision'] >= 1, synthetic=True)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--components', required=True); ap.add_argument('--replay-dir', required=True)
    ap.add_argument('--ta-rows', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--labels-stub', action='store_true', help='TESTS: synthetic labels (numbers meaningless)')
    ap.add_argument('--allow-missing-ta', action='store_true', help='evaluate although some of the 184 TA episodes have no complete record (recorded)')
    ap.add_argument('--allow-code-test-components', action='store_true')
    ap.add_argument('--test-outcomes', default=''); ap.add_argument('--test-confirm-select', default='')
    a = ap.parse_args()
    comp = M2.load_components_v2_2(a.components, allow_code_test=a.allow_code_test_components); M.require_test_out(comp, a.out)
    if comp['use'] == 'selection' and a.labels_stub:
        raise SystemExit('--labels-stub is refused with selection components')
    if comp['use'] == 'selection' and a.allow_missing_ta:
        raise SystemExit('--allow-missing-ta is refused with selection components (lead decision 2026-10-07: missing TA episodes are decided by the lead)')
    out_path = Path(a.out)
    if out_path.exists():
        raise SystemExit(f'refusing to overwrite {out_path}')
    THETA = float(comp['p1']['theta_q']); SKEY = comp['nav']['success_key']; OTHER_SKEY = 'success_025m' if SKEY == 'success_010m' else 'success_010m'
    grid = M.policy_grid()
    tr = json.load(open(a.ta_rows))
    if tr['provenance']['components_sha256'] != comp['_sha256']:
        raise RuntimeError('TA rows were produced with other components')
    ta = M.ta_identities(comp)
    if tr['ta_missing'] and not a.allow_missing_ta and comp['use'] == 'selection':
        raise SystemExit(f'{len(tr["ta_missing"])} TA episodes have no complete record; pass --allow-missing-ta to evaluate anyway (recorded)')
    ta_rows = {k: r for k, r in tr['rows'].items() if r['partition'] in ('selection', 'confirmation')}
    outc = M2.load_bare_outcomes(comp, a.test_outcomes or None, a.test_confirm_select or None)   # RISK-4
    rows, done, prov = read_replay(a.replay_dir, comp['_sha256'])
    stub_flags = {bool(p['label_stub']) for p in prov}
    if comp['use'] == 'selection' and stub_flags != {False}:
        raise RuntimeError('replay rows with synthetic GT cannot be used for selection')
    pols = [p for p in M.SIMPLICITY if p in rows]
    if 'M0' not in pols:
        raise RuntimeError('no M0 rows')
    labels = stub_labels(ta_rows) if a.labels_stub else M.load_labels(comp)
    pos_key = comp['gt']['positives_key']
    # ---- episode validity (M0 checks) and decision alignment, with drop counts
    bad_eps = {i: d.get('error') for i, d in done.items() if not d['ok']}
    m0_bad = {k.rsplit(':', 1)[0] for k, x in rows['M0'].items() if not (x.get('m0_sha_match') and x.get('m0_step_match') and x.get('m0_count_match') and x.get('m0_highres_match', True))}
    for i in m0_bad:
        bad_eps.setdefault(i, 'M0 row check failed')
    drops = collections.Counter(); keys = []
    for k, r in sorted(ta_rows.items()):
        ident = r['identity']; cf = outc['episodes'][ident]['cf_step']
        if cf is not None and int(r['step']) > int(cf):   # D10: state after the counterfactual STOP of the adopted rule
            drops['after_cf_stop (D10)'] += 1; continue
        if ident not in done:
            drops['episode_not_replayed'] += 1; continue
        if ident in bad_eps:
            drops['episode_failed_m0_or_replay_check'] += 1; continue
        if k not in rows['M0']:
            drops['no_replay_row (no inflow / not replayed)'] += 1; continue
        if not r['aligned']:
            drops['head_inflow_misaligned'] += 1; continue
        lab = labels.get(k)
        if lab is None:
            drops['no_label_row'] += 1; continue
        if len(lab['candidates']) != len(r['real_idx']):
            drops['label_candidate_count_mismatch'] += 1; continue
        if [int(c[0]) if isinstance(c, (list, tuple)) else int(c) for c in lab['candidates']] != [int(i) for i in r['real_idx']]:
            drops['label_candidate_index_mismatch'] += 1; continue
        if lab.get('step') is not None and int(lab['step']) != int(r['step']):
            drops['label_step_mismatch'] += 1; continue
        keys.append(k)
    print('TA decisions %d -> aligned %d; drops %s; bad episodes %d' % (len(ta_rows), len(keys), dict(drops), len(bad_eps)), flush=True)
    gate = {k: (bool(ta_rows[k]['rule_d']), float(ta_rows[k]['p_raw'])) for k in keys}

    def best(x):
        props = x.get('props') or []
        return max(props, key=lambda t: t['q']) if props else None

    recs = {p: {} for p in pols}; err_rows = collections.Counter()
    for p in pols:
        for k in keys:
            x = rows[p].get(k)
            if x is None or 'error' in x:
                err_rows[p] += 1; continue
            r = ta_rows[k]; lab = labels[k]; pos = set(int(i) for i in lab[pos_key]); f = np.asarray(r['fused'], np.float32)
            id_ok = bool(len(f)) and int(r['real_idx'][int(np.argmax(f))]) in pos; b = best(x); rule_d, p_raw = gate[k]
            took = b is not None and b['q'] >= THETA and b['q'] > p_raw and not rule_d
            recs[p][k] = dict(scene=r['scene'], part=r['partition'], dec=r['decision'], observed=bool(lab.get('observed_so_far')), id_ok=id_ok, took=took,
                              ok=(b['purity'] >= M.OSG_PURITY) if took else id_ok, tgt_in=(x.get('n_tgt') or 0) >= M.TGT_IN_MIN_POINTS,
                              corr=any((t['purity'] or 0) >= M.OSG_PURITY for t in (x.get('props') or [])), b=(b['q'], b['purity']) if b else None,
                              n_ptv3=x.get('n_ptv3'), t_prep=x.get('t_prepare'), t_enc=x.get('t_encode'), merge_s=x.get('merge_s'))
    # ---- navigation-proxy episodes: every decision has a non-error row for every policy and is aligned
    eps = {'selection': [], 'confirmation': []}; ep_drop = collections.Counter(); trunc = collections.Counter(); c0_bad = []
    OF, OOF = M2.OUTCOME_FIELD[SKEY], M2.OUTCOME_FIELD[OTHER_SKEY]
    for ident, e in sorted(tr['episodes'].items()):
        if ident not in ta or e['partition'] not in eps:
            continue
        oc = outc['episodes'][ident]; n = int(e['n_decisions'])
        if outc['adopted'] == 'C0' and (oc['cf_step'] is not None or bool(oc['success_010m']) != bool(e.get('success_010m'))):
            c0_bad.append(ident[:12])
        if oc['cf_step'] is not None:   # the adopted rule STOPs earlier: later decisions do not exist on its trajectory
            steps = [tr['rows'].get('%s:%d' % (ident, i), {}).get('step') for i in range(n)]
            if any(x is None for x in steps):
                ep_drop['no_step_for_truncation'] += 1; continue
            assert all(steps[i] <= steps[i + 1] for i in range(n - 1)), ident[:12]
            n_eff = sum(1 for x in steps if x <= int(oc['cf_step'])); trunc['episodes_truncated'] += 1; trunc['decisions_after_cf_stop'] += n - n_eff; n = n_eff
        trunc['outcome_differs_from_record'] += int(bool(oc['success_010m']) != bool(e.get('success_010m')))
        ks = ['%s:%d' % (ident, i) for i in range(n)]
        if oc.get(OF) is None:
            ep_drop['no_outcome'] += 1; continue
        if not all(all(k in recs[p] for p in pols) for k in ks):
            ep_drop['not_fully_covered'] += 1; continue
        eps[e['partition']].append((ks, float(oc[OF]), float(oc[OOF]) if oc.get(OOF) is not None else None))
    if c0_bad:
        raise RuntimeError(f'C0 adopted but bare outcomes differ from the capture record for {len(c0_bad)} TA episodes (e.g. {c0_bad[0]})')

    def proxy(p, part, gated, thr=M.NAV_PURITY, f1=True, other=False):   # v2_1: F1 / deployed semantics by default
        o = dict(covered=0, rescued=0, broken=0)
        for ks, succ, succ2 in eps[part]:
            s = succ2 if other else succ
            if s is None:
                continue
            o['covered'] += 1; first = None
            for i, k in enumerate(ks):
                b = recs[p][k]['b']
                if b is None or b[0] < THETA or (gated and (gate[k][0] or b[0] <= gate[k][1])) or (f1 and i < M.MIN_OBJECT_DECISION_INDEX):
                    continue
                first = (i, (b[1] or 0) >= thr); break
            if first is None:
                continue
            o['rescued'] += int(s < 0.5 and first[1]); o['broken'] += int(s >= 0.5 and not first[1] and first[0] < len(ks) - 1)
        o['net'] = o['rescued'] - o['broken']; return o

    common = set.intersection(*[set(recs[p]) for p in pols])
    mean = lambda xs: float(np.mean(xs)) if len(xs) else None
    out = dict(n_bad_episodes=len(bad_eps), bad_episode_reasons=dict(collections.Counter(str(v)[:60] for v in bad_eps.values())), n_aligned=len(keys),
               n_common=len(common), alignment_drops=dict(drops), error_rows=dict(err_rows), episodes={k: len(v) for k, v in eps.items()},
               nav_episode_drops=dict(ep_drop), confirm_rule=outc['adopted'], outcome_truncation=dict(trunc), nav_gate_semantics='audit-F1/deployed: insertions at decision index < %d are inert and skipped (v1 semantics reported as nav_gated_v1)' % M.MIN_OBJECT_DECISION_INDEX, theta_q=THETA, theta_D=comp['theta_D']['value'], success_key=SKEY, policies={})
    for p in pols:
        res = {}
        for part in ('selection', 'confirmation'):
            ob = [(k, recs[p][k]) for k in sorted(common) if recs[p][k]['part'] == part and recs[p][k]['observed']]
            al = [(k, recs[p][k]) for k in sorted(common) if recs[p][k]['part'] == part]
            wr = [(k, x) for k, x in ob if not x['id_ok']]
            s = dict(n_obs=len(ob), osg=mean([x['ok'] for _, x in ob]), idhead=mean([x['id_ok'] for _, x in ob]), took=sum(x['took'] for _, x in ob),
                     rescue=sum(x['took'] and x['ok'] and not x['id_ok'] for _, x in ob), brk=sum(x['took'] and x['id_ok'] and not x['ok'] for _, x in ob),
                     tgt_in_obs=mean([x['tgt_in'] for _, x in ob]), corr_obs=mean([x['corr'] for _, x in ob]),
                     tgt_in_wrong=mean([x['tgt_in'] for _, x in wr]), corr_wrong=mean([x['corr'] for _, x in wr]),
                     nav_gated=proxy(p, part, True), nav_ungated=proxy(p, part, False), nav_gated_p50=proxy(p, part, True, 0.5),
                     nav_gated_v1=proxy(p, part, True, f1=False), nav_gated_other_success=proxy(p, part, True, other=True),
                     n_ptv3=mean([x['n_ptv3'] for _, x in al if x['n_ptv3']]), t_prep=mean([x['t_prep'] for _, x in al if x['t_prep'] is not None]),
                     t_enc=mean([x['t_enc'] for _, x in al if x['t_enc'] is not None]), merge_s=mean([x['merge_s'] for _, x in al if x['merge_s'] is not None]))
            if p != 'M0' and ob:
                base = {k: recs['M0'][k] for k, _ in ob}
                s['vs_M0'] = M.boot([(x['scene'], float(x['ok']) - float(base[k]['ok'])) for k, x in ob])
                s['tgt_in_vs_M0'] = M.boot([(x['scene'], float(x['tgt_in']) - float(base[k]['tgt_in'])) for k, x in ob])
            res[part] = s
        out['policies'][p] = res
    m0 = out['policies']['M0']
    feas = {p: bool(out['policies'][p]['selection']['n_ptv3'] is not None and out['policies'][p]['selection']['n_ptv3'] <= M.CAP_PTV3
                    and out['policies'][p]['selection']['merge_s'] <= M.MERGE_FACTOR * m0['selection']['merge_s']) for p in pols}
    elig = [p for p in pols if p != 'M0' and feas[p] and out['policies'][p]['selection']['nav_gated']['net'] >= m0['selection']['nav_gated']['net']
            and out['policies'][p]['selection']['osg'] is not None]
    ranked = sorted(elig, key=lambda p: (-out['policies'][p]['selection']['osg'], M.SIMPLICITY.index(p)))
    out['feasible'] = feas; out['eligible'] = elig; out['ranking'] = ranked; out['gate'] = []; adopted = None
    for p in ranked[:M.MAX_GATE_TRIES]:
        c = out['policies'][p]['confirmation']
        g = dict(policy=p, conf_vs_M0=c.get('vs_M0'), nav_gated_conf=c['nav_gated']['net'], nav_gated_conf_M0=m0['confirmation']['nav_gated']['net'],
                 passes=bool(c.get('vs_M0') is not None and c['vs_M0'][0] >= M.CONF_MIN_GAIN_PP and c['nav_gated']['net'] >= m0['confirmation']['nav_gated']['net'] - M.CONF_NAV_SLACK))
        out['gate'].append(g)
        if g['passes']:
            adopted = p; break
    out['adopted'] = adopted
    out['adoption_rule'] = 'user decision 2026-10-07: adopt the first policy (selection rank, at most 3 tried) passing the TA confirmation gate; none -> M0 (no memory-policy patch); val closed loop = report-only test'
    out['adopted_memory_policy'] = M.adopted_policy_spec(adopted)
    out['closed_loop_arm_fragment'] = M.closed_loop_arm_fragment(comp, adopted)
    out['all_policies_replayed'] = sorted(pols) == sorted(grid)
    out['diagnostics'] = dict(
        rollbacks_total=sum(sum(d['rollbacks'].values()) // max(len(d['rollbacks']), 1) for d in done.values() if d['ok']),
        episodes_with_rollback=sum(1 for d in done.values() if d['ok'] and any(d['rollbacks'].values())),
        m6_tiny_accepted_episodes=sum(1 for d in done.values() if d['ok'] and (d.get('m6_tiny_accepted') or 0) > 0),
        encode_reused_rows={p: sum(1 for x in rows[p].values() if 'encode_reused_from' in x) for p in pols},
        proposer_checks=sum(1 for p in pols for x in rows[p].values() if x.get('check_q_equal') is True),
        proposer_check_failures=sum(1 for p in pols for x in rows[p].values() if x.get('check_q_equal') is False))
    out['provenance'] = dict(components=comp['_path'], components_sha256=comp['_sha256'], components_label=comp['label'], use=comp['use'],
                             ta_rows=str(Path(a.ta_rows).resolve()), ta_rows_sha256=M.sha256_file(a.ta_rows), ta_missing=tr['ta_missing'], replay_dir=str(Path(a.replay_dir).resolve()),
                             replay_runs=prov, labels='SYNTHETIC STUB (test)' if a.labels_stub else comp['gt']['labels_root'], positives_key=pos_key,
                             script_sha256=M.sha256_file(Path(__file__).resolve()), common_sha256=M.sha256_file(M.PKG / 'm5_common_v2.py'),
                             mh_eval_v1_sha256=M.CODE_PINS['mh_eval_v1'][1], mh_eval_v2_sha256=M.sha256_file(M.PKG / 'mh_eval_v2.py'),
                             mh_eval_v2_1_sha256=M.sha256_file(M.PKG / 'mh_eval_v2_1.py'), mh_eval_v2_2_sha256=M.sha256_file(M.PKG / 'mh_eval_v2_2.py'), common_v2_2_sha256=M.sha256_file(M.PKG / 'm5_common_v2_2.py'),
                             bare_outcomes={k: outc[k] for k in ('path', 'sha256', 'confirm_select', 'confirm_select_sha256', 'adopted', 'test_override')}, created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    if a.labels_stub or stub_flags != {False} or outc['test_override']:
        out['WARNING'] = 'SYNTHETIC labels and/or GT: code-path test only, numbers meaningless'
    json.dump(out, open(out_path, 'w'), indent=1, allow_nan=False)
    print('common decisions %d; nav episodes %s' % (len(common), out['episodes']))
    for part in ('selection', 'confirmation'):
        print('\n== TA %s' % part)
        for p in pols:
            s = out['policies'][p][part]
            print('  %-6s n %4d OSG %s %s | took %3d r%3d b%2d | tgt-in %s corr %s | nav gated(F1) %3d (%d/%d) v1 %3d ungated %3d | ptv3 %s merge %s %s' % (
                p, s['n_obs'], None if s['osg'] is None else round(s['osg'], 4), s.get('vs_M0', ''), s['took'], s['rescue'], s['brk'],
                None if s['tgt_in_obs'] is None else round(s['tgt_in_obs'], 3), None if s['corr_obs'] is None else round(s['corr_obs'], 3),
                s['nav_gated']['net'], s['nav_gated']['rescued'], s['nav_gated']['broken'], s['nav_gated_v1']['net'], s['nav_ungated']['net'],
                None if s['n_ptv3'] is None else round(s['n_ptv3']), None if s['merge_s'] is None else round(s['merge_s'], 4), '' if feas[p] else 'INFEASIBLE'))
    print('\neligible', elig, '\nranking (selection OSG)', ranked, '\ngate', out['gate'], '\nADOPTED', adopted, out['adopted_memory_policy'])
    if out.get('WARNING'):
        print(out['WARNING'])


if __name__ == '__main__':
    main()
