"""v1.2 (build-readout 2026-10-08, user decision; PREREG_UND_READOUT_ADDENDUM_V1_2_ZH.md) = r6_stats_v1_1.py with the endpoint
set changed: PRIMARY = raw MTU3D + P1[adopted, theta_q*, persist*] - raw MTU3D (E7X, symmetric single-instance > 50 %), same
three sensitivities; secondary: pooled 180, raw+P1[M0] - raw, the ORIGINAL prereg primary idhead+P1[adopted] - idhead (relabelled),
idhead - raw; extra gates: e1p1 overlay FINAL, add-on coverage (persist 2).  Statistics, other gates, exclusions unchanged.
--- v1.1 docstring ---
v1.1 (build-readout 2026-10-07, lead request after the route v1.2 repair): = r6_stats_v1.py with ONE change - label / GT dirs of
every run come from the run's newest validated completion file (und_readout_common_v1_1.route_index; completion_post_v1_2_*
if present and validated, else completion.json if validated, else hard error; label schemas v3.1 / v3.2), and the
completion file used per run is recorded.  The --gt-subdir / --label-subdir options of v1 are removed.

R6 (build-readout, redo 2026-10-07): statistics of the aligned understanding read-out + Chinese report.  CPU only.

Implements PREREG_UND_READOUT_DRAFT_ZH.md (draft until the lead freezes it):
  primary      E7X-144 episodes, goal-observed slot states (label v3 observed_target), symmetric single-instance > 50 % rule
               (MTU3D candidates: label v3 single_gt_050; P1 proposals: same expression on the proposal's GT histogram, >= 50
               support points), paired difference  idhead+P1[adopted] - idhead  per state.
  sensitivities same contrast under: old asymmetric rule (proposal any-instance >= 0.5, no support floor), any-instance >= 0.6
               (both sides), observed = MTU3D input frames only.
  secondary    pooled 180 (incl. val-36, used in earlier selection); adopted - M0; idhead - raw MTU3D; idhead+P1[M0] - idhead;
               raw+P1[adopted] - raw (published E7 rule, no rule D, descriptive).
  descriptive  primary contrast on decision index >= 4 only (MTU3D min_decision_num; not preregistered), val-36 alone.
  statistics   estimate = state-weighted mean difference (pp); 95 % CI = scene-cluster bootstrap (10,000, percentile, fixed seed);
               p = scene-level sign-flip test (200,000 random flips, two-sided, (1 + #extreme) / (B + 1)).
               primary positive iff CI lower bound > 0.
  exclusions   technical only, all counted: no complete record; no label rows (labeler 1 mm failure: whole episode);
               R4 missing / M0 replay failure / high-res count mismatch / GT v2 failure -> episode out of every P1 contrast;
               policy-dependent rollback -> episode out of contrasts with that policy.  No outcome-based exclusion, no 1e-3 filter.
  gates        components FINAL; complete episodes >= 175/180; M0 replay sha 100 % (every R4 episode m0_ok); R4 covers every
               complete episode; R5 asserts passed (R5 writes rows only then).  Gate failure -> no endpoint numbers unless
               --diagnostic (then every number is labelled DIAGNOSTIC_NOT_ENDPOINT).
Usage: python r6_stats_v1_2.py --r5 DIR --r4 DIR --out DIR [--runs GLOB] [--diagnostic] [--boot 10000] [--flips 200000]
       python r6_stats_v1_2.py --report-only DIR/r6_results.json
"""
import argparse, collections, glob, json, sys, time
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import und_readout_common_v1_2 as U  # noqa: E402
import r4_prev_decision_v1_2 as RP  # noqa: E402

SCHEMA = 'nav3r-und-readout-r6/v1.2'
SEED_BOOT = 20261007; SEED_FLIP = 20261008
MIN_COMPLETE = 175
GT_AGREE_MIN = 0.90   # proposed in the prereg draft (open decision D7)


# --------------------------------------------------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------------------------------------------------
def cluster_sums(pairs):
    by = collections.defaultdict(list)
    for s, v in pairs:
        by[s].append(float(v))
    keys = sorted(by)
    return keys, np.array([np.sum(by[k]) for k in keys], np.float64), np.array([len(by[k]) for k in keys], np.float64)


def boot_ci(pairs, n=10000, seed=SEED_BOOT):
    """scene-cluster bootstrap of the state-weighted mean (= the old boot(): concatenated mean of resampled scenes)."""
    keys, S, N = cluster_sums(pairs)
    if not len(keys):
        return None
    rng = np.random.default_rng(seed); out = np.empty(n)
    for i0 in range(0, n, 2000):
        pick = rng.integers(0, len(keys), (min(2000, n - i0), len(keys)))
        out[i0:i0 + len(pick)] = S[pick].sum(1) / N[pick].sum(1)
    return [100 * float(np.percentile(out, 2.5)), 100 * float(np.percentile(out, 97.5))]


def sign_flip_p(pairs, n=200000, seed=SEED_FLIP):
    """two-sided scene-level sign-flip test of mean difference 0: T = sum_s e_s S_s / N, e_s = +-1."""
    keys, S, N = cluster_sums(pairs)
    if not len(keys):
        return None
    tot = N.sum(); t_obs = abs(S.sum() / tot); rng = np.random.default_rng(seed); ext = 0
    for i0 in range(0, n, 20000):
        m = min(20000, n - i0)
        eps = rng.integers(0, 2, (m, len(keys))) * 2 - 1
        ext += int((np.abs(eps @ S / tot) >= t_obs - 1e-12).sum())
    return (1 + ext) / (n + 1)


def sign_flip_exact(pairs):
    """exact enumeration (tests only, <= 20 scenes)."""
    keys, S, N = cluster_sums(pairs)
    k = len(keys); assert k <= 20
    tot = N.sum(); t_obs = abs(S.sum() / tot)
    grid = ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1) * 2 - 1
    return float((np.abs(grid @ S / tot) >= t_obs - 1e-12).mean())


def contrast(rows, *, subset, rule, a, b, need, extra=None, boot=10000, flips=200000):
    """paired per-state difference a - b over goal-observed states of `subset` under `rule`; `need` = policies whose P1 side
    must be evaluable (outcome-independent exclusions)."""
    sel = []; excluded = collections.Counter()
    for r in rows:
        if subset != 'pooled' and r['subset'] != subset:
            continue
        x = r['rules'][rule]
        if not x['observed']:
            continue
        if extra is not None and not extra(r):
            continue
        bad = [r['p1_exclusion'][p] for p in need if r['p1_exclusion'][p] is not None]
        if bad:
            excluded[bad[0]] += 1; continue
        va, vb = x[a], x[b]
        assert va is not None and vb is not None, (r['key'], a, b)
        sel.append((r, int(va), int(vb)))
    pairs = [(r['scene'], va - vb) for r, va, vb in sel]
    res = dict(subset=subset, rule=rule, a=a, b=b, need=list(need), n_states=len(sel), n_episodes=len({r['identity'] for r, _, _ in sel}),
               n_scenes=len({r['scene'] for r, _, _ in sel}), excluded_states=dict(excluded))
    if not sel:
        return dict(res, est_pp=None, ci95_pp=None, p_signflip=None)
    d = np.array([p[1] for p in pairs], float)
    res.update(mean_a=float(np.mean([va for _, va, _ in sel])), mean_b=float(np.mean([vb for _, _, vb in sel])), est_pp=100 * float(d.mean()),
               ci95_pp=boot_ci(pairs, boot), p_signflip=sign_flip_p(pairs, flips), n_a_better=int((d > 0).sum()), n_b_better=int((d < 0).sum()),
               discordant_episodes=len({r['identity'] for (r, va, vb) in sel if va != vb}), discordant_scenes=len({r['scene'] for (r, va, vb) in sel if va != vb}))
    return res


def endpoint_specs(adopted):
    """v1.2 endpoint set (addendum): no-head arm primary; the v1 primary is kept as a relabelled secondary."""
    A = adopted; P = U.PRIMARY_RULE
    eA, eM = f'rawP1e1_ok[{A}]', 'rawP1e1_ok[M0]'
    out = [
        ('PRIMARY', 'primary', dict(subset='e7x', rule=P, a=eA, b='raw_ok', need=(A, 'e1:' + A))),
        ('S1_old_asym', 'sensitivity', dict(subset='e7x', rule='sens_old_asym', a=eA, b='raw_ok', need=(A, 'e1:' + A))),
        ('S2_any_ge060', 'sensitivity', dict(subset='e7x', rule='sens_any_ge060', a=eA, b='raw_ok', need=(A, 'e1:' + A))),
        ('S3_observed_input_only', 'sensitivity', dict(subset='e7x', rule='sens_observed_mtu3d_input_only', a=eA, b='raw_ok', need=(A, 'e1:' + A))),
        ('SEC_pooled', 'secondary', dict(subset='pooled', rule=P, a=eA, b='raw_ok', need=(A, 'e1:' + A))),
        ('SEC_rawP1_M0_minus_raw_e7x', 'secondary', dict(subset='e7x', rule=P, a=eM, b='raw_ok', need=('M0', 'e1:M0'))),
        ('SEC_original_prereg_primary_e7x', 'secondary', dict(subset='e7x', rule=P, a=f'idP1_ok[{A}]', b='id_ok', need=(A,))),
        ('SEC_idhead_minus_raw_e7x', 'secondary', dict(subset='e7x', rule=P, a='id_ok', b='raw_ok', need=())),
        ('SEC_idhead_minus_raw_pooled', 'secondary', dict(subset='pooled', rule=P, a='id_ok', b='raw_ok', need=())),
        ('DESC_rawP1_adopted_minus_M0_e7x', 'descriptive', dict(subset='e7x', rule=P, a=eA, b=eM, need=(A, 'M0', 'e1:' + A, 'e1:M0'))),
        ('DESC_primary_val36', 'descriptive', dict(subset='val36', rule=P, a=eA, b='raw_ok', need=(A, 'e1:' + A))),
        ('DESC_old_raw_rule_e7x', 'descriptive', dict(subset='e7x', rule=P, a=f'rawP1_ok[{A}]', b='raw_ok', need=(A,))),
    ]
    if A == 'M0':
        out = [o for o in out if 'minus_M0' not in o[0] and o[0] != 'SEC_rawP1_M0_minus_raw_e7x']
    return out


# --------------------------------------------------------------------------------------------------------------------
# exclusions / gates
# --------------------------------------------------------------------------------------------------------------------
def exclusion_table(selection, idx, eps4, rows, adopted):
    tab = []
    rows_by = collections.defaultdict(list)
    for r in rows:
        rows_by[r['identity']].append(r)
    for ident, s in selection.items():
        e = idx.get(ident); ep = eps4.get(ident); rr = rows_by.get(ident, [])
        if e is None:
            reason = 'no_complete_record'
        elif not e['labels']:
            reason = 'no_label_rows (labeler failure / incomplete)'
        else:
            reasons = {r['p1_exclusion'][adopted] for r in rr} | {r['p1_exclusion']['M0'] for r in rr}
            reasons.discard(None)
            reason = ';'.join(sorted(reasons)) if reasons else None
        tab.append(dict(identity=ident, subset=s['subset'], scene=s['scene_id'], reason=reason, slot_states=len(rr),
                        observed_states=sum(r['observed_target'] for r in rr), r4=None if ep is None else dict(m0_ok=ep['m0_ok'], invalid=ep['invalid'],
                        rolled_back_merges=ep['rolled_back_merges'], highres_mismatch=ep['highres_mismatch'], error=ep['error'])))
    summ = collections.defaultdict(lambda: collections.Counter())
    for t in tab:
        summ[t['subset']][t['reason'] or 'included'] += 1
    return tab, {k: dict(v) for k, v in summ.items()}


def main_stats(a):
    t0 = time.time()
    r5_dir = Path(a.r5); summ5 = json.loads((r5_dir / 'r5_summary.json').read_text())
    if summ5.get('schema') != 'nav3r-und-readout-r5/v1.2':
        raise RuntimeError('R5 output is not v1.2')
    if summ5.get('status') != 'ok':
        raise RuntimeError('R5 did not pass its assertions')
    rows = U.jsonl(r5_dir / 'readout_rows.jsonl')
    eps4, slot4, n_orphan, metas = U.load_r4(a.r4)
    if any(m['components_sha256'] != summ5['components_sha256'] for m in metas):
        raise RuntimeError('R4 and R5 used different components files')
    adopted = summ5['adopted']
    selection, _ = U.load_selection()
    idx = U.route_index(sorted(glob.glob(a.runs)), selection)
    tab, excl = exclusion_table(selection, idx, eps4, rows, adopted)
    n_complete = len(idx)
    gates = [
        dict(name='components FINAL', ok=summ5['components_status'] == U.STATUS_FINAL, value=summ5['components_status']),
        dict(name=f'complete episodes >= {MIN_COMPLETE}/180', ok=n_complete >= MIN_COMPLETE, value=n_complete),
        dict(name='R4 covers every complete episode', ok=all(i in eps4 for i in idx), value=f'{sum(i in eps4 for i in idx)}/{n_complete}'),
        dict(name='M0 replay map sha 100 % (every decision of every R4 episode)', ok=all(eps4[i]['m0_ok'] for i in idx if i in eps4),
             value=f'{sum(eps4[i]["m0_ok"] for i in idx if i in eps4)}/{sum(i in eps4 for i in idx)} episodes'),
        dict(name='R5 state-match asserts A1-A11 on every slot state', ok=summ5['n_failures'] == 0, value=summ5['n_failures']),
        dict(name='e1p1 overlay FINAL (theta_q* / persist* from the train-only selection)', ok=summ5['e1p1']['status'] == 'FINAL', value=summ5['e1p1']['status']),
    ]
    # GT cloud quality (independent of P1): no degenerate cloud; GT dominant instance == label v3 dominant instance on the
    # candidates of the same states (pooled over the R4 M0 slot rows of complete episodes)
    chk = [r['gt_check'] for (i, d, p), r in slot4.items() if p == 'M0' and i in idx and r.get('gt_check') and r['gt_check'].get('available')]
    n_c = sum(c['n_candidates'] for c in chk); n_a = sum(c['dominant_agree'] for c in chk)
    n_deg = sum(1 for i in idx if i in eps4 for p in eps4[i].get('gt_problems', []) if p[1] == 'gt_degenerate')
    gt_agree = (n_a / n_c) if n_c else None
    gates.append(dict(name=f'GT cloud quality: 0 degenerate clouds and GT-vs-label-v3 dominant-instance agreement >= {GT_AGREE_MIN}', ok=bool(n_deg == 0 and gt_agree is not None and gt_agree >= GT_AGREE_MIN),
                      value=dict(degenerate_states=n_deg, agreement=gt_agree, candidates=n_c, states_checked=len(chk),
                                 positive_target_share_median=(float(np.median([x for c in chk for x in c['positive_target_share']])) if any(c['positive_target_share'] for c in chk) else None))))
    if summ5['e1p1']['persist'] >= 2:
        epsP, _p, _c, _m = RP.load_prev(summ5['r4_prev'])
        need_ids = [i for i in idx if eps4.get(i, {}).get('m0_ok')]
        gates.append(dict(name='previous-decision add-on covers every R4 episode (M0 replay ok)', ok=all(i in epsP and epsP[i]['m0_ok'] for i in need_ids),
                          value=f'{sum(1 for i in need_ids if i in epsP and epsP[i]["m0_ok"])}/{len(need_ids)}'))
    gates_ok = all(g['ok'] for g in gates)
    status = 'ENDPOINT' if gates_ok else ('DIAGNOSTIC_NOT_ENDPOINT' if a.diagnostic else 'GATE_FAILED')
    res = dict(schema=SCHEMA, status=status, gates=gates, adopted=adopted, components=summ5['components'], components_sha256=summ5['components_sha256'],
               components_status=summ5['components_status'], theta_D=summ5['theta_D'], theta_q=summ5['theta_q'], n_rows=len(rows),
               n_complete_episodes=n_complete, exclusions_summary=excl, exclusions=tab, r4_orphan_rows=n_orphan,
               boot=a.boot, flips=a.flips, seed_boot=SEED_BOOT, seed_flip=SEED_FLIP, script_sha256=U.sha256_file(__file__),
               common_sha256=U.sha256_file(U.PKG / 'und_readout_common.py'), common_v1_1_sha256=U.sha256_file(U.PKG / 'und_readout_common_v1_1.py'),
               run_resolution=dict(U.RESOLUTION), r5_summary=summ5, endpoints={}, e1p1=summ5['e1p1'], common_v1_2_sha256=U.sha256_file(U.PKG / 'und_readout_common_v1_2.py'))
    if status != 'GATE_FAILED':
        for name, kind, spec in endpoint_specs(adopted):
            spec = dict(spec)
            res['endpoints'][name] = dict(kind=kind, **contrast(rows, boot=a.boot, flips=a.flips, **spec))
        pr = res['endpoints']['PRIMARY']
        res['primary_positive'] = bool(pr['ci95_pp'] is not None and pr['ci95_pp'][0] > 0)
        # descriptive accuracies (observed states, primary rule)
        acc = {}
        for sub in ('e7x', 'val36', 'pooled'):
            obs = [r for r in rows if (sub == 'pooled' or r['subset'] == sub) and r['rules'][U.PRIMARY_RULE]['observed']]
            ok = [r for r in obs if r['p1_exclusion'][adopted] is None and r['p1_exclusion']['M0'] is None]
            acc[sub] = dict(n_observed=len(obs), n_p1_evaluable=len(ok),
                            raw=float(np.mean([r['rules'][U.PRIMARY_RULE]['raw_ok'] for r in obs])) if obs else None,
                            idhead=float(np.mean([r['rules'][U.PRIMARY_RULE]['id_ok'] for r in obs])) if obs else None,
                            idhead_P1_M0=float(np.mean([r['rules'][U.PRIMARY_RULE]['idP1_ok[M0]'] for r in ok])) if ok else None,
                            idhead_P1_adopted=float(np.mean([r['rules'][U.PRIMARY_RULE][f'idP1_ok[{adopted}]'] for r in ok])) if ok else None,
                            rule_d_rate=float(np.mean([r['rule_d'] for r in obs])) if obs else None,
                            raw_P1e1_M0=(float(np.mean([r['rules'][U.PRIMARY_RULE]['rawP1e1_ok[M0]'] for r in ok if r['p1_exclusion']['e1:M0'] is None]))
                                         if any(r['p1_exclusion']['e1:M0'] is None for r in ok) else None),
                            raw_P1e1_adopted=(float(np.mean([r['rules'][U.PRIMARY_RULE][f'rawP1e1_ok[{adopted}]'] for r in ok if r['p1_exclusion']['e1:' + adopted] is None]))
                                              if any(r['p1_exclusion']['e1:' + adopted] is None for r in ok) else None),
                            e1_took_adopted=sum(r['e1'][adopted]['took'] for r in ok),
                            took_adopted=sum(r['policies'][adopted].get('took', False) for r in ok), took_raw_adopted=sum(r['policies'][adopted].get('took_raw', False) for r in ok),
                            accepted_unmatched_share_median=(float(np.median([r['policies'][adopted]['best_stats']['unmatched'] / r['policies'][adopted]['best_stats']['n']
                                                                               for r in ok if r['policies'][adopted].get('took') and 'best_stats' in r['policies'][adopted]]))
                                                             if any(r['policies'][adopted].get('took') and 'best_stats' in r['policies'][adopted] for r in ok) else None))
        res['accuracy'] = acc
        by = collections.defaultdict(list)
        for r in rows:
            if r['subset'] == 'e7x' and r['rules'][U.PRIMARY_RULE]['observed'] and r['p1_exclusion'][adopted] is None:
                by[r['category']].append(r)
        res['by_category_e7x'] = {c: dict(n=len(v), idhead=round(float(np.mean([x['rules'][U.PRIMARY_RULE]['id_ok'] for x in v])), 4),
                                          idhead_P1=round(float(np.mean([x['rules'][U.PRIMARY_RULE][f'idP1_ok[{adopted}]'] for x in v])), 4),
                                          took=sum(x['policies'][adopted].get('took', False) for x in v)) for c, v in sorted(by.items())}
    res['seconds'] = round(time.time() - t0, 1)
    if res['components_status'] != U.STATUS_FINAL or res['e1p1']['status'] != 'FINAL':
        assert res['status'] != 'ENDPOINT'
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if (out / 'r6_results.json').exists():
        raise FileExistsError(out / 'r6_results.json')
    (out / 'r6_results.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    write_report_zh(res, out / 'REPORT_UND_READOUT_ZH.md')
    print(json.dumps(dict(status=status, gates={g['name']: g['ok'] for g in gates}, primary=res['endpoints'].get('PRIMARY'), seconds=res['seconds']), default=str))
    return 0 if status != 'GATE_FAILED' else 1


# --------------------------------------------------------------------------------------------------------------------
# Chinese report
# --------------------------------------------------------------------------------------------------------------------
def _fmt(ep):
    if ep is None or ep.get('est_pp') is None:
        return '无可用状态'
    lo, hi = ep['ci95_pp']
    return f"{ep['est_pp']:+.2f} pp [{lo:+.2f}, {hi:+.2f}]，p = {ep['p_signflip']:.4f}"


NAMES_ZH_V1 = {
    'PRIMARY': '主终点：E7X，idhead+P1[采纳记忆] − idhead（对称单实例 > 50%）',
    'S1_old_asym': '敏感性 1：旧的非对称口径（proposal 任意实例 ≥ 0.5，无支撑下限）',
    'S2_any_ge060': '敏感性 2：任意实例 ≥ 0.6（双方，支撑 ≥ 50）',
    'S3_observed_input_only': '敏感性 3："已观察"只算 MTU3D 输入帧',
    'SEC_pooled': '次要：180 回合合并（含 val-36）',
    'SEC_adopted_minus_M0_e7x': '次要：采纳记忆 − M0（E7X）',
    'SEC_adopted_minus_M0_pooled': '次要：采纳记忆 − M0（合并）',
    'SEC_idhead_minus_raw_e7x': '次要：idhead − 原始 MTU3D（E7X）',
    'SEC_idhead_minus_raw_pooled': '次要：idhead − 原始 MTU3D（合并）',
    'SEC_M0P1_minus_idhead_e7x': '次要：idhead+P1[M0] − idhead（E7X）',
    'SEC_rawP1_minus_raw_e7x': '次要（描述）：原始 MTU3D+P1 − 原始 MTU3D（已发表的 E7 规则，无规则 D）',
    'DESC_primary_decision_ge4': '描述（未预注册）：主终点只取决策序号 ≥ 4',
    'DESC_primary_val36': '描述：主对比只取 val-36',
}


NAMES_ZH = {
    'PRIMARY': '主终点：E7X，原始 MTU3D+P1[采纳记忆, θ_q*, persist*] − 原始 MTU3D（对称单实例 > 50%）',
    'S1_old_asym': '敏感性 1：旧的非对称口径（proposal 任意实例 ≥ 0.5，无支撑下限）',
    'S2_any_ge060': '敏感性 2：任意实例 ≥ 0.6（双方，支撑 ≥ 50）',
    'S3_observed_input_only': '敏感性 3："已观察"只算 MTU3D 输入帧',
    'SEC_pooled': '次要：180 回合合并（含 val-36）',
    'SEC_rawP1_M0_minus_raw_e7x': '次要：原始 MTU3D+P1[M0] − 原始 MTU3D（E7X）',
    'SEC_original_prereg_primary_e7x': '次要（原预注册主终点）：idhead+P1[采纳] − idhead（E7X）',
    'SEC_idhead_minus_raw_e7x': '次要：idhead − 原始 MTU3D（E7X）',
    'SEC_idhead_minus_raw_pooled': '次要：idhead − 原始 MTU3D（合并）',
    'DESC_rawP1_adopted_minus_M0_e7x': '描述：原始+P1，采纳记忆 − M0（E7X）',
    'DESC_primary_val36': '描述：主对比只取 val-36',
    'DESC_old_raw_rule_e7x': '描述：旧的原始+P1 规则（无序号、无持续条件）− 原始（E7X）',
}


def write_report_zh(res, path):
    L = []
    st = res['status']
    L.append('# 理解侧读出 v1.2（主终点：原始 MTU3D+P1 − 原始 MTU3D）结果报告')
    L.append('')
    L.append(f"**状态**：`{st}`" + ('' if st == 'ENDPOINT' else '（以下数字不是预注册终点结果）'))
    if res['components_status'] != U.STATUS_FINAL:
        L.append('')
        L.append(f"**警告**：components 状态为 `{res['components_status']}`，只用于检验代码路径，数值没有意义，不得引用。")
    L.append('')
    L.append(f"- components：`{res['components']}`（sha256 `{res['components_sha256'][:16]}…`）")
    L.append(f"- 采纳的记忆策略：{res['adopted']}；无头分支 θ_q* = {res['e1p1']['theta_q']}，persist* = {res['e1p1']['persist']}（半径 {res['e1p1']['radius']} m，序号 ≥ {res['e1p1']['min_index']}；e1p1 状态 `{res['e1p1']['status']}`）")
    L.append(f"- 原预注册（身份头）分支：θ_D = {res['theta_D']}；θ_q = {res['theta_q']}")
    L.append(f"- 统计：场景簇 bootstrap {res['boot']} 次（种子 {res['seed_boot']}），场景符号翻转 {res['flips']} 次（种子 {res['seed_flip']}）")
    L.append('')
    L.append('## 1. 验收门')
    L.append('')
    L.append('| 门 | 结果 | 值 |')
    L.append('|---|---|---|')
    for g in res['gates']:
        L.append(f"| {g['name']} | {'通过' if g['ok'] else '**未通过**'} | {g['value']} |")
    L.append('')
    L.append('## 2. 排除情况（只按技术原因）')
    L.append('')
    L.append('| 子集 | 原因 | 回合数 |')
    L.append('|---|---|---|')
    for sub, cnt in sorted(res['exclusions_summary'].items()):
        for k, v in sorted(cnt.items()):
            L.append(f'| {sub} | {k} | {v} |')
    L.append('')
    if not res['endpoints']:
        L.append('验收门未通过，未计算终点。请先诊断。')
        Path(path).write_text('\n'.join(L) + '\n', encoding='utf-8')
        return
    L.append('## 3. 终点')
    L.append('')
    L.append('| 终点 | 估计 [95% CI]，符号翻转 p | 状态 / 回合 / 场景 | 前者好 / 后者好 | 因排除去掉的状态 |')
    L.append('|---|---|---|---|---|')
    for name, ep in res['endpoints'].items():
        L.append(f"| {NAMES_ZH.get(name, name)} | {_fmt(ep)} | {ep['n_states']} / {ep['n_episodes']} / {ep['n_scenes']} | "
                 f"{ep.get('n_a_better', '-')} / {ep.get('n_b_better', '-')} | {ep['excluded_states'] or '-'} |")
    L.append('')
    pr = res['endpoints']['PRIMARY']
    if pr.get('est_pp') is not None:
        verdict = '正结果（CI 下界 > 0）' if res['primary_positive'] else '未达到正结果标准（CI 下界 ≤ 0）'
        if res['status'] != 'ENDPOINT':
            verdict = '（非终点运行，不作判定）'
        L.append(f"**主终点判定**：{verdict}。差异来自 {pr['discordant_episodes']} 个回合、{pr['discordant_scenes']} 个场景中的不一致状态。")
        L.append('')
    L.append('## 4. 描述性准确率（已观察状态，主口径）')
    L.append('')
    L.append('| 子集 | 已观察 | P1 可评估 | 原始 MTU3D | 原始+P1[M0] | 原始+P1[采纳] | 无头分支接受次数 | idhead | idhead+P1[M0] | idhead+P1[采纳] | 规则 D 触发率 | 原预注册分支接受（对齐 / 原始） | 被接受 proposal 中未匹配 GT 点占比（中位数） |')
    L.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    f = lambda v: '-' if v is None else f'{100 * v:.1f}%'
    for sub, x in res['accuracy'].items():
        L.append(f"| {sub} | {x['n_observed']} | {x['n_p1_evaluable']} | {f(x['raw'])} | {f(x['raw_P1e1_M0'])} | {f(x['raw_P1e1_adopted'])} | {x['e1_took_adopted']} | {f(x['idhead'])} | {f(x['idhead_P1_M0'])} | {f(x['idhead_P1_adopted'])} | {f(x['rule_d_rate'])} | {x['took_adopted']} / {x['took_raw_adopted']} | {f(x['accepted_unmatched_share_median'])} |")
    L.append('')
    L.append('## 5. 分类别（E7X，已观察且 P1 可评估）')
    L.append('')
    L.append('| 类别 | 状态数 | idhead | idhead+P1 | 接受次数 |')
    L.append('|---|---|---|---|---|')
    for c, x in res['by_category_e7x'].items():
        L.append(f"| {c} | {x['n']} | {100 * x['idhead']:.1f}% | {100 * x['idhead_P1']:.1f}% | {x['took']} |")
    L.append('')
    L.append('## 6. 说明')
    L.append('')
    L.append('- 估计量是按状态加权的配对差均值；CI 按场景重抽样；p 值来自场景层面的符号翻转。')
    L.append('- 所有排除都与结果无关；不再使用 1e-3 logit 过滤。')
    L.append('- 每个读出状态都通过了 A1–A9 状态一致性断言（见 R5 summary）。')
    L.append('- PTv3 编码器有非确定性；采纳记忆与 M0 的包相同时复用同一次编码。')
    Path(path).write_text('\n'.join(L) + '\n', encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--r5'); ap.add_argument('--r4'); ap.add_argument('--out'); ap.add_argument('--runs', default=str(U.ROUTE / 'runs/*_chunk*'))
    ap.add_argument('--diagnostic', action='store_true'); ap.add_argument('--boot', type=int, default=10000); ap.add_argument('--flips', type=int, default=200000)
    ap.add_argument('--report-only')
    a = ap.parse_args()
    if a.report_only:
        res = json.loads(Path(a.report_only).read_text())
        write_report_zh(res, Path(a.report_only).with_name('REPORT_UND_READOUT_ZH.md')); return 0
    assert a.r5 and a.r4 and a.out
    return main_stats(a)


if __name__ == '__main__':
    sys.exit(main())
