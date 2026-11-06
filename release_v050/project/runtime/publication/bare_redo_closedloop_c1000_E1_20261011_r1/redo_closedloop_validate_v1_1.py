"""PREREG_REDO_CLOSEDLOOP validity checks on the records of this package (read-only; any error -> exit 1).
v1_1 (review MINOR-4, supersedes redo_closedloop_validate_v1.py): the BFIX-a "near the previous target" predicate is RECOMPUTED
from the previous navigation decision's recorded target_world (float32, the runner's target_world at re-decision), with the
runner rule that frontier_terminal_reached sets the reference target to None (bare_redo_confirm_select_20261007_r1/
ADDENDUM_1_ZH.md, cf_confirm_eval_v2_1 identity mode) and no reference before the first decision; it must equal the recorded
recovery_prev_target_near, and the recovery flag is checked against the recomputed value.  --smoke skips smoke dirs written by
another scheduler version or other components (listed); production mode treats any mismatch as an error.
Per complete record:
  * depthspin spin structure (depthspin_validate_v1.check_record, byte-identical copy: 12-blocks, non-first decisions fed
    path<=6 + 12 spin views, steps == len(trace), protocol summary);
  * provenance: nav3r_component_sha256 == package_config component_maps[arm] (components.json sha, every code / component
    sha, confirm rule, stop flags, theta_D, theta_q, Platt, P1 constants, memory policy, F4 rounding); nav3r_protocol carries
    the configured confirmation rule and bfix a+b; depth_range_m == [0.01, 1000]; stop_rule_v1 == the arm's flags (E1:
    waypoint, no logit gates; head arms: geometric + M1/M2 from components.json);
  * every navigation decision: nav3r_confirm.rule == configured rule; the confirmation count AND clause recomputed with the
    rule functions extracted verbatim from redo_runner_entry_v1.py (any rule, P1 proposals included) == recorded;
    BFIX-b (no waypoint_action_budget re-decision right after an object target); BFIX-a (recovery flag == predicate:
    (previous target object & failed-execution reason, or M2 veto) & raw pick within 1.0 m of the previous target, or a
    rejected re-pick);
  * head arms: details.f3_head_audit at every decision with the components' checkpoint / inputs / hidden / theta_D and F4
    (qfeat_rounding fp16); E1: no head audit; p3mh: details.p1_audit.nav3r_p1_constants == components (theta_q, tau, minpts,
    max_proposals, Platt a/b, memory policy);
Per run dir: navmesh audit rows (settings + fingerprints == navfix_expected_fp), depth audit rows (near <= 0.0101, far >= 999),
worker audit rows (run_redo_closedloop_v1._audit_file invariants incl. components sha / F4 / theta values), launch.json arm and
components sha == package_config; no video / capture / teacher outputs.
Per arm: duplicates are an error; production (default): complete identities == the 1000 of selection1000.json.
Pooled: frames with max depth > 5 m and frames with min positive depth < 0.5 m exist.
Usage: redo_closedloop_validate_v1.py [--smoke] [--runs GLOB] [--json out]  (--smoke: runs/smoke_*, no 1000 check, smoke dirs of OTHER
components than the current package_config are skipped and listed; in production mode every mismatch is an error)"""
import collections, glob, json, sys
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
P = Path(__file__).resolve().parent
sys.path.insert(0, str(P))
from depthspin_validate_v1 import check_record  # noqa: E402  (byte-identical copy of the depthspin re-run validator)
import run_redo_closedloop_v1_1 as S  # noqa: E402  (audit-row invariants, single source of truth)

FAILED = frozenset({'repeated_collision', 'no_progress', 'alternating_turns', 'waypoint_action_budget', 'greedy_geodesic_follower_failure'})
VETO = 'object_confirmation_vetoed_low_logit'
CONF_R = 1.0; REJ_R = 1.0


def rule_functions(confirm):
    """_nav3r_confirm_geom / _nav3r_confirm_match extracted verbatim from the runner entry, NAV3R_CONFIRM = the configured rule."""
    src = (P / 'redo_runner_entry_v1.py').read_text(encoding='utf-8')
    i = src.index('def _nav3r_confirm_geom(details, target_world):'); j = src.index('def _nav3r_json_sanitize(x):')
    ns = {'np': np, 'NAV3R_CONFIRM': json.loads(json.dumps(confirm))}
    exec(compile(src[i:j], str(P / 'redo_runner_entry_v1.py') + ':confirm_helpers', 'exec'), ns)
    return ns['_nav3r_confirm_geom'], ns['_nav3r_confirm_match']


def expected_stop_rule(c, arm):
    if arm == 'E1':
        return dict(object_stop_rule='waypoint', object_stop_min_logit=None, object_confirmation_min_logit=None)
    return dict(c['components']['expected_stop_rule_head_arms'])


def check_redo(r, arm, c, geom, match, diag):
    e = []
    spec = c['arms'][arm]; rule = c['redo']['confirm_rule']
    prot = r.get('nav3r_protocol') or {}
    if prot.get('confirm_rule') != rule or prot.get('bfix') != 'a+b': e.append(f"protocol confirm/bfix {prot.get('confirm_rule')} {prot.get('bfix')}")
    if r.get('nav3r_component_sha256') != c['component_maps'][arm]: e.append('nav3r_component_sha256 != package_config component_maps[arm]')
    if r.get('depth_range_m') != [0.01, 1000.0]: e.append(f"depth_range_m {r.get('depth_range_m')}")
    sr = r.get('stop_rule_v1') or {}; want = expected_stop_rule(c, arm)
    for k, v in want.items():
        if sr.get(k) != v: e.append(f'stop_rule_v1.{k} {sr.get(k)!r} != {v!r}')
    nav = [d for d in r['decision_trace'] if d.get('phase') == 'navigation']
    conf_r = float(r.get('object_confirmation_radius_m', CONF_R))
    if conf_r != CONF_R or int(r.get('object_confirmations_required', 2)) != 2: e.append(f'confirmation radius / required {conf_r} {r.get("object_confirmations_required")} (runner defaults expected)')
    cnt = 0; prev_conf = None; prev_target = None
    rej_r = float(sr.get('rejected_object_radius_m', REJ_R))
    for i, d in enumerate(nav):
        nc = d.get('nav3r_confirm') or {}
        if nc.get('rule') != rule: e.append(f'decision {i} nav3r_confirm.rule {nc.get("rule")}'); break
        prev_obj = bool(nav[i - 1]['is_object_target']) if i else False
        reason = d['decision_reason']
        if reason == 'waypoint_action_budget' and prev_obj: e.append(f'BFIX-b: budget re-decision after an object target (decision {i})'); break
        recover = (prev_obj and reason in FAILED) or reason == VETO
        # runner: _nav3r_prev_target = target_world at re-decision = previous decision's target_world, None before the first
        # decision and after frontier_terminal_reached (target_world := None); distance in float32 exactly as the runner
        ref = None if (i == 0 or reason == 'frontier_terminal_reached') else prev_target
        req = bool(d.get('failed_object_recovery_requested'))
        if d.get('raw_model_is_object_target'):
            rt = np.asarray(d['raw_model_target_world'], dtype=np.float32)
            near = bool(ref is not None and float(np.linalg.norm(rt[[0, 2]] - ref[[0, 2]])) <= rej_r)
            if near != nc.get('recovery_prev_target_near'):
                e.append(f'BFIX-a near recompute {near} != recorded {nc.get("recovery_prev_target_near")} (decision {i})'); break
            diag['near_true'] += int(near); diag['near_checked'] += 1
            if req != bool((recover and near) or d.get('rejected_object_repick')):
                e.append(f'BFIX-a: recovery {req} vs predicate recover={recover} near={near} repick={d.get("rejected_object_repick")} (decision {i})'); break
            diag['recovery_true'] += int(req)
        else:
            if nc.get('recovery_prev_target_near') is not None:
                e.append(f'recovery_prev_target_near recorded on a frontier pick (decision {i})'); break
            if req:
                e.append(f'recovery requested on a frontier pick (decision {i})'); break
        prev_target_next = np.asarray(d['target_world'], dtype=np.float32)
        if d['is_object_target']:
            new = {'c': np.asarray(d['target_world'], dtype=np.float64), 'g': geom(d['details'], d['target_world'])}
            ok, clause = match(prev_conf, new, conf_r) if prev_conf is not None else (False, None)
            cnt = cnt + 1 if ok else 1; prev_conf = new
            diag['clauses'][str(clause)] += 1
        else:
            cnt = 0; prev_conf = None; clause = None
        if cnt != int(d['object_confirmation_count']) or cnt != int(nc.get('count', -1)) or clause != nc.get('clause'):
            e.append(f'confirm recompute count {cnt} clause {clause} != recorded {d["object_confirmation_count"]} / {nc.get("count")} / {nc.get("clause")} (decision {i})'); break
        prev_target = prev_target_next
        det = d.get('details') or {}
        fa = det.get('f3_head_audit')
        if arm == 'E1':
            if fa is not None or det.get('p1_audit') is not None: e.append(f'E1 decision {i} carries a head / P1 audit'); break
            continue
        if not fa: e.append(f'decision {i} without f3_head_audit'); break
        f4 = fa.get('f4') or {}
        if (fa.get('checkpoint') != spec['head_checkpoint'] or fa.get('inputs') != spec['head_inputs'] or int(fa.get('hidden', -1)) != spec['head_hidden']
                or fa.get('decision_override_theta') != spec['decision_override_theta'] or f4.get('qfeat_rounding') != 'fp16'):
            e.append(f'decision {i} head audit provenance / F4 mismatch'); break
        diag['f4_decisions'] += 1; diag['f4_native_dtype'][str(f4.get('qfeat_native_dtype'))] += 1
        diag['f4_max_abs_diff'] = max(diag['f4_max_abs_diff'], float(f4.get('fp32_fused_max_abs_diff_real') or 0.0))
        diag['f4_argmax_flips'] += int(not f4.get('fp32_argmax_same', True)); diag['f4_override_flips'] += int(not f4.get('fp32_override_same', True))
        diag['rule_d_fired'] += int(bool(fa.get('decision_overridden')))
        if arm == 'p3mh':
            pa = det.get('p1_audit') or {}
            k = pa.get('nav3r_p1_constants') or {}
            want = dict(theta_q=spec['p1']['theta_q'], tau=spec['p1']['tau'], minpts=spec['p1']['minpts'], max_proposals=spec['p1']['max_proposals'],
                        platt_a=spec['platt']['a'], platt_b=spec['platt']['b'], memory_policy=spec['memory_policy']['name'])
            if k != want: e.append(f'decision {i} p1 constants {k} != {want}'); break
            diag['p1_inserted'] += int(pa.get('winner') is not None)
    return e, len(nav)


def main():
    smoke = '--smoke' in sys.argv
    pat = sys.argv[sys.argv.index('--runs') + 1] if '--runs' in sys.argv else ('runs/smoke_*' if smoke else 'runs/*_chunk*')
    c = json.loads((P / 'package_config.json').read_text()); exp = c['navfix_expected_fp']
    sel = json.loads((P / 'selection1000.json').read_text())['episodes']; ids_all = {e['identity_sha256'] for e in sel}
    fns = rule_functions(c['redo']['confirm_rule'])
    own = Path(__file__).name; own_ok = S.sha(P / own) == c['analysis_sha256'].get(own)
    out = dict(pattern=pat, smoke=smoke, validator_sha_matches_setup=own_ok, components=dict(c['components']['summary'], status=c['components']['status']), errors=[], records=collections.Counter(),
               decisions=collections.Counter(), spin=collections.Counter(), navmesh_rows=0, depth_rows=0, audit_rows=0, run_dirs=0)
    diag = {a: dict(clauses=collections.Counter(), near_checked=0, near_true=0, recovery_true=0, f4_decisions=0, f4_native_dtype=collections.Counter(), f4_max_abs_diff=0.0, f4_argmax_flips=0, f4_override_flips=0,
                    rule_d_fired=0, p1_inserted=0) for a in c['arms']}
    seen = {a: {} for a in c['arms']}; depth_pool = collections.Counter()
    for run in sorted(glob.glob(str(P / pat))):
        run = Path(run); out['run_dirs'] += 1
        try:
            lj = json.loads((run / 'launch.json').read_text())
        except Exception as ex:
            out['errors'].append(dict(run=run.name, errors=[f'launch.json unreadable: {ex}'])); continue
        arm = lj['arm']
        if smoke and (lj.get('components', {}).get('sha256') != c['components']['sha256'] or lj.get('scheduler') != c.get('scheduler', 'run_redo_closedloop_v1.py')):
            out.setdefault('skipped_other_components_or_scheduler', []).append(run.name); continue  # smoke of other components / scheduler version
        if lj.get('scheduler') != c.get('scheduler', 'run_redo_closedloop_v1.py'):
            out['errors'].append(dict(run=run.name, errors=[f"launch.json scheduler {lj.get('scheduler')} != config {c.get('scheduler')}"])); continue
        if arm not in c['arms'] or lj.get('components', {}).get('sha256') != c['components']['sha256'] or lj.get('spec') != c['arms'][arm]:
            out['errors'].append(dict(run=run.name, errors=['launch.json arm / components sha / spec != package_config'])); continue
        if not smoke and not run.name.startswith(arm + '_chunk'): out['errors'].append(dict(run=run.name, errors=['run dir name / arm mismatch']))
        bad_files = [str(x.relative_to(run)) for x in run.rglob('*') if x.suffix in ('.mp4', '.avi', '.npz', '.pt') or x.name == 'teacher_labels.jsonl' or x.name in ('clouds', 'requests', 'decision_caches')]
        if bad_files: out['errors'].append(dict(run=run.name, errors=[f'unexpected outputs {bad_files[:5]}']))
        try:
            out['audit_rows'] += S._audit_file(run / 'actual_execution_audit.jsonl', c, exp) if (run / 'actual_execution_audit.jsonl').exists() else 0
        except AssertionError as ex:
            out['errors'].append(dict(run=run.name, errors=[f'worker audit: {str(ex)[:300]}']))
        for f in sorted(run.glob('rollout/records_*.jsonl')):
            for l in open(f):
                if not l.endswith('\n') or not l.strip(): continue
                r = json.loads(l)
                if r.get('status') != 'complete': continue
                ident = r['identity_sha256']
                if ident in seen[arm]: out['errors'].append(dict(run=run.name, id=ident[:12], errors=[f'duplicate complete record (also in {seen[arm][ident]})'])); continue
                seen[arm][ident] = run.name
                if ident not in ids_all: out['errors'].append(dict(run=run.name, id=ident[:12], errors=['identity outside selection1000'])); continue
                e, s = check_record(r)
                e2, nd = check_redo(r, arm, c, *fns, diag[arm])
                out['records'][arm] += 1; out['decisions'][arm] += nd
                for k in ('decisions', 'spins', 'spin_actions'): out['spin'][k] += s[k]
                if e or e2: out['errors'].append(dict(run=run.name, id=ident[:12], errors=(e + e2)[:5]))
        for l in (run / 'navfix_navmesh_audit.jsonl').open() if (run / 'navfix_navmesh_audit.jsonl').exists() else []:
            x = json.loads(l); out['navmesh_rows'] += 1
            if x['settings'] != c['navfix_navmesh_settings'] or x['sha'] != exp[x['scene']]['sha'] or x['n_vert'] != exp[x['scene']]['n_vert']:
                out['errors'].append(dict(run=run.name, errors=[f"navmesh fp {x['scene']}"]))
        for l in (run / 'depthspin_depth_audit.jsonl').open() if (run / 'depthspin_depth_audit.jsonl').exists() else []:
            x = json.loads(l); out['depth_rows'] += 1
            if x['depth_near'] is None or x['depth_near'] > 0.0101 or x['depth_far'] < 999: out['errors'].append(dict(run=run.name, errors=['depth planes']))
            depth_pool['frames'] += x['frames']; depth_pool['frames_gt5'] += x['frames_gt5']; depth_pool['frames_lt05'] += x['frames_lt05']
    out['per_arm_unique'] = {a: len(v) for a, v in seen.items()}
    if not smoke:
        for a, v in seen.items():
            if set(v) != ids_all: out['errors'].append(dict(arm=a, errors=[f'{len(v)} unique complete records, {len(ids_all - set(v))} selection episodes missing']))
    if not (depth_pool['frames_gt5'] > 0 and depth_pool['frames_lt05'] > 0): out['errors'].append(dict(errors=[f'depth pool {dict(depth_pool)}: need frames > 5 m and < 0.5 m']))
    if not out['navmesh_rows'] or not out['depth_rows']: out['errors'].append(dict(errors=['no navmesh / depth audit rows']))
    out['depth_pool'] = dict(depth_pool)
    out['diag'] = {a: dict(d, clauses=dict(d['clauses']), f4_native_dtype=dict(d['f4_native_dtype'])) for a, d in diag.items()}
    for k in ('records', 'decisions', 'spin'): out[k] = dict(out[k])
    if not smoke and not own_ok: out['errors'].append(dict(errors=['validator file differs from the version pinned at setup (analysis_sha256)']))
    out['ok'] = bool(sum(out['records'].values()) and not out['errors'])
    print(json.dumps({k: (v[:20] if k == 'errors' else v) for k, v in out.items()}, indent=1))
    if '--json' in sys.argv: Path(sys.argv[sys.argv.index('--json') + 1]).write_text(json.dumps(out, indent=1))
    return 0 if out['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
