"""PREREG_E1P1_ADDENDUM validity checks (read-only; any error -> exit 1).  Derived from
bare_redo_closedloop_20261007_r1/redo_closedloop_validate_v1_1.py (all its E1-arm checks) for the single arm e1p1:
Per complete record:
  * depthspin spin structure (depthspin_validate_v1.check_record, byte-identical);
  * provenance: nav3r_component_sha256 == package_config component_maps['e1p1']; nav3r_protocol confirm rule C0 + bfix a+b;
    depth_range_m [0.01, 1000]; stop_rule_v1 == E1 (waypoint, no logit gates);
  * every navigation decision: nav3r_confirm.rule == C0; C0 count and clause recomputed with the rule functions extracted
    verbatim from redo_runner_entry_v1.py == recorded; BFIX-b; BFIX-a with recovery_prev_target_near RECOMPUTED (previous
    decision's target_world, None at the first decision and after frontier_terminal_reached, float32);
  * NO identity head: no f3_head_audit; p1_audit present at every decision with nav3r_p1_constants == components (theta_q, tau,
    minpts, top-16, persist, persist radius, Platt a/b, memory policy) and rule_d_fired False; gate_ground_logits == the
    frozen ground_logits with 100.0 at the inserted index when a winner is inserted (else equal);
  * PERSISTENCE recomputed: a decision "qualifies" iff its p1_audit carries persist_streak (q >= theta_q, q > P_raw); streak =
    previous decision (index - 1, same episode) qualified AND best-proposal centres within persist_radius_m (float32) ? +1 : 1;
    must equal the recorded persist_streak; reason persistence_pending iff streak < persist; insertion iff streak >= persist.
Per run dir: navmesh / depth audit rows, worker audit rows (run_redo_closedloop_e1p1_v1._audit_file), launch.json arm / spec /
components / scheduler == package_config; no video / capture / teacher outputs.  Production: 1000 unique == selection1000.
--main-e1: ALSO validate the paired control = the main package's runs/E1_chunk* with the MAIN package's own validator
(redo_closedloop_validate_v1_1.check_redo / check_record and its scheduler's _audit_file, executed read-only without bytecode)
against the MAIN package_config, requiring 1000 unique E1 records (hqd / p3mh of the paused main loop are not required).
Usage: redo_closedloop_validate_e1p1_v1.py [--smoke] [--runs GLOB] [--main-e1] [--json out]"""
import collections, glob, json, sys, types
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
P = Path(__file__).resolve().parent
sys.path.insert(0, str(P))
from depthspin_validate_v1 import check_record  # noqa: E402
import run_redo_closedloop_e1p1_v1 as S  # noqa: E402

FAILED = frozenset({'repeated_collision', 'no_progress', 'alternating_turns', 'waypoint_action_budget', 'greedy_geodesic_follower_failure'})
VETO = 'object_confirmation_vetoed_low_logit'
CONF_R = 1.0; REJ_R = 1.0


def rule_functions(confirm):
    src = (P / 'redo_runner_entry_v1.py').read_text(encoding='utf-8')
    i = src.index('def _nav3r_confirm_geom(details, target_world):'); j = src.index('def _nav3r_json_sanitize(x):')
    ns = {'np': np, 'NAV3R_CONFIRM': json.loads(json.dumps(confirm))}
    exec(compile(src[i:j], str(P / 'redo_runner_entry_v1.py') + ':confirm_helpers', 'exec'), ns)
    return ns['_nav3r_confirm_geom'], ns['_nav3r_confirm_match']


def check_e1p1(r, c, geom, match, diag):
    e = []; arm = 'e1p1'; spec = c['arms'][arm]; rule = c['redo']['confirm_rule']
    prot = r.get('nav3r_protocol') or {}
    if prot.get('confirm_rule') != rule or prot.get('bfix') != 'a+b': e.append(f"protocol confirm/bfix {prot.get('confirm_rule')} {prot.get('bfix')}")
    if r.get('nav3r_component_sha256') != c['component_maps'][arm]: e.append('nav3r_component_sha256 != package_config component_maps[e1p1]')
    if r.get('depth_range_m') != [0.01, 1000.0]: e.append(f"depth_range_m {r.get('depth_range_m')}")
    sr = r.get('stop_rule_v1') or {}
    for k, v in dict(object_stop_rule='waypoint', object_stop_min_logit=None, object_confirmation_min_logit=None).items():
        if sr.get(k) != v: e.append(f'stop_rule_v1.{k} {sr.get(k)!r} != {v!r}')
    conf_r = float(r.get('object_confirmation_radius_m', CONF_R))
    if conf_r != CONF_R or int(r.get('object_confirmations_required', 2)) != 2: e.append('confirmation radius / required (runner defaults expected)')
    rej_r = float(sr.get('rejected_object_radius_m', REJ_R))
    want = dict(theta_q=spec['p1']['theta_q'], tau=spec['p1']['tau'], minpts=spec['p1']['minpts'], max_proposals=spec['p1']['max_proposals'],
                persist=spec['p1']['persist'], persist_radius_m=spec['p1']['persist_radius_m'], platt_a=spec['platt']['a'], platt_b=spec['platt']['b'],
                memory_policy=spec['memory_policy']['name'])
    persist = spec['p1']['persist']; prad = np.float32(spec['p1']['persist_radius_m'])
    dt = r['decision_trace']
    nav = [d for d in dt if d.get('phase') == 'navigation']
    cnt = 0; prev_conf = None; prev_target = None
    for i, d in enumerate(nav):
        nc = d.get('nav3r_confirm') or {}
        if nc.get('rule') != rule: e.append(f'decision {i} nav3r_confirm.rule {nc.get("rule")}'); break
        prev_obj = bool(nav[i - 1]['is_object_target']) if i else False
        reason = d['decision_reason']
        if reason == 'waypoint_action_budget' and prev_obj: e.append(f'BFIX-b: budget re-decision after an object target (decision {i})'); break
        recover = (prev_obj and reason in FAILED) or reason == VETO
        ref = None if (i == 0 or reason == 'frontier_terminal_reached') else prev_target
        req = bool(d.get('failed_object_recovery_requested'))
        if d.get('raw_model_is_object_target'):
            rt = np.asarray(d['raw_model_target_world'], dtype=np.float32)
            near = bool(ref is not None and float(np.linalg.norm(rt[[0, 2]] - ref[[0, 2]])) <= rej_r)
            if near != nc.get('recovery_prev_target_near'): e.append(f'BFIX-a near recompute {near} != recorded {nc.get("recovery_prev_target_near")} (decision {i})'); break
            if req != bool((recover and near) or d.get('rejected_object_repick')): e.append(f'BFIX-a recovery {req} vs predicate (decision {i})'); break
            diag['near_checked'] += 1; diag['near_true'] += int(near); diag['recovery_true'] += int(req)
        else:
            if nc.get('recovery_prev_target_near') is not None or req: e.append(f'recovery fields on a frontier pick (decision {i})'); break
        prev_target_next = np.asarray(d['target_world'], dtype=np.float32)
        if d['is_object_target']:
            new = {'c': np.asarray(d['target_world'], dtype=np.float64), 'g': geom(d['details'], d['target_world'])}
            ok, clause = match(prev_conf, new, conf_r) if prev_conf is not None else (False, None)
            cnt = cnt + 1 if ok else 1; prev_conf = new; diag['clauses'][str(clause)] += 1
        else:
            cnt = 0; prev_conf = None; clause = None
        if cnt != int(d['object_confirmation_count']) or cnt != int(nc.get('count', -1)) or clause != nc.get('clause'):
            e.append(f'confirm recompute count {cnt} clause {clause} != recorded (decision {i})'); break
        prev_target = prev_target_next
    # P1 / no head / gate logits / persistence over the FULL decision trace (worker decision index = position in decision_trace)
    prev_q = None  # (index, centre) of the previous qualifying decision
    streak = 0
    for k, d in enumerate(dt):
        det = d.get('details') or {}
        if det.get('f3_head_audit') is not None: e.append(f'decision {k}: identity-head audit present'); break
        pa = det.get('p1_audit')
        if pa is None: e.append(f'decision {k}: no p1_audit'); break
        if pa.get('nav3r_p1_constants') != want: e.append(f'decision {k}: p1 constants {pa.get("nav3r_p1_constants")} != {want}'); break
        if pa.get('rule_d_fired') is not False: e.append(f'decision {k}: rule_d_fired {pa.get("rule_d_fired")}'); break
        g = det.get('gate_ground_logits'); gl = det.get('ground_logits')
        ins = pa.get('winner') is not None
        if ins:
            n_real = int(pa['inserted_index'])
            if g is None or len(g) != len(gl) or float(g[n_real]) != 100.0 or float(gl[n_real]) != 100.0:
                e.append(f'decision {k}: inserted winner without gate / ground 100.0 at index {n_real}'); break
            diag['p1_inserted'] += 1
        elif g is not None and [float(x) for x in g] != [float(x) for x in gl]:
            e.append(f'decision {k}: gate_ground_logits != ground_logits without insertion'); break
        if 'persist_streak' in pa:
            props = pa.get('proposals') or []
            b = int(np.argmax([p['q'] for p in props])); ctr = np.asarray(props[b]['center_habitat'], np.float32)
            if prev_q is not None and prev_q[0] == k - 1 and float(np.linalg.norm(ctr - prev_q[1])) <= prad:
                streak += 1
            else:
                streak = 1
            prev_q = (k, ctr)
            diag['qualifying'] += 1
            if int(pa['persist_streak']) != streak: e.append(f'decision {k}: persist_streak {pa["persist_streak"]} != recomputed {streak}'); break
            pend = streak < persist
            if pend != (pa.get('reason') == 'persistence_pending') or ins != (not pend) or (ins and pa.get('reason') != 'proposal_wins'):
                e.append(f'decision {k}: persistence semantics (streak {streak}, persist {persist}) reason {pa.get("reason")} inserted {ins}'); break
            diag['persistence_pending'] += int(pend)
            if streak == 1 and ins: diag['inserted_on_first_qualifying'] += 1
        elif ins:
            e.append(f'decision {k}: insertion without persistence bookkeeping'); break
    return e, len(nav)


def validate_main_e1(out):
    """the paired control: main package E1 records, with the main package's own validator + config (read-only, no bytecode)."""
    M = S.MAIN; mc = json.loads((M / 'package_config.json').read_text())
    mod = types.ModuleType('main_validate_v1_1'); mod.__file__ = str(M / 'redo_closedloop_validate_v1_1.py')
    exec(compile((M / 'redo_closedloop_validate_v1_1.py').read_text(), mod.__file__, 'exec'), mod.__dict__)
    exp = mc['navfix_expected_fp']; fns = mod.rule_functions(mc['redo']['confirm_rule'])
    diag = dict(clauses=collections.Counter(), near_checked=0, near_true=0, recovery_true=0, f4_decisions=0, f4_native_dtype=collections.Counter(), f4_max_abs_diff=0.0,
                f4_argmax_flips=0, f4_override_flips=0, rule_d_fired=0, p1_inserted=0)
    seen = {}; errs = []; n_rec = 0
    for run in sorted(M.glob('runs/E1_chunk*')):
        lj = json.loads((run / 'launch.json').read_text())
        if lj['arm'] != 'E1' or lj.get('components', {}).get('sha256') != mc['components']['sha256'] or lj.get('spec') != mc['arms']['E1']:
            errs.append(dict(run=run.name, errors=['main launch.json arm / components / spec mismatch'])); continue
        try:
            if (run / 'actual_execution_audit.jsonl').exists(): mod.S._audit_file(run / 'actual_execution_audit.jsonl', mc, exp)
        except AssertionError as ex:
            errs.append(dict(run=run.name, errors=[f'worker audit: {str(ex)[:200]}']))
        for f in sorted(run.glob('rollout/records_*.jsonl')):
            for l in open(f):
                if not l.endswith('\n') or not l.strip(): continue
                r = json.loads(l)
                if r.get('status') != 'complete': continue
                if r['identity_sha256'] in seen: errs.append(dict(run=run.name, errors=['duplicate main E1 record'])); continue
                seen[r['identity_sha256']] = run.name; n_rec += 1
                e, _ = check_record(r); e2, _ = mod.check_redo(r, 'E1', mc, *fns, diag)
                if e or e2: errs.append(dict(run=run.name, id=r['identity_sha256'][:12], errors=(e + e2)[:4]))
    ids = {x['identity_sha256'] for x in json.loads((P / 'selection1000.json').read_text())['episodes']}
    if set(seen) != ids: errs.append(dict(errors=[f'main E1: {len(seen)} unique complete records, {len(ids - set(seen))} selection episodes missing']))
    out['main_e1'] = dict(records=n_rec, unique=len(seen), errors=errs[:20], n_errors=len(errs), main_components_sha256=mc['components']['sha256'],
                          main_validator_sha256=S.sha(M / 'redo_closedloop_validate_v1_1.py'), near_checked=diag['near_checked'], ok=not errs)
    if errs: out['errors'].append(dict(errors=[f'main E1 control: {len(errs)} errors (see main_e1)']))


def main():
    smoke = '--smoke' in sys.argv
    pat = sys.argv[sys.argv.index('--runs') + 1] if '--runs' in sys.argv else ('runs/smoke_*' if smoke else 'runs/*_chunk*')
    c = json.loads((P / 'package_config.json').read_text()); exp = c['navfix_expected_fp']
    sel = json.loads((P / 'selection1000.json').read_text())['episodes']; ids_all = {e['identity_sha256'] for e in sel}
    fns = rule_functions(c['redo']['confirm_rule'])
    own = Path(__file__).name; own_ok = S.sha(P / own) == c['analysis_sha256'].get(own)
    out = dict(pattern=pat, smoke=smoke, validator_sha_matches_setup=own_ok, components=dict(c['components']['summary'], status=c['components']['status']), errors=[],
               records=0, decisions=0, spin=collections.Counter(), navmesh_rows=0, depth_rows=0, audit_rows=0, run_dirs=0)
    diag = dict(clauses=collections.Counter(), near_checked=0, near_true=0, recovery_true=0, p1_inserted=0, qualifying=0, persistence_pending=0, inserted_on_first_qualifying=0)
    seen = {}; depth_pool = collections.Counter()
    for run in sorted(glob.glob(str(P / pat))):
        run = Path(run); out['run_dirs'] += 1
        lj = json.loads((run / 'launch.json').read_text())
        if smoke and (lj.get('components', {}).get('sha256') != c['components']['sha256'] or lj.get('scheduler') != c['scheduler']):
            out.setdefault('skipped_other_components_or_scheduler', []).append(run.name); continue
        if lj['arm'] != 'e1p1' or lj.get('components', {}).get('sha256') != c['components']['sha256'] or lj.get('spec') != c['arms']['e1p1'] or lj.get('scheduler') != c['scheduler']:
            out['errors'].append(dict(run=run.name, errors=['launch.json arm / components / spec / scheduler != package_config'])); continue
        bad = [str(x.relative_to(run)) for x in run.rglob('*') if x.suffix in ('.mp4', '.avi', '.npz', '.pt') or x.name in ('teacher_labels.jsonl', 'clouds', 'requests', 'decision_caches')]
        if bad: out['errors'].append(dict(run=run.name, errors=[f'unexpected outputs {bad[:5]}']))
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
                if ident in seen: out['errors'].append(dict(run=run.name, id=ident[:12], errors=[f'duplicate complete record (also in {seen[ident]})'])); continue
                seen[ident] = run.name
                if ident not in ids_all: out['errors'].append(dict(run=run.name, id=ident[:12], errors=['identity outside selection1000'])); continue
                e, s = check_record(r); e2, nd = check_e1p1(r, c, *fns, diag)
                out['records'] += 1; out['decisions'] += nd
                for k in ('decisions', 'spins', 'spin_actions'): out['spin'][k] += s[k]
                if e or e2: out['errors'].append(dict(run=run.name, id=ident[:12], errors=(e + e2)[:5]))
        for l in (run / 'navfix_navmesh_audit.jsonl').open() if (run / 'navfix_navmesh_audit.jsonl').exists() else []:
            x = json.loads(l); out['navmesh_rows'] += 1
            if x['settings'] != c['navfix_navmesh_settings'] or x['sha'] != exp[x['scene']]['sha'] or x['n_vert'] != exp[x['scene']]['n_vert']: out['errors'].append(dict(run=run.name, errors=[f"navmesh fp {x['scene']}"]))
        for l in (run / 'depthspin_depth_audit.jsonl').open() if (run / 'depthspin_depth_audit.jsonl').exists() else []:
            x = json.loads(l); out['depth_rows'] += 1
            if x['depth_near'] is None or x['depth_near'] > 0.0101 or x['depth_far'] < 999: out['errors'].append(dict(run=run.name, errors=['depth planes']))
            depth_pool['frames'] += x['frames']; depth_pool['frames_gt5'] += x['frames_gt5']; depth_pool['frames_lt05'] += x['frames_lt05']
    out['unique'] = len(seen)
    if not smoke:
        if set(seen) != ids_all: out['errors'].append(dict(errors=[f'{len(seen)} unique complete e1p1 records, {len(ids_all - set(seen))} selection episodes missing']))
        if not own_ok: out['errors'].append(dict(errors=['validator differs from the version pinned at setup (analysis_sha256)']))
    if not (depth_pool['frames_gt5'] > 0 and depth_pool['frames_lt05'] > 0): out['errors'].append(dict(errors=[f'depth pool {dict(depth_pool)}']))
    if not out['navmesh_rows'] or not out['depth_rows']: out['errors'].append(dict(errors=['no navmesh / depth audit rows']))
    if '--main-e1' in sys.argv:
        validate_main_e1(out)
    out['depth_pool'] = dict(depth_pool); out['spin'] = dict(out['spin']); out['diag'] = dict(diag, clauses=dict(diag['clauses']))
    out['ok'] = bool(out['records'] and not out['errors'])
    print(json.dumps({k: (v[:20] if k == 'errors' else v) for k, v in out.items()}, indent=1))
    if '--json' in sys.argv: Path(sys.argv[sys.argv.index('--json') + 1]).write_text(json.dumps(out, indent=1))
    return 0 if out['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
