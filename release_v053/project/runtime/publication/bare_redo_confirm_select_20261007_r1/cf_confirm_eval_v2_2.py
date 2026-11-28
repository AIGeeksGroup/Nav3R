"""REDO stage C (PREREG_CONFIRM_SELECT_ZH.md): offline-exact counterfactual evaluation and TRAIN-only selection of the
generic, category-independent STOP-confirmation rule.

Data: complete records of the protocol-fixed bare capture bare_redo_train_capture_20261007_r1/runs/cap_train_chunk*/
(C0 rule, BFIX a+b, no M1/M2, depth defaults + per-decision spin + re-baked navmesh), deduplicated by identity.

Why offline evaluation is exact: every grid variant is at least as permissive as C0 (each is C0 OR something, or contains
C0), so along the recorded trajectory its confirmation count is >= the C0 count at every decision (induction over the
same decision sequence).  Without M1/M2 the count is used only by the reached-object branch (count >= 2 -> STOP, else a
validation turn), and nothing at decision level (recovery, BFIX-a, re-pick) depends on it.  Hence the variant trajectory
equals the recorded one up to the first step at which the variant says STOP where the record shows a validation turn;
that STOP ends the episode and its outcome is computable from the record (position unchanged by turns).  Any other kind
of divergence is impossible and is reported as an error (the run then fails).

The rule code itself is NOT re-implemented: _nav3r_confirm_geom / _nav3r_confirm_match are extracted verbatim from the
deployed runner entry (redo_runner_entry_v1.py) and executed with NAV3R_CONFIRM set per variant.

Modes:
  identity  lock-step C0 replay must reproduce every recorded decision count / clause / BFIX-a predicate / recovery flag,
            every navigation-step count and validation turn, the STOP step, final DTG, path length, Success@0.10 and SPL.
  select    counterfactual outcome of every grid variant; paired vs C0 on the SELECT set (S2 training + selection scenes,
            ~502 episodes), scene-clustered bootstrap CI + scene sign-flip p; choice and adoption rule fixed in the prereg;
            all variants and the choice are also REPORTED on the CONFIRMATION set (S2 confirmation scenes, ~98 episodes).
Usage: cf_confirm_eval_v2.py <identity|select> <out.json> [--runs GLOB] [--partial] [--md out.md]"""
import collections, glob, json, math, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PUB = HERE.parent
CAP = PUB / 'bare_redo_train_capture_20261007_r1'
RUNNER_ENTRY = CAP / 'redo_runner_entry_v1.py'
S2 = PUB.parent / 'ptv3' / 'bare_v182b_scene_split_S2_20260919.json'
FAILED = frozenset({'repeated_collision', 'no_progress', 'alternating_turns', 'waypoint_action_budget', 'greedy_geodesic_follower_failure'})
REQ = 2            # --object-confirmations-required (runner default, capture flags unchanged)
CONF_R = 1.0       # --object-confirmation-radius
TERM = 0.35        # --object-terminal-stop-distance
REJ_R = 1.0        # --rejected-object-radius-m
GRID = ([('C0', None)] + [('radius', r) for r in (1.5, 2.0, 3.0, 4.0, None)] + [('box', d) for d in (0.0, 0.25, 0.5)]
        + [('overlap', d) for d in (0.0, 0.25, 0.5)] + [('halfdiag', k) for k in (1.0, 1.5, 2.0, 3.0)] + [('memid', None)])
METRICS = ('std', 'stop025', 'spl', 'mtu3d025')
BOOT_N, BOOT_SEED, FLIP_N = 10000, 20261007, 200000


def vname(name, prm):
    return name if prm is None and name in ('C0', 'memid') else f'{name}({"inf" if prm is None else prm})'


def load_rule_code():
    """exec the deployed runner's helper text (between the NAV3R_COMPONENT_SHAS line and _nav3r_json_sanitize)."""
    src = RUNNER_ENTRY.read_text(encoding='utf-8')
    i = src.index('def _nav3r_confirm_geom(details, target_world):'); j = src.index('def _nav3r_json_sanitize(x):')
    code = src[i:j]
    assert code.count('def _nav3r_confirm_geom') == 1 and code.count('def _nav3r_confirm_match') == 1
    return code


RULE_CODE = load_rule_code()


def make_rule(name, prm):
    ns = {'np': np, 'NAV3R_CONFIRM': {'name': name, 'prm': prm} if name != 'C0' else {'name': 'C0'}}
    exec(compile(RULE_CODE, str(RUNNER_ENTRY) + ':confirm_helpers', 'exec'), ns)
    return ns['_nav3r_confirm_geom'], ns['_nav3r_confirm_match']


def load_records(pattern, partial):
    recs, dup, dup_conflict, nbytes = {}, 0, [], 0
    for f in sorted(glob.glob(str(CAP / pattern / 'rollout' / 'records_*.jsonl'))):
        for l in open(f, encoding='utf-8'):
            if not (l.strip() and l.endswith('\n')):
                continue
            r = json.loads(l)
            if r.get('status') != 'complete':
                continue
            k = r['identity_sha256']
            if k in recs:
                dup += 1
                o = recs[k]
                if (o['steps'], o['stop_called'], o['final_dtg_m']) != (r['steps'], r['stop_called'], r['final_dtg_m']):
                    dup_conflict.append(k[:12])
                continue
            recs[k] = r
    sel = json.loads((CAP / 'selection_train600.json').read_text())['episodes']
    ids = {e['identity_sha256'] for e in sel}
    extra = sorted(set(recs) - ids); missing = sorted(ids - set(recs))
    assert not extra, ('records outside selection_train600', extra[:3])
    assert not dup_conflict, ('conflicting duplicate complete records', dup_conflict[:5])
    if not partial:
        assert not missing, (f'{len(missing)} selection episodes have no complete record (use --partial only for code tests)')
    return recs, dict(n=len(recs), duplicates=dup, missing=len(missing))


def partitions():
    s = json.loads(S2.read_text())
    tr, se, co = set(s['training_scenes']), set(s['selection_scenes']), set(s['confirmation_scenes'])
    assert not (tr & se) and not (tr & co) and not (se & co) and len(tr | se | co) == s['scene_count'] == 145
    return {**{x: 'select' for x in tr | se}, **{x: 'confirmation' for x in co}}


def nav_decisions(r):
    d = [x for x in r['decision_trace'] if x.get('phase') == 'navigation']
    assert all(int(d[i]['step']) <= int(d[i + 1]['step']) for i in range(len(d) - 1))
    return d


def recorded_outcome(r):
    return dict(stop=bool(r['stop_called']), dtg=float(r['final_dtg_m']), path=float(r['path_length_m']), cf_step=None)


def metrics(o, init):
    s, d = o['stop'], o['dtg']
    std = float(s and d < 0.10)
    return dict(std=std, stop025=float(s and d <= 0.25), spl=std * init / max(init, o['path'], 1e-8), mtu3d025=float(d <= 0.25))


def replay(r, geom_fn, match_fn, identity):
    """Lock-step replay of the E1 STOP state machine.  Returns (outcome, errors, diag)."""
    errs, diag = [], collections.Counter()
    decs = nav_decisions(r); di = 0
    cnt = 0; prev_conf = None; prev_obj = False; prev_target = None; cur = None
    disp_before = 0.0
    for a in r['action_trace']:
        s = int(a['step'])
        if a.get('phase') == 'navigation':
            while di < len(decs) and int(decs[di]['step']) <= s:
                dd = decs[di]; di += 1
                raw_obj = bool(dd['raw_model_is_object_target'])
                if identity:
                    near = None
                    # runner: frontier_terminal_reached sets target_world = None before the forced re-decision, so the
                    # BFIX-a reference target is None there (recovery needs a previous OBJECT target, unaffected)
                    pt = None if dd.get('decision_reason') == 'frontier_terminal_reached' else prev_target
                    if raw_obj:
                        rt = np.asarray(dd['raw_model_target_world'], np.float64)
                        near = bool(pt is not None and float(np.linalg.norm(rt[[0, 2]] - pt[[0, 2]])) <= REJ_R)
                        if near != (dd.get('nav3r_confirm') or {}).get('recovery_prev_target_near'):
                            errs.append(f'BFIX-a near recompute {near} != recorded (decision {di - 1})')
                    recover = prev_obj and dd.get('decision_reason') in FAILED
                    req = bool(raw_obj and ((recover and bool(near)) or bool(dd.get('rejected_object_repick'))))
                    if req != bool(dd['failed_object_recovery_requested']):
                        errs.append(f'recovery flag {req} != recorded (decision {di - 1})')
                    if dd.get('rejected_object_repick'):
                        errs.append('rejected_object_repick without M2 (decision %d)' % (di - 1))
                    diag['recovery_requested'] += int(bool(dd['failed_object_recovery_requested']))
                obj = bool(dd['is_object_target']); tw = np.asarray(dd['target_world'], np.float64)
                if obj:
                    new = {'c': tw.copy(), 'g': geom_fn(dd.get('details'), dd['target_world'])}
                    diag['geom_' + ('none' if new['g'] is None else new['g']['src'])] += 1
                    ok, clause = (False, None)
                    if prev_conf is not None:
                        ok, clause = match_fn(prev_conf, new, CONF_R)
                    cnt = cnt + 1 if ok else 1; prev_conf = new
                    if ok and clause not in ('C0', None):
                        diag['clause_' + clause] += 1
                else:
                    cnt = 0; prev_conf = None; clause = None
                if identity:
                    if cnt != int(dd['object_confirmation_count']) or cnt != int((dd.get('nav3r_confirm') or {}).get('count', -1)):
                        errs.append(f'decision count {cnt} != recorded {dd["object_confirmation_count"]} (decision {di - 1})')
                    if (dd.get('nav3r_confirm') or {}).get('clause') != (clause if obj else None):
                        errs.append(f'clause {clause} != recorded {(dd.get("nav3r_confirm") or {}).get("clause")} (decision {di - 1})')
                prev_obj = obj; prev_target = np.asarray(dd['target_world'], np.float32).astype(np.float64)
                cur = dict(obj=obj)
            if cur is None:
                errs.append(f'navigation action before first decision (step {s})')
                break
            fe, npl, td = a.get('planner_follower_error'), a.get('planner_follower_actions_planned'), a.get('terminal_distance_m')
            if cur['obj'] and (npl is None or td is None):
                errs.append(f'object target with null planner fields (step {s})')
                break
            reached = bool(cur['obj'] and fe is None and int(npl) == 0 and float(td) <= TERM)
            cf = ('STOP' if cnt >= REQ else 'VALID') if reached else 'OTHER'
            rec = 'STOP' if a['action'] == 'STOP' else ('VALID' if a.get('object_validation_turn') else 'OTHER')
            if a.get('object_confirmation_vetoed'):
                errs.append(f'veto in a no-M2 record (step {s})')
            if identity and int(a.get('object_confirmation_count', -1)) != cnt:
                errs.append(f'step count {cnt} != recorded {a.get("object_confirmation_count")} (step {s})')
            if cf == 'STOP':
                if rec == 'STOP':
                    out = recorded_outcome(r)
                    if identity:
                        if abs(float(a['evaluation_only_dtg_m']) - out['dtg']) > 1e-5:
                            errs.append('final_dtg != STOP-step dtg')
                        if abs(disp_before - out['path']) > 1e-3:
                            errs.append(f'path_length {out["path"]} != displacement prefix {disp_before}')
                    return out, errs, diag
                if rec != 'VALID':
                    errs.append(f'divergence cf STOP vs recorded {rec} (step {s})')
                    break
                assert not identity
                return dict(stop=True, dtg=float(a['evaluation_only_dtg_m']), path=disp_before, cf_step=s), errs, diag
            if rec != cf:
                errs.append(f'divergence cf {cf} vs recorded {rec} (step {s})')
                break
        disp_before += float(a.get('displacement_m') or 0.0)
    out = recorded_outcome(r)
    if identity and out['stop']:
        errs.append('recorded STOP not reproduced')
    if identity and not out['stop'] and abs(disp_before - out['path']) > 1e-3:
        errs.append(f'path_length {out["path"]} != displacement sum {disp_before}')
    return out, errs, diag


def boot_raw(scenes, d):
    """UNROUNDED [mean, lo, hi] in percentage points (selection / adoption decisions use these; ADDENDUM_4)."""
    by = collections.defaultdict(list)
    for s, v in zip(scenes, d): by[s].append(v)
    keys = sorted(by); arrs = [np.asarray(by[k], float) for k in keys]; rng = np.random.default_rng(BOOT_SEED); out = np.empty(BOOT_N)
    for i in range(BOOT_N): out[i] = np.concatenate([arrs[j] for j in rng.integers(0, len(keys), len(keys))]).mean()
    return [100 * float(np.mean(d)), 100 * float(np.percentile(out, 2.5)), 100 * float(np.percentile(out, 97.5))]


def boot(scenes, d):
    return [round(x, 3) for x in boot_raw(scenes, d)]


def signflip(scenes, d):
    by = collections.defaultdict(list)
    for s, v in zip(scenes, d): by[s].append(v)
    sums = np.asarray([np.sum(v) for v in by.values()]); obs = abs(sums.sum())
    if obs == 0: return 1.0
    rng = np.random.default_rng(BOOT_SEED); flips = rng.choice([-1.0, 1.0], size=(FLIP_N, len(sums)))
    return round(float((np.abs(flips @ sums) >= obs - 1e-12).mean()), 5)


def main():
    mode, out_path = sys.argv[1], sys.argv[2]
    assert mode in ('identity', 'select')
    pattern = sys.argv[sys.argv.index('--runs') + 1] if '--runs' in sys.argv else 'runs/cap_train_chunk*'
    partial = '--partial' in sys.argv
    recs, load_info = load_records(pattern, partial)
    part = partitions()
    for r in recs.values():
        prot = r.get('nav3r_protocol') or {}
        assert prot.get('confirm_rule') == {'name': 'C0'} and prot.get('bfix') == 'a+b', r['identity_sha256'][:12]
        assert r['object_confirmations_required'] == REQ and r['object_confirmation_radius_m'] == CONF_R
        assert r['scene_id'] in part, r['scene_id']
    res = dict(schema='nav3r-redo-confirm-select/v2_2', mode=mode, runs=pattern, load=load_info, runner_entry=str(RUNNER_ENTRY))
    # identity (always run first; any error fails the run)
    g0, m0 = make_rule('C0', None)
    ident = collections.Counter(); errors = []; geomc = collections.Counter(); base = {}
    for k, r in sorted(recs.items()):
        o, e, dg = replay(r, g0, m0, identity=True)
        geomc.update({x: v for x, v in dg.items() if x.startswith('geom_') or x == 'recovery_requested'})
        m = metrics(o, float(r['initial_dtg_m']))
        if abs(m['std'] - float(r['success_010m'])) > 0 or abs(m['spl'] - float(r['spl_010m'])) > 1e-6:
            e.append(f'metric recompute std {m["std"]}/{r["success_010m"]} spl {m["spl"]:.6f}/{r["spl_010m"]}')
        ident['ok' if not e else 'error'] += 1
        if e: errors.append(dict(id=k[:12], scene=r['scene_id'], errors=e[:4]))
        base[k] = o
    res['identity'] = dict(counts=dict(ident), errors=errors[:50], n_errors=len(errors), geometry=dict(geomc))
    print('identity', json.dumps(res['identity']['counts']), 'n_errors', len(errors), json.dumps(dict(geomc)), flush=True)
    if errors:
        res['ok'] = False
        Path(out_path).write_text(json.dumps(res, indent=1)); print(json.dumps(errors[:10], indent=1)); return 1
    if mode == 'identity':
        res['ok'] = True; Path(out_path).write_text(json.dumps(res, indent=1)); return 0
    # counterfactuals
    ids = sorted(recs); scenes = [recs[k]['scene_id'] for k in ids]; parts = [part[s] for s in scenes]
    init = {k: float(recs[k]['initial_dtg_m']) for k in ids}
    per = {}
    for name, prm in GRID:
        g, mf = make_rule(name, prm); outs, cfe, dgs = {}, [], collections.Counter()
        for k in ids:
            o, e, dg = replay(recs[k], g, mf, identity=False)
            if e: cfe.append(dict(id=k[:12], errors=e[:3]))
            dgs.update({x: v for x, v in dg.items() if x.startswith('clause_')})
            outs[k] = o
        if cfe:
            res['ok'] = False; res['cf_errors'] = {vname(name, prm): cfe[:20]}
            Path(out_path).write_text(json.dumps(res, indent=1)); print('cf errors', vname(name, prm), cfe[:5]); return 1
        per[vname(name, prm)] = dict(outs=outs, clauses=dict(dgs))
    C0m = {k: metrics(base[k], init[k]) for k in ids}
    table = {}
    for v, x in per.items():
        row = {}
        for P in ('select', 'confirmation', 'all'):
            idx = [i for i, p in enumerate(parts) if P == 'all' or p == P]
            ks = [ids[i] for i in idx]; sc = [scenes[i] for i in idx]
            mv = [metrics(x['outs'][k], init[k]) for k in ks]
            changed = [k for k in ks if x['outs'][k]['cf_step'] is not None]
            row[P] = dict(n=len(ks), n_scenes=len(set(sc)), changed=len(changed),
                          changed_success=int(sum(metrics(x['outs'][k], init[k])['std'] for k in changed)),
                          changed_was_success_c0=int(sum(C0m[k]['std'] for k in changed)),
                          **{mm: round(100 * float(np.mean([z[mm] for z in mv])), 3) for mm in METRICS},
                          raw={mm: 100 * float(np.mean([z[mm] for z in mv])) for mm in METRICS})
            if v != 'C0':
                row[P]['delta_raw'] = {mm: boot_raw(sc, [mv[i][mm] - C0m[k][mm] for i, k in enumerate(ks)]) for mm in ('std', 'stop025', 'spl')}
                row[P]['delta'] = {mm: [round(x, 3) for x in v_] for mm, v_ in row[P]['delta_raw'].items()}
                row[P]['signflip_p_std'] = signflip(sc, [mv[i]['std'] - C0m[k]['std'] for i, k in enumerate(ks)])
        row['clauses'] = x['clauses']
        table[v] = row
    res['variants'] = table
    # choice (PREREG): max select std; ties -> stop025 -> spl -> fewer changed episodes -> grid order; adopt iff CI low > 0
    order = [vname(n, p) for n, p in GRID]
    cand = [v for v in order if v != 'C0']
    best = sorted(cand, key=lambda v: (-table[v]['select']['raw']['std'], -table[v]['select']['raw']['stop025'], -table[v]['select']['raw']['spl'],
                                       table[v]['select']['changed'], order.index(v)))[0]
    lo = table[best]['select']['delta_raw']['std'][1]  # unrounded (ADDENDUM_4)
    adopted = best if (lo > 0) else 'C0'
    res['choice'] = dict(best_variant=best, best_select_delta_std=table[best]['select']['delta']['std'], ci_low=lo,
                         adopted=adopted, rule='max select std SR@0.10 (ties stop025, spl, fewer changed, grid order); adopt iff '
                                                'scene-cluster 95% CI lower bound of paired delta vs C0 > 0, else C0',
                         confirmation_report=table[best]['confirmation'])
    res['ok'] = True
    Path(out_path).write_text(json.dumps(res, indent=1))
    print(json.dumps(res['choice'], indent=1))
    if '--md' in sys.argv:
        L = ['# confirmation-rule selection (train only)', '', f"records {load_info}", '',
             '| variant | sel n | sel std | sel Δstd [CI] | p | sel StopSR@.25 | sel SPL | changed (succ/was) | conf std | conf Δstd [CI] |',
             '|---|---|---|---|---|---|---|---|---|---|']
        for v in order:
            t = table[v]; s, c = t['select'], t['confirmation']
            L.append(f"| {v} | {s['n']} | {s['std']} | {s.get('delta', {}).get('std', '-')} | {s.get('signflip_p_std', '-')} | {s['stop025']} | "
                     f"{s['spl']} | {s['changed']} ({s['changed_success']}/{s['changed_was_success_c0']}) | {c['std']} | {c.get('delta', {}).get('std', '-')} |")
        L += ['', f"best {best}, CI low {lo} -> adopted **{adopted}**"]
        Path(sys.argv[sys.argv.index('--md') + 1]).write_text('\n'.join(L) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
