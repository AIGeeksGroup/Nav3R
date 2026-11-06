"""REDO stage M (ADDENDUM_2_ZH.md): TRAIN-only selection of M1 (geometric STOP) and M2 (low-logit veto of the confirmation
STOP) under the adopted confirmation rule C.  Logic of bare_analysis4_stop_rules_offline_20260919_r1/
select_stop_rule_params_half0_v1.py with only the decided changes:
  * data: protocol-fixed train capture (bare_redo_train_capture_20261007_r1), trajectories truncated at C's (counterfactual)
    STOP via cf_confirm_eval_v2_1.replay; SELECT set = S2 training + selection scenes, CONFIRMATION set report only;
  * logit = the decision's recorded current_target_logit (exactly what the runner's geometric-STOP / veto gates read: frozen
    MTU3D ground logit of the selected candidate); logit grid = [-inf] + percentiles 10..70 of object-target step logits
    on the SELECT set only (original: all 983 val episodes, half1 leaked);
  * M1 metric = standard SR@0.10 (ties StopSR@0.25, SPL, grid order); a geometric STOP that the runner would override with a
    follower-error turn is not offline-exact -> scored as failure in every metric and counted (original ignored it);
  * M2: unchanged rule (largest grid logit whose cancelled RIGHT stops <= 2 % of right stops; right = goal_pick, target
    within 1.0 m (3D) of an official goal object centre) on the C STOPs of the SELECT set without M1.
Usage: select_stop_params_v2_2.py <confirm_select.json> <out.json> [--partial] [--md out.md]"""
import collections, gzip, json, math, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cf_confirm_eval_v2_2 as cf  # noqa: E402

TAUS = [0.75, 1.0, 1.25, 1.5]
PCTS = (10, 20, 30, 40, 50, 60, 70)
FAIL = dict(std=0.0, stop025=0.0, spl=0.0, mtu3d025=0.0)


def goal_positions(sel_by_id):
    cache, out = {}, {}
    for k, e in sel_by_id.items():
        cp = e['content_path']
        if cp not in cache:
            cache.clear(); cache[cp] = json.loads(gzip.open(cp, 'rt').read())
        c = cache[cp]; ep = c['episodes'][int(e['episode_index'])]
        out[k] = [g['position'] for g in c['goals_by_category'][ep['scene_id'].split('/')[-1] + '_' + ep['object_category']]]
    return out


def step_table(r, end_step, gpos, diag):
    """navigation steps up to and including end_step (None = all): object flag, logit, target distance, follower error,
    dtg_before, displacement prefix, goal_pick of the current decision."""
    decs = cf.nav_decisions(r); di = 0; cur = None; disp = 0.0; rows = []
    for a in r['action_trace']:
        s = int(a['step'])
        if end_step is not None and s > end_step:
            break
        if a.get('phase') == 'navigation':
            while di < len(decs) and int(decs[di]['step']) <= s:
                d = decs[di]; di += 1
                obj = bool(d['is_object_target'])
                cur = dict(obj=obj, dlogit=d.get('current_target_logit') if obj else None,
                           goal_pick=bool(obj and min(math.dist(d['target_world'], g) for g in gpos) <= 1.0))
            # gate input = the runner variable current_target_logit, assigned only at decision time (run_mtu3d_objectnav_ab.py
            # l.1337); STOP action records do not write the field (None), so the decision value is used (ADDENDUM_3)
            lg = cur['dlogit']
            if cur['obj'] and 'current_target_logit' in a and a['current_target_logit'] is not None and a['current_target_logit'] != lg:
                diag['action_logit_neq_decision_logit'] += 1
            if cur['obj'] and a.get('current_target_logit') is None:
                diag['action_logit_missing_' + ('stop' if a['action'] == 'STOP' else 'other')] += 1
            rows.append(dict(step=s, action=a['action'], obj=cur['obj'], logit=lg, tdist=a.get('target_distance_m'),
                             ferr=a.get('planner_follower_error'), dtg=float(a['evaluation_only_dtg_m']), path=disp, goal_pick=cur['goal_pick']))
        disp += float(a.get('displacement_m') or 0.0)
    return rows


def main():
    cs_path, out_path = sys.argv[1], sys.argv[2]; partial = '--partial' in sys.argv
    cs = json.loads(Path(cs_path).read_text())
    assert cs.get('ok') and cs['mode'] == 'select', 'confirm_select.json must be a successful select run'
    names = {cf.vname(n, p): (n, p) for n, p in cf.GRID}
    adopted = cs['choice']['adopted']; cname, cprm = names[adopted]
    recs, load_info = cf.load_records('runs/cap_train_chunk*', partial)
    assert partial or load_info == cs['load'], ('record set differs from the confirm-select run', load_info, cs['load'])
    part = cf.partitions()
    sel = {e['identity_sha256']: e for e in json.loads((cf.CAP / 'selection_train600.json').read_text())['episodes']}
    gp = goal_positions({k: sel[k] for k in recs})
    g, mf = cf.make_rule(cname, cprm)
    diag = collections.Counter(); C, T, init = {}, {}, {}
    for k, r in recs.items():
        o, e, _ = cf.replay(r, g, mf, identity=False)
        assert not e, (k[:12], e)
        end = o['cf_step'] if o['cf_step'] is not None else (int(r['action_trace'][-1]['step']) if o['stop'] else None)
        C[k] = o; init[k] = float(r['initial_dtg_m']); T[k] = step_table(r, end, gp[k], diag)
        if o['stop']:
            assert T[k][-1]['step'] == end and abs(T[k][-1]['dtg'] - o['dtg']) < 1e-5 and abs(T[k][-1]['path'] - o['path']) < 1e-3, k[:12]
    ids = sorted(recs); P = {k: part[recs[k]['scene_id']] for k in ids}
    S = [k for k in ids if P[k] == 'select']; Q = [k for k in ids if P[k] == 'confirmation']
    logits = np.asarray([x['logit'] for k in S for x in T[k] if x['obj'] and x['logit'] is not None], float)
    Ls = [-1e9] + [float(np.percentile(logits, q)) for q in PCTS]

    def m1_outcome(k, tau, L):
        for x in T[k]:
            if x['action'] == 'STOP':
                break
            if x['obj'] and x['tdist'] is not None and x['tdist'] <= tau and x['logit'] is not None and x['logit'] >= L:
                if x['ferr'] is not None:
                    return 'ferr', None
                return 'stop', dict(stop=True, dtg=x['dtg'], path=x['path'], cf_step=x['step'])
        return 'base', C[k]

    def evaluate(keys, tau, L):
        ms, nf, ns = [], 0, 0
        for k in keys:
            kind, o = m1_outcome(k, tau, L) if tau is not None else ('base', C[k])
            nf += kind == 'ferr'; ns += kind == 'stop'
            ms.append(FAIL if kind == 'ferr' else cf.metrics(o, init[k]))
        return ms, nf, ns

    def summ(keys, ms):
        return {m: round(100 * float(np.mean([z[m] for z in ms])), 3) for m in cf.METRICS}

    def summ_raw(ms):
        return {m: 100 * float(np.mean([z[m] for z in ms])) for m in cf.METRICS}

    base_S, _, _ = evaluate(S, None, None)
    grid = {}
    for tau in TAUS:
        for L in Ls:
            ms, nf, ns = evaluate(S, tau, L)
            grid[(tau, L)] = dict(**summ(S, ms), ferr=nf, m1_stops=ns, raw=summ_raw(ms))
    order = list(grid)
    best = sorted(order, key=lambda t: (-grid[t]['raw']['std'], -grid[t]['raw']['stop025'], -grid[t]['raw']['spl'], order.index(t)))[0]  # unrounded (ADDENDUM_4)
    msS, _, _ = evaluate(S, *best); msQ, nfQ, nsQ = evaluate(Q, *best); base_Q, _, _ = evaluate(Q, None, None)
    scS = [recs[k]['scene_id'] for k in S]; scQ = [recs[k]['scene_id'] for k in Q]
    m1 = dict(tau=best[0], L=(None if best[1] < -1e8 else best[1]), select=grid[best], select_noM1=summ(S, base_S),
              select_delta_vs_noM1={m: cf.boot(scS, [a[m] - b[m] for a, b in zip(msS, base_S)]) for m in ('std', 'stop025', 'spl')},
              confirmation=dict(**summ(Q, msQ), ferr=nfQ, m1_stops=nsQ), confirmation_noM1=summ(Q, base_Q),
              confirmation_delta_vs_noM1={m: cf.boot(scQ, [a[m] - b[m] for a, b in zip(msQ, base_Q)]) for m in ('std', 'stop025', 'spl')},
              grid={f'{t}|{L:.4f}': v for (t, L), v in grid.items()})
    # M2 on the C STOPs (no M1), original 2 % rule
    def m2_table(keys):
        st = [T[k][-1] for k in keys if C[k]['stop']]
        right = [x for x in st if x['goal_pick']]; wrong = [x for x in st if not x['goal_pick']]
        tab = {f'{L:.4f}': dict(right_cancelled=sum(1 for x in right if x['logit'] is not None and x['logit'] < L),
                                wrong_cancelled=sum(1 for x in wrong if x['logit'] is not None and x['logit'] < L)) for L in Ls[1:]}
        return right, wrong, tab
    rS, wS, tabS = m2_table(S); rQ, wQ, tabQ = m2_table(Q)
    ok = [L for L in Ls[1:] if tabS[f'{L:.4f}']['right_cancelled'] <= 0.02 * len(rS)]
    Lv = max(ok) if ok else None
    m2 = dict(L_v=Lv, right_stops_select=len(rS), wrong_stops_select=len(wS), table_select=tabS,
              right_stops_confirmation=len(rQ), wrong_stops_confirmation=len(wQ), table_confirmation=tabQ)
    flags = ['--object-stop-rule', 'geometric', '--object-stop-radius-m', str(best[0])]
    if m1['L'] is not None:
        flags += ['--object-stop-min-logit', repr(m1['L'])]
    if Lv is not None:
        flags += ['--object-confirmation-min-logit', repr(Lv)]
    res = dict(schema='nav3r-redo-stop-params/v2_2', confirm_rule=dict(name=cname, prm=cprm, adopted=adopted), load=load_info,
               n_select=len(S), n_confirmation=len(Q), logit_grid=Ls, M1=m1, M2=m2, runner_stop_flags=flags, diag=dict(diag),
               note='logits = recorded current_target_logit (frozen MTU3D ground logit of the selected candidate = runner gate input)')
    Path(out_path).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ('M1',)} | {'M1': {k: v for k, v in m1.items() if k != 'grid'}}, indent=1))
    if '--md' in sys.argv:
        L = ['# M1/M2 selection under C (train only)', '', f"C = {adopted}; select n={len(S)}, confirmation n={len(Q)}", '',
             '| τ | L | std | StopSR@.25 | SPL | M1 stops | ferr |', '|---|---|---|---|---|---|---|']
        for (t, l), v in grid.items():
            L.append(f"| {t} | {'-inf' if l < -1e8 else round(l, 4)} | {v['std']} | {v['stop025']} | {v['spl']} | {v['m1_stops']} | {v['ferr']} |")
        L += ['', f"no-M1 select: {m1['select_noM1']}", f"M1 pick τ={best[0]} L={m1['L']}: select Δ vs no-M1 {m1['select_delta_vs_noM1']}",
              f"confirmation: {m1['confirmation']} vs no-M1 {m1['confirmation_noM1']}; Δ {m1['confirmation_delta_vs_noM1']}", '',
              f"M2 L_v={Lv}; right/wrong stops select {len(rS)}/{len(wS)}", '', '| L | right cancelled | wrong cancelled |', '|---|---|---|']
        for l, v in tabS.items():
            L.append(f"| {l} | {v['right_cancelled']} | {v['wrong_cancelled']} |")
        L += ['', f"runner stop flags: `{' '.join(flags)}`"]
        Path(sys.argv[sys.argv.index('--md') + 1]).write_text('\n'.join(L) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
