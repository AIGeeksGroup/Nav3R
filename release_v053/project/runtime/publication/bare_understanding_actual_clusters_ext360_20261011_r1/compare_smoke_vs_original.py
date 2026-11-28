"""EXT360 engineering smoke vs ORIGINAL outputs for the same 4 identities (read-only on originals; 2026-10-11).

Smoke: bare_und_route_ext360_20261011_r1/smoke_runs/* (selection_smoke_old.json = selection180 indices 84-87 = original run
und_route_chunk0084_g6) -> this package's smoke_route_* outputs (panel, sharded replay, scores).
Compared, as far as comparable: route records (scalars, decision steps, action trace), per-decision head-cache natives and
inflow map sha, label v3 rows, GT v2 cloud arrays, panel rows, deployment rows (natives, selection, winner, map / package sha),
state scores (all metrics).  Writes smoke_route_compare.json.  CPU only."""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import ext_common as EXT  # noqa: E402

ORIG = EXT.PUB / 'bare_understanding_actual_clusters_20261011_r1'
ORIG_RUN = EXT.OLD_ROUTE / 'runs/und_route_chunk0084_g6'
SKIP_REC = ('runtime_seconds', 'video', 'nav3r_component_sha256')


def rows(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def npz_equal(a, b, keys=None):
    with np.load(a) as x, np.load(b) as y:
        ks = sorted(set(x.files) | set(y.files)) if keys is None else keys
        return {k: bool(k in x.files and k in y.files and x[k].shape == y[k].shape and np.array_equal(x[k], y[k])) for k in ks}


def main():
    out = H / 'smoke_route_compare.json'; assert not out.exists()
    _, _, _, sidx = EXT.route_index('smoke_old')
    _, _, _, oidx = EXT.route_index('orig180', run_dirs=[ORIG_RUN])
    ids = sorted(sidx); assert ids and set(ids) <= set(oidx), 'smoke identities must be original identities'
    res = dict(identities=[i[:12] for i in ids], records={}, decisions={}, labels={}, gt={})
    for i in ids:
        a, b = sidx[i]['record'], oidx[i]['record']
        sc = [k for k in set(a) | set(b) if k not in SKIP_REC and not isinstance(a.get(k), (dict, list)) and not isinstance(b.get(k), (dict, list))]
        act = lambda r: [(x.get('step'), x.get('action'), x.get('collision'), x.get('phase')) for x in r['action_trace']]
        disp = max([abs(float(x.get('displacement_m') or 0.0) - float(y.get('displacement_m') or 0.0)) for x, y in zip(a['action_trace'], b['action_trace'])] or [0.0])
        tw = [float(np.max(np.abs(np.asarray(x['target_world'], float) - np.asarray(y['target_world'], float)))) for x, y in zip(a['decision_trace'], b['decision_trace'])
              if x.get('target_world') is not None and y.get('target_world') is not None]
        lg = [abs(float(x['current_target_logit']) - float(y['current_target_logit'])) for x, y in zip(a['decision_trace'], b['decision_trace'])
              if x.get('current_target_logit') is not None and y.get('current_target_logit') is not None]
        res['records'][i[:12]] = dict(scalar_keys=len(sc), scalar_differences=sorted(k for k in sc if a.get(k) != b.get(k)),
                                      decision_steps_equal=[d['step'] for d in a['decision_trace']] == [d['step'] for d in b['decision_trace']],
                                      actions_equal=act(a) == act(b), action_trace_fully_equal=a['action_trace'] == b['action_trace'],
                                      max_abs_displacement_diff_m=disp, max_abs_target_world_diff_m=max(tw or [0.0]), max_abs_target_logit_diff=max(lg or [0.0]),
                                      steps=(a['steps'], b['steps']), decisions=(a['decision_count'], b['decision_count']), success_010m=(a['success_010m'], b['success_010m']),
                                      final_dtg_m=(a['final_dtg_m'], b['final_dtg_m']))
        nd = min(a['decision_count'], b['decision_count']); dn = []
        for d in range(nd):
            pa, pb = sidx[i]['pairs'][d]['pair'], oidx[i]['pairs'][d]['pair']
            ha, hb = EXT.head_natives(pa, d), EXT.head_natives(pb, d)
            nat = all(ha[k].shape == hb[k].shape and np.array_equal(ha[k], hb[k]) for k in ha)
            same_shape = all(ha[k].shape == hb[k].shape for k in ha)
            mx = {k: float(np.max(np.abs(ha[k].astype(float) - hb[k].astype(float)))) if same_shape and ha[k].size else None for k in ha}
            sel_same = None
            if same_shape:
                ra, rb = np.flatnonzero(ha['real_obj_mask']), np.flatnonzero(hb['real_obj_mask'])
                if len(ra) and len(rb):
                    sel_same = int(ra[np.argmax(ha['baseline_ground_logits'][ra])]) == int(rb[np.argmax(hb['baseline_ground_logits'][rb])])
            msha = None
            if pa['inflow_path'] and pb['inflow_path']:
                with np.load(pa['inflow_path']) as x, np.load(pb['inflow_path']) as y:
                    msha = str(x['map_sha256']) == str(y['map_sha256'])
            dn.append(dict(decision=d, head_natives_equal=nat, same_candidate_count=same_shape, max_abs_diff=mx, baseline_argmax_equal=sel_same, inflow_map_sha_equal=msha))
        res['decisions'][i[:12]] = dn
        la, lb = sidx[i]['labels'], oidx[i]['labels']
        res['labels'][i[:12]] = dict(states_equal=sorted(la) == sorted(lb),
                                     observed_equal=all(la[d]['observed_target'] == lb[d]['observed_target'] for d in set(la) & set(lb)),
                                     positives_equal=all(la[d]['positive_candidates'] == lb[d]['positive_candidates'] for d in set(la) & set(lb)))
        g = []
        for d in sorted(set(la) & set(lb)):
            fa = Path(sidx[i]['gt_dir']) / f'{i}_{d:04d}.npz'; fb = Path(oidx[i]['gt_dir']) / f'{i}_{d:04d}.npz'
            g.append(dict(decision=d, arrays_equal=npz_equal(fa, fb), file_sha_equal=EXT.sha(fa) == EXT.sha(fb)))
        res['gt'][i[:12]] = g
    # panel rows
    sp = {(p['identity'], p['decision']): p for p in json.loads((H / 'smoke_route_panel.json').read_text())}
    op = {(p['identity'], p['decision']): p for p in json.loads((ORIG / 'panel.json').read_text()) if p['identity'] in set(ids)}
    pf = {}
    for k in set(sp) | set(op):
        if k not in sp or k not in op:
            pf['missing_state'] = pf.get('missing_state', 0) + 1; continue
        for f in set(sp[k]) | set(op[k]):
            if sp[k].get(f) != op[k].get(f):
                pf[f] = pf.get(f, 0) + 1
    res['panel'] = dict(smoke_states=len(sp), original_states=len(op), field_differences=pf)
    # deployment rows
    sd = {(r['identity'], r['decision']): r for r in rows(H / 'smoke_route_replay_full_r1/merged/deployment.jsonl')}
    od = {(r['identity'], r['decision']): r for r in rows(ORIG / 'replay_full_r1/deployment.jsonl') if r['identity'] in set(ids)}
    dd = dict(smoke_rows=len(sd), original_rows=len(od), common=len(set(sd) & set(od)), only_smoke=len(set(sd) - set(od)), only_original=len(set(od) - set(sd)))
    cnt = {}
    for k in set(sd) & set(od):
        a, b = sd[k], od[k]
        for f in ('native_query_locs_mtu3d', 'native_real_obj_mask', 'native_ground_logits', 'native_decision_logits', 'point_selected', 'winner', 'map_sha', 'package_sha', 'n_selected'):
            cnt.setdefault(f, [0, 0]); cnt[f][int(a.get(f) == b.get(f))] += 1
    dd['field_equal_counts[differ,equal]'] = cnt
    dd['point_selected_panel_states'] = dict(smoke=sum(sd[k]['point_selected'] for k in sp if k in sd), original=sum(od[k]['point_selected'] for k in op if k in od))
    res['deployment'] = dd
    # state scores
    ss = {(r['identity'], r['decision']): r for r in rows(H / 'smoke_route_scores_actual_r1/state_scores.jsonl')}
    os_ = {(r['identity'], r['decision']): r for r in rows(ORIG / 'scores_actual_r1/state_scores.jsonl') if r['identity'] in set(ids)}
    md = []; eq = 0
    for k in sorted(set(ss) & set(os_)):
        same = ss[k]['metrics'] == os_[k]['metrics']; eq += int(same)
        if not same:
            ma, mb = ss[k]['metrics']['0.1'], os_[k]['metrics']['0.1']
            md.append(dict(identity=k[0][:12], decision=k[1], point_selected=(ss[k]['point_selected'], os_[k]['point_selected']),
                           cat_overlap_baseline=(ma['baseline']['category']['overlap'], mb['baseline']['category']['overlap']),
                           cat_overlap_point=(ma['point']['category']['overlap'], mb['point']['category']['overlap'])))
    res['scores'] = dict(smoke_states=len(ss), original_states=len(os_), metrics_identical=eq, metrics_different=md)
    res['summary'] = dict(
        records_scalars_identical=all(not v['scalar_differences'] for v in res['records'].values()),
        actions_identical=all(v['actions_equal'] for v in res['records'].values()),
        head_natives_identical=all(x['head_natives_equal'] for v in res['decisions'].values() for x in v),
        baseline_argmax_identical=all(x['baseline_argmax_equal'] in (True, None) for v in res['decisions'].values() for x in v),
        inflow_map_sha_identical=all(x['inflow_map_sha_equal'] in (True, None) for v in res['decisions'].values() for x in v),
        labels_identical=all(v['states_equal'] and v['observed_equal'] and v['positives_equal'] for v in res['labels'].values()),
        gt_arrays_identical=all(all(x['arrays_equal'].values()) for v in res['gt'].values() for x in v),
        panel_differing_fields=sorted(pf), deployment_rows_common=dd['common'], state_metrics_identical=f'{eq}/{len(set(ss) & set(os_))}')
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res['summary'], indent=1)); print(json.dumps(dict(deployment=dd, scores_different=md), indent=1))


if __name__ == '__main__':
    main()
