"""PTS2 smoke check (a) (read-only): the bare trajectory of a PTS2 record must be IDENTICAL to the redo capture's record of the
same identity (bare_redo_train_capture_20261007_r1): the point pipeline is write-disabled and MTU3D's inputs are unchanged.
Two tiers:
  TRAJECTORY (must be exactly equal; the requirement):
    record   steps, final_dtg_m, success / success_010m / success_025m, spl, path_length_m, stop_called, decision_count,
             oracle_success, collisions, forward_actions, initial_dtg_m, category, scene;
    actions  per action: step, phase, action, collision, displacement_m, evaluation_only_dtg_m, map_update (occupancy),
             spin view / index;
    decisions every DISCRETE field of every decision entry (reasons, object/frontier flags, selected indices, candidate
             counts, confirmation counts, recovery flags, decision-input structure, frontier counts) exactly, and every
             float (targets, logits, candidate boxes, probabilities) to <= TOL_TARGET for target_world / raw_model_target_world
             (follower input) -- other floats are tier 2;
  NUMERICS (reported against the run-to-run floor of the redo capture itself, redo_rerun_determinism_v1.py): max |diff| of
    decision floats (ground / decision logits, candidate boxes, frontier probability, current_target_logit) and of the head
    caches (qfeat fp16, query_locs, logits), bit-exact head count, ground-argmax agreement.
Point-pipeline keys (zplusm_runtime, worker / roundtrip seconds, PTv3 audits, capture paths, point-branch flags) are excluded
and the point-map differences (commits, highres points) are reported only.
Usage: compare_old_identity_v1.py 'RECORD_GLOB' [--json out]"""
import glob, json, re, sys
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parent
OLD = P.parent / 'bare_redo_train_capture_20261007_r1'
TOL_TARGET = 1.0e-4
REC_KEYS = ('steps', 'final_dtg_m', 'success', 'success_010m', 'success_025m', 'spl', 'path_length_m', 'stop_called', 'decision_count',
            'oracle_success', 'collisions', 'forward_actions', 'initial_dtg_m', 'object_category', 'scene_id')
ACT_KEYS = ('step', 'phase', 'action', 'collision', 'displacement_m', 'evaluation_only_dtg_m', 'map_update', 'spin_view_index', 'spin_index')
DEC_SKIP = {'zplusm_runtime', 'zplusm_error', 'worker_seconds', 'roundtrip_seconds'}
DET_SKIP = {'global_cloud_capture_path', 'ptv3_candidate_memory_audit', 'v182_layer34_quality_gate_audit', 'ptv3_candidate_coverage_rate',
            'nav3r_point_branch_active', 'nav3r_no_point_baseline_abstention', 'nav3r_no_point_baseline_abstention_reason',
            'nav3r_no_point_exact_baseline_code_path', 'ptv3_spatial_query_locs_source', 'ptv3_candidate_local_enabled'}
TARGET_KEYS = ('target_world', 'raw_model_target_world')
HEAD_KEYS = ('qfeat', 'query_locs_mtu3d', 'real_obj_mask', 'baseline_ground_logits', 'baseline_decision_logits', 'goal_category', 'decision_index')


def records(pattern):
    out = {}
    for f in glob.glob(pattern):
        for l in open(f):
            if l.endswith('\n') and l.strip():
                r = json.loads(l)
                if r.get('status') == 'complete':
                    out[r['identity_sha256']] = (r, Path(f).parents[1])
    return out


def old_record(ident):
    prof = json.loads((P / 'analysis/old_capture_profile_v2.json').read_text())
    run = next(e['run'] for e in prof['episodes'] if e['id'] == ident)
    for f in glob.glob(str(OLD / 'runs' / run / 'rollout/records_*.jsonl')):
        for l in open(f):
            if ident in l:
                r = json.loads(l)
                if r.get('identity_sha256') == ident and r.get('status') == 'complete':
                    return r, OLD / 'runs' / run
    raise KeyError(ident)


def first_diff(a, b, path=''):
    """exact structural diff (floats compared exactly)"""
    if type(a) != type(b):
        return f'{path}: type {type(a).__name__} != {type(b).__name__}'
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f'{path}.{k}: missing on one side'
            d = first_diff(a[k], b[k], f'{path}.{k}')
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f'{path}: len {len(a)} != {len(b)}'
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_diff(x, y, f'{path}[{i}]')
            if d:
                return d
        return None
    return None if a == b else f'{path}: {str(a)[:60]} != {str(b)[:60]}'


def split_diff(a, b, path, acc):
    """discrete leaves must be equal (first mismatch -> acc['discrete']); float leaves -> max |diff| per top-level key"""
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str) or isinstance(b, str):
        if a != b and acc['discrete'] is None:
            acc['discrete'] = f'{path}: {str(a)[:60]} != {str(b)[:60]}'
        return
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, int) and isinstance(b, int):
            if a != b and acc['discrete'] is None:
                acc['discrete'] = f'{path}: {a} != {b}'
            return
        key = re.sub(r'\[\d+\]', '', path).split('.')[-1]
        acc['float'][key] = max(acc['float'].get(key, 0.0), abs(float(a) - float(b)))
        return
    if type(a) != type(b):
        if acc['discrete'] is None:
            acc['discrete'] = f'{path}: type {type(a).__name__} != {type(b).__name__}'
        return
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                if acc['discrete'] is None:
                    acc['discrete'] = f'{path}.{k}: missing on one side'
                continue
            split_diff(a[k], b[k], f'{path}.{k}', acc)
        return
    if isinstance(a, list):
        if len(a) != len(b):
            if acc['discrete'] is None:
                acc['discrete'] = f'{path}: len {len(a)} != {len(b)}'
            return
        for i, (x, y) in enumerate(zip(a, b)):
            split_diff(x, y, f'{path}[{i}]', acc)


def dec_view(d):
    v = {k: x for k, x in d.items() if k not in DEC_SKIP}
    if isinstance(v.get('details'), dict):
        v['details'] = {k: x for k, x in v['details'].items() if k not in DET_SKIP}
    return v


def heads(orun, run, ident, n):
    maxd = {}; exact = 0; argmax_eq = 0; shape_mismatch = 0
    for i in range(n):
        with np.load(orun / 'clouds' / f'head_{ident}_{i:04d}.npz') as a, np.load(run / 'clouds' / f'head_{ident}_{i:04d}.npz') as b:
            ex = True
            for k in HEAD_KEYS:
                x, y = a[k], b[k]
                if x.shape != y.shape:
                    shape_mismatch += 1; ex = False; continue
                if x.dtype.kind in 'fc' and x.size:
                    maxd[k] = max(maxd.get(k, 0.0), float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max()))
                ex &= bool(np.array_equal(x, y))
            exact += ex
            argmax_eq += int(a['baseline_ground_logits'].argmax() == b['baseline_ground_logits'].argmax()
                             and a['baseline_decision_logits'].argmax() == b['baseline_decision_logits'].argmax())
    return dict(heads_compared=n, heads_bit_exact=exact, argmax_equal=argmax_eq, shape_mismatch=shape_mismatch, max_abs_diff=maxd)


def main():
    new = records(sys.argv[1])
    res = []
    for ident, (r, run) in sorted(new.items()):
        o, orun = old_record(ident)
        row = dict(identity=ident[:16], run=run.name, old_run=orun.name)
        row['record_diff'] = first_diff({k: o.get(k) for k in REC_KEYS}, {k: r.get(k) for k in REC_KEYS})
        row['action_diff'] = first_diff([{k: a.get(k) for k in ACT_KEYS} for a in o['action_trace']],
                                        [{k: a.get(k) for k in ACT_KEYS} for a in r['action_trace']], 'actions')
        acc = dict(discrete=None, float={})
        od = [dec_view(d) for d in o['decision_trace']]; nd = [dec_view(d) for d in r['decision_trace']]
        if len(od) != len(nd):
            acc['discrete'] = f'decision entries {len(od)} != {len(nd)}'
        else:
            for i, (x, y) in enumerate(zip(od, nd)):
                split_diff(x, y, f'decisions[{i}]', acc)
        row['decision_discrete_diff'] = acc['discrete']
        row['decision_float_max_abs_diff'] = acc['float']
        row['target_max_abs_diff'] = max([acc['float'].get(k, 0.0) for k in TARGET_KEYS])
        nav = [d for d in r['decision_trace'] if d.get('phase') == 'navigation']
        nav_o = [d for d in o['decision_trace'] if d.get('phase') == 'navigation']
        row['heads'] = heads(orun, run, ident, min(len(nav), len(nav_o)))
        row['trajectory_identical'] = bool(not row['record_diff'] and not row['action_diff'] and not row['decision_discrete_diff']
                                           and row['target_max_abs_diff'] <= TOL_TARGET and row['heads']['shape_mismatch'] == 0)
        row['numerics_bit_exact'] = bool(not acc['float'] or max(acc['float'].values()) == 0.0) and row['heads']['heads_bit_exact'] == row['heads']['heads_compared']
        row['old'] = dict(steps=o['steps'], decisions=len(nav_o), commit_requests=o.get('navigation_point_map_commit_requests'),
                          state_only=o.get('navigation_stream_state_advance_requests'), successful=o.get('navigation_successful_point_updates'),
                          runtime_s=o.get('runtime_seconds'), success=o.get('success'))
        row['new'] = dict(steps=r['steps'], decisions=len(nav), commit_requests=r.get('navigation_point_map_commit_requests'),
                          state_only=r.get('navigation_stream_state_advance_requests'), successful=r.get('navigation_successful_point_updates'),
                          runtime_s=r.get('runtime_seconds'), success=r.get('success'))
        res.append(row)
    out = dict(n=len(res), trajectory_identical=sum(r['trajectory_identical'] for r in res), numerics_bit_exact=sum(r['numerics_bit_exact'] for r in res),
               tol_target_m=TOL_TARGET, rows=res)
    print(json.dumps(out, indent=1))
    if '--json' in sys.argv:
        Path(sys.argv[sys.argv.index('--json') + 1]).write_text(json.dumps(out, indent=1))
    return 0 if res and out['trajectory_identical'] == len(res) else 1


if __name__ == '__main__':
    sys.exit(main())
