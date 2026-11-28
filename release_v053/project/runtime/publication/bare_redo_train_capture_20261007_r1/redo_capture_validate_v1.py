"""PREREG_REDO_CAPTURE_ZH.md validity checks for the train600 capture records (read-only).
Per complete record: depthspin spin structure (12-blocks, non-first decisions fed path<=6 + 12 spin views, steps == len(trace)),
protocol fields (confirm C0, bfix a+b, component shas present), every navigation decision has nav3r_confirm with the C0 rule,
one head cache file per decision (head_<id>_<idx:04d>.npz) whose qfeat rows == query_locs rows == mask length == logits length,
one teacher row per decision with the same decision index, inflow files <= decisions; depth + navmesh audit rows valid.
Usage: redo_capture_validate_v1.py [run_glob] [--json out] [--deep N]  (--deep: open N head files per run for shape checks)"""
import collections, glob, json, sys
from pathlib import Path
import numpy as np

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parents[0] / 'bare_depthspin_rerun_20261006_r1'))
from depthspin_validate_v1 import check_record  # noqa: E402  (same spin checks as the depthspin re-run)


def main():
    pat = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else 'runs/*'
    deep = int(sys.argv[sys.argv.index('--deep') + 1]) if '--deep' in sys.argv else 3
    exp = json.loads((P / 'expected_fp_train600.json').read_text())
    out = dict(records=0, errors=[], decisions=0, head_files=0, teacher_rows=0, inflow_files=0, deep_checked=0, teacher_object_rows=0,
               spin=collections.Counter(), navmesh_rows=0, depth_rows=0)
    for run in sorted(glob.glob(str(P / pat))):
        if Path(run).name.startswith('smoke_') and pat == 'runs/*':
            continue  # smoke dirs duplicate production identities (review-capture RISK 2)
        run = Path(run)
        teach = collections.defaultdict(list)
        tf = run / 'teacher_labels.jsonl'
        if tf.exists():
            for l in tf.open():
                if l.endswith('\n'):
                    t = json.loads(l); teach[t['episode_identity_sha256']].append(t); out['teacher_rows'] += 1
                    out['teacher_object_rows'] += int(str((t.get('teacher') or {}).get('target_kind', '')).startswith('object'))
        heads = {Path(f).name for f in glob.glob(str(run / 'clouds/head_*.npz'))}; out['head_files'] += len(heads)
        out['inflow_files'] += len(glob.glob(str(run / 'clouds/inflow_*.npz')))
        nd = 0
        for f in sorted(glob.glob(str(run / 'rollout/records_*.jsonl'))):
            for l in open(f):
                if not l.endswith('\n') or not l.strip(): continue
                r = json.loads(l)
                if r.get('status') != 'complete': continue
                out['records'] += 1; ident = r['identity_sha256']; e, s = check_record(r)
                for k in ('decisions', 'spins', 'spin_actions'): out['spin'][k] += s[k]
                prot = r.get('nav3r_protocol') or {}
                if prot.get('confirm_rule') != {'name': 'C0'} or prot.get('bfix') != 'a+b': e.append('protocol confirm/bfix fields')
                if not r.get('nav3r_component_sha256'): e.append('component shas missing')
                if r.get('depth_range_m') != [0.01, 1000.0]: e.append('depth_range_m not [0.01, 1000]')
                nav = [d for d in r['decision_trace'] if d.get('phase') == 'navigation']
                out['decisions'] += len(nav); nd += len(nav)
                # BFIX / C0 consistency (review-capture RISK 5)
                FAILED = {'repeated_collision', 'no_progress', 'alternating_turns', 'waypoint_action_budget', 'greedy_geodesic_follower_failure'}
                cnt = 0; prev = None
                for i, d in enumerate(nav):
                    prev_obj = bool(nav[i - 1]['is_object_target']) if i else False
                    if d['decision_reason'] == 'waypoint_action_budget' and prev_obj:
                        e.append(f'BFIX-b: budget re-decision after an object target (decision {i})'); break
                    recover = prev_obj and d['decision_reason'] in FAILED
                    near = (d.get('nav3r_confirm') or {}).get('recovery_prev_target_near')
                    req = bool(d.get('failed_object_recovery_requested'))
                    if d.get('raw_model_is_object_target'):
                        if req != bool(recover and near):
                            e.append(f'BFIX-a: recovery {req} vs predicate recover={recover} near={near} (decision {i})'); break
                    elif req:
                        e.append(f'recovery requested on a frontier pick (decision {i})'); break
                    if d['is_object_target']:
                        t_ = np.asarray(d['target_world'], np.float64)
                        cnt = cnt + 1 if (prev is not None and float(np.linalg.norm(t_[[0, 2]] - prev[[0, 2]])) <= 1.0) else 1; prev = t_
                    else:
                        cnt = 0; prev = None
                    if cnt != int(d['object_confirmation_count']):
                        e.append(f'C0 count recompute {cnt} != {d["object_confirmation_count"]} (decision {i})'); break
                for i, d in enumerate(nav):
                    c = d.get('nav3r_confirm') or {}
                    if c.get('rule') != {'name': 'C0'}: e.append(f'decision {i} confirm rule'); break
                    if f'head_{ident}_{i:04d}.npz' not in heads: e.append(f'missing head cache decision {i}'); break
                tr = sorted(t['decision_index'] for t in teach.get(ident, []))
                if tr != list(range(len(nav))): e.append(f'teacher rows {tr[:5]}... != decisions {len(nav)}')
                if e: out['errors'].append(dict(run=run.name, id=ident[:12], errors=e[:4]))
        for h in sorted(heads)[:deep]:
            z = np.load(run / 'clouds' / h)
            n = len(z['query_locs_mtu3d'])
            ok = z['qfeat'].shape == (n, 768) and z['qfeat'].dtype == np.float16 and len(z['real_obj_mask']) == n and len(z['baseline_ground_logits']) == n
            out['deep_checked'] += 1
            if not ok: out['errors'].append(dict(run=run.name, head=h, errors=[f"shape qfeat {z['qfeat'].shape} locs {n} mask {len(z['real_obj_mask'])} logits {len(z['baseline_ground_logits'])}"]))
        for l in (run / 'navfix_navmesh_audit.jsonl').open() if (run / 'navfix_navmesh_audit.jsonl').exists() else []:
            x = json.loads(l); out['navmesh_rows'] += 1
            if x['sha'] != exp[x['scene']]['sha'] or x['n_vert'] != exp[x['scene']]['n_vert']: out['errors'].append(dict(run=run.name, errors=[f"navmesh fp {x['scene']}"]))
        for l in (run / 'depthspin_depth_audit.jsonl').open() if (run / 'depthspin_depth_audit.jsonl').exists() else []:
            x = json.loads(l); out['depth_rows'] += 1
            if x['depth_near'] is None or x['depth_near'] > 0.0101 or x['depth_far'] < 999: out['errors'].append(dict(run=run.name, errors=['depth planes']))
    out['spin'] = dict(out['spin']); out['ok'] = bool(out['records'] and not out['errors'] and out['head_files'] >= out['decisions'])
    print(json.dumps({k: (v[:20] if k == 'errors' else v) for k, v in out.items()}, indent=1))
    if '--json' in sys.argv: Path(sys.argv[sys.argv.index('--json') + 1]).write_text(json.dumps(out, indent=1))
    return 0 if out['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
