"""PTS2 capture validity checks v1_1 (read-only; PREREG_PTS2_CAPTURE_V1_1_ZH.md) = pts2_capture_validate_v1.py + far-filter
checks (every accepted update: band far_filter.rule == config rule, kept + dropped == candidates, kept == band far n, and
kept == consistent when the filter is on) and pooled kept / dropped counts; config package_config_v1_1.json.
--- v1 ---
PTS2 capture validity checks (read-only; PREREG_PTS2_CAPTURE_ZH.md).
= every check of bare_redo_train_capture_20261007_r1/redo_capture_validate_v1.py (depthspin spin structure, protocol
fields C0 / BFIX a+b / component shas / depth_range, BFIX-a / BFIX-b / C0 recompute, one head cache + one teacher row per
decision, navmesh + depth audits) + the PTS2 checks:
  record   nav3r_protocol.pts2 == expected; zplusm_navigation_update_schedule == every_observation;
           navigation_stream_state_advance_requests == 0 (no state-only advance left: every requested update commits);
           every accepted update carries pts2_merge_band without error, mask_superset, mask_equal_deployed iff max == 5;
           per PRODUCING action (initial scan turn / spin turn / in-place nav turn / forward / other): frames, accepted
           commits, gate rejections, duplicate-pose skips; merges per decision interval; spin frames merged > 0.
  inflow   every inflow_<id>_<dec>.npz has its inflowtx sidecar and check_tx_against_inflow passes; update_scan_index is
           present; per episode the multiset of merged scan indices over all inflow files == the accepted-commit scan
           indices of the record up to the last dumped decision step (exact join of map inflow and trajectory); every
           inflow file's scan indices lie in (previous dumped decision step, this decision step].
  depth    (--deep N inflow files per run, default 3) camera depth of merged points (update_poses) histogram; with
           merge_max_depth_m > 5 there are merged points beyond 5 m.
Usage: pts2_capture_validate_v1.py [run_glob] [--json out] [--deep N]"""
import collections, glob, json, sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parents[0] / 'bare_depthspin_rerun_20261006_r1'))
from depthspin_validate_v1 import check_record  # noqa: E402  (same spin checks as the depthspin re-run / redo capture)
sys.path.insert(0, str(P))
import pts2_support  # noqa: E402

CFG = json.loads((P / 'package_config_v1_1.json').read_text())
PTS2 = CFG['pts2']
MAXD = float(PTS2['merge_max_depth_m'])
FAILED = {'repeated_collision', 'no_progress', 'alternating_turns', 'waypoint_action_budget', 'greedy_geodesic_follower_failure'}
EDGES = np.asarray(pts2_support.HIST_EDGES_M)


def producing(at, i):
    a = at[i]
    if a.get('phase') == 'initial_scan':
        return 'initial_scan'
    prev = at[i - 1] if i else None
    if prev is None or prev.get('phase') == 'initial_scan':
        return 'after_initial_scan'
    if prev.get('phase') == 'decision_spin':
        return 'spin_turn'
    act = prev.get('action')
    return 'forward' if act == 'MOVE_FORWARD' else 'nav_turn' if act in ('TURN_LEFT', 'TURN_RIGHT') else 'other'


def update_of(a):
    return a.get('scan_update') if a.get('phase') == 'initial_scan' else a.get('navigation_point_update')


def redo_checks(r, e, heads, teach, ident, out):
    prot = r.get('nav3r_protocol') or {}
    if prot.get('confirm_rule') != {'name': 'C0'} or prot.get('bfix') != 'a+b': e.append('protocol confirm/bfix fields')
    if not r.get('nav3r_component_sha256'): e.append('component shas missing')
    if r.get('depth_range_m') != [0.01, 1000.0]: e.append('depth_range_m not [0.01, 1000]')
    nav = [d for d in r['decision_trace'] if d.get('phase') == 'navigation']
    out['decisions'] += len(nav)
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
    return nav


def pts2_record_checks(r, e, out):
    prot = (r.get('nav3r_protocol') or {}).get('pts2') or {}
    if prot.get('schedule') != PTS2['schedule'] or float(prot.get('zplusm_merge_max_depth_m', -1)) != MAXD or prot.get('occupancy_mapper_max_depth_m') != 5.0:
        e.append(f'nav3r_protocol.pts2 {prot}')
    if r.get('zplusm_navigation_update_schedule') != PTS2['schedule']: e.append('record schedule')
    if int(r.get('navigation_stream_state_advance_requests', -1)) != 0: e.append('state-only advances present')
    at = r['action_trace']
    commits = []  # (scan_index, step) of accepted commits
    c = collections.Counter()
    for i, a in enumerate(at):
        ph = producing(at, i)
        c[ph + ':frames'] += 1
        u = update_of(a)
        if u is None:
            c[ph + ':no_request'] += 1
            continue
        z = u.get('zplusm_runtime') or {}
        if not bool(u.get('point_map_commit_requested', True)):
            e.append(f'step {a.get("step")}: update requested without commit'); break
        sk = z.get('zplusm_update_skipped_reason')
        if sk == 'strict_duplicate_static_sensor_pose':
            c[ph + ':dup_pose'] += 1; continue
        if sk == 'insufficient_valid_rgbd_depth_for_metric_update':
            c[ph + ':insufficient_depth'] += 1; continue
        acc = z.get('zplusm_update_accepted')
        if acc is True:
            c[ph + ':merged'] += 1
            commits.append((int(u['scan_index']), int(a['step']), ph))
            b = z.get('pts2_merge_band') or {}
            if b.get('error') or b.get('schema') != pts2_support.BAND_SCHEMA:
                e.append(f'step {a["step"]}: pts2_merge_band {str(b)[:120]}'); break
            if not b.get('mask_superset') or bool(b.get('mask_equal_deployed')) != (MAXD == 5.0 or b['far']['n'] == 0):
                e.append(f'step {a["step"]}: merge mask flags {b.get("mask_superset")} {b.get("mask_equal_deployed")}'); break
            ff = b.get('far_filter') or {}
            if ff.get('rule') != PTS2.get('far_filter', 'off') or ff['n_far_kept'] + ff['n_far_dropped'] != ff['n_far_candidates'] or ff['n_far_kept'] != b['far']['n'] \
                    or (ff['rule'] != 'off' and ff['n_far_kept'] != ff['n_far_consistent']):
                e.append(f'step {a["step"]}: far filter {ff}'); break
            for k_ in ('n_far_candidates', 'n_far_consistent', 'n_far_kept', 'n_far_dropped'):
                out['far_filter'][k_] += ff[k_]
            out['far_filter']['updates'] += 1
            out['band']['near_n'] += b['near']['n']; out['band']['far_n'] += b['far']['n']
            for k in ('near', 'far', 'far_5_7', 'far_7_max'):
                if k not in b:
                    continue  # smoke-1 records (band schema without the sub-bands / fractions)
                if b[k]['err_p50'] is not None and len(out['band_err'][ph + ':' + k]) < 200000:
                    out['band_err'][ph + ':' + k].append((b[k]['err_p50'], b[k]['err_p90'], b[k]['rel_p50'], b[k]['n']))
                if 'frac_abs_le_0p10' in b[k] and b[k]['n']:
                    acc_ = out['band_acc'][k]
                    acc_['n'] += b[k]['n']
                    for f_ in ('frac_abs_le_0p10', 'frac_abs_le_0p25', 'frac_rel_le_0p05', 'frac_rel_le_0p10'):
                        acc_[f_] += b[k][f_] * b[k]['n']
            out['band']['hist'] = [x + y for x, y in zip(out['band']['hist'], b['sensor_depth_hist'])]
            m, p9 = z.get('metric_depth_error_median_m'), z.get('metric_depth_error_p90_m')
            if m is not None and len(out['gate_err'][ph]) < 200000:
                out['gate_err'][ph].append((m, p9))
        elif acc is False:
            c[ph + ':rejected'] += 1
            c[ph + ':reject:' + str(z.get('zplusm_update_rejected_reason'))[:48]] += 1
        else:
            c[ph + ':other'] += 1
    for k, v in c.items():
        out['by_producer'][k] += v
    return commits


def inflow_checks(run, ident, nav, commits, e, out):
    files = sorted(glob.glob(str(run / f'clouds/inflow_{ident}_*.npz')))
    out['inflow_files'] += len(files)
    dumped = [(int(d['step']), Path(d['details']['global_cloud_capture_path']).name) for d in nav
              if (d.get('details') or {}).get('global_cloud_capture_path')]
    if sorted(n for _, n in dumped) != sorted(Path(f).name for f in files):
        e.append(f'inflow files {len(files)} != dumped decisions {len(dumped)}'); return
    seen = []
    prev_step = -1
    per_dec = []
    for step, name in dumped:
        f = run / 'clouds' / name
        tx = run / 'clouds' / name.replace('inflow_', 'inflowtx_', 1)
        if not tx.exists():
            e.append(f'missing sidecar {tx.name}'); return
        try:
            s = pts2_support.check_tx_against_inflow(f, tx)
        except AssertionError as err:
            e.append(f'tx check {name}: {err}'); return
        out['tx']['transactions'] += s['transactions']; out['tx']['rolled_back'] += s['rolled_back']; out['tx']['rolled_back_merges'] += s['rolled_back_merges']
        with np.load(f) as z:
            if 'update_scan_index' not in z.files:
                e.append(f'{name}: no update_scan_index'); return
            si = [int(x) for x in z['update_scan_index']]
        if any(not (prev_step < x <= step) for x in si):
            e.append(f'{name}: scan indices outside ({prev_step}, {step}]'); return
        seen += si; per_dec.append(len(si)); prev_step = step
    last = dumped[-1][0] if dumped else -1
    want = sorted(si_ for si_, st, _ in commits if si_ <= last)
    if sorted(seen) != want:
        e.append(f'inflow scan indices ({len(seen)}) != accepted commits up to step {last} ({len(want)})')
    out['merges_per_dumped_decision'] += per_dec


def deep_depth(run, n, out):
    for f in sorted(glob.glob(str(run / 'clouds/inflow_*.npz')))[:n]:
        with np.load(f) as z:
            cnt = z['update_counts']; poses = z['update_poses']; pts = z['points']
        off = np.concatenate([[0], np.cumsum(cnt)])
        for k in range(len(cnt)):
            if not np.isfinite(poses[k]).all():
                continue
            d = pts2_support.camera_depth(pts[off[k]:off[k + 1]], poses[k])
            h, _ = np.histogram(d, bins=EDGES)
            out['deep_hist'] = [x + int(y) for x, y in zip(out['deep_hist'], h)]
            out['deep_max_depth'] = max(out['deep_max_depth'], float(d.max()) if len(d) else 0.0)
        out['deep_checked'] += 1


def summarize(out):
    def q(v, j):
        a = np.asarray([x[j] for x in v if x[j] is not None], dtype=np.float64)
        return None if not len(a) else dict(n=int(len(a)), p50=float(np.median(a)), p90=float(np.percentile(a, 90)))
    out['band_err'] = {k: dict(err_p50=q(v, 0), err_p90=q(v, 1), rel_p50=q(v, 2)) for k, v in out['band_err'].items()}
    out['gate_err'] = {k: dict(median=q(v, 0), p90=q(v, 1)) for k, v in out['gate_err'].items()}
    m = np.asarray(out['merges_per_dumped_decision'] or [0])
    out['merges_per_dumped_decision'] = dict(n=int(len(m)), mean=float(m.mean()), p50=float(np.median(m)), max=int(m.max()))
    out['by_producer'] = dict(sorted(out['by_producer'].items()))
    out['band']['far_fraction'] = out['band']['far_n'] / max(1, out['band']['far_n'] + out['band']['near_n'])
    out['band_acc'] = {k: dict(n=int(v['n']), **{f: v[f] / max(v['n'], 1) for f in ('frac_abs_le_0p10', 'frac_abs_le_0p25', 'frac_rel_le_0p05', 'frac_rel_le_0p10')}) for k, v in out['band_acc'].items()}


def main():
    pat = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else 'runs/*'
    deep = int(sys.argv[sys.argv.index('--deep') + 1]) if '--deep' in sys.argv else 3
    exp = json.loads((P / 'expected_fp_train600.json').read_text())
    out = dict(records=0, errors=[], decisions=0, head_files=0, teacher_rows=0, inflow_files=0, deep_checked=0, teacher_object_rows=0,
               spin=collections.Counter(), navmesh_rows=0, depth_rows=0, by_producer=collections.Counter(), merges_per_dumped_decision=[],
               tx=collections.Counter(), band=dict(near_n=0, far_n=0, hist=[0] * (len(EDGES) - 1)), band_err=collections.defaultdict(list),
               gate_err=collections.defaultdict(list), deep_hist=[0] * (len(EDGES) - 1), deep_max_depth=0.0, hist_edges_m=list(EDGES),
               band_acc=collections.defaultdict(collections.Counter), far_filter=collections.Counter())
    for run in sorted(glob.glob(str(P / pat))):
        if Path(run).name.startswith('smoke_') and pat == 'runs/*':
            continue  # smoke dirs duplicate production identities
        run = Path(run)
        teach = collections.defaultdict(list)
        tf = run / 'teacher_labels.jsonl'
        if tf.exists():
            for l in tf.open():
                if l.endswith('\n'):
                    t = json.loads(l); teach[t['episode_identity_sha256']].append(t); out['teacher_rows'] += 1
                    out['teacher_object_rows'] += int(str((t.get('teacher') or {}).get('target_kind', '')).startswith('object'))
        heads = {Path(f).name for f in glob.glob(str(run / 'clouds/head_*.npz'))}; out['head_files'] += len(heads)
        for f in sorted(glob.glob(str(run / 'rollout/records_*.jsonl'))):
            for l in open(f):
                if not l.endswith('\n') or not l.strip(): continue
                r = json.loads(l)
                if r.get('status') != 'complete': continue
                out['records'] += 1; ident = r['identity_sha256']; e, s = check_record(r)
                for k in ('decisions', 'spins', 'spin_actions'): out['spin'][k] += s[k]
                nav = redo_checks(r, e, heads, teach, ident, out)
                commits = pts2_record_checks(r, e, out)
                inflow_checks(run, ident, nav, commits, e, out)
                if e: out['errors'].append(dict(run=run.name, id=ident[:12], errors=e[:4]))
        for h in sorted(heads)[:deep]:
            z = np.load(run / 'clouds' / h)
            n = len(z['query_locs_mtu3d'])
            ok = z['qfeat'].shape == (n, 768) and z['qfeat'].dtype == np.float16 and len(z['real_obj_mask']) == n and len(z['baseline_ground_logits']) == n
            if not ok: out['errors'].append(dict(run=run.name, head=h, errors=[f"shape qfeat {z['qfeat'].shape} locs {n}"]))
        deep_depth(run, deep, out)
        for l in (run / 'navfix_navmesh_audit.jsonl').open() if (run / 'navfix_navmesh_audit.jsonl').exists() else []:
            x = json.loads(l); out['navmesh_rows'] += 1
            if x['sha'] != exp[x['scene']]['sha'] or x['n_vert'] != exp[x['scene']]['n_vert']: out['errors'].append(dict(run=run.name, errors=[f"navmesh fp {x['scene']}"]))
        for l in (run / 'depthspin_depth_audit.jsonl').open() if (run / 'depthspin_depth_audit.jsonl').exists() else []:
            x = json.loads(l); out['depth_rows'] += 1
            if x['depth_near'] is None or x['depth_near'] > 0.0101 or x['depth_far'] < 999: out['errors'].append(dict(run=run.name, errors=['depth planes']))
    summarize(out)
    out['spin'] = dict(out['spin']); out['tx'] = dict(out['tx'])
    out['far_filter'] = dict(out['far_filter'], rule=PTS2.get('far_filter', 'off'),
                             kept_fraction=out['far_filter']['n_far_kept'] / max(1, out['far_filter']['n_far_candidates']))
    spin_merged = out['by_producer'].get('spin_turn:merged', 0)
    far_ok = MAXD <= 5.0 or (out['band']['far_n'] > 0 and (out['deep_checked'] == 0 or sum(out['deep_hist'][5:]) > 0))
    out['checks'] = dict(spin_frames_merged=spin_merged > 0, nav_turn_frames_merged=out['by_producer'].get('nav_turn:merged', 0) > 0, far_points_present=far_ok)
    out['ok'] = bool(out['records'] and not out['errors'] and out['head_files'] >= out['decisions'] and all(out['checks'].values()))
    print(json.dumps({k: (v[:20] if k == 'errors' else v) for k, v in out.items()}, indent=1))
    if '--json' in sys.argv: Path(sys.argv[sys.argv.index('--json') + 1]).write_text(json.dumps(out, indent=1))
    return 0 if out['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
