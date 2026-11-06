"""PTS2 build (2026-10-08): READ-ONLY profile of the existing REDO train capture (bare_redo_train_capture_20261007_r1).
Per complete record: frames per phase, ZPlusM requests / commits / gate outcomes by phase (initial scan, decision spin,
navigation turn, navigation forward), runtime; per chunk: wall time.  Used to (i) predict how many extra merges the
every_observation schedule produces and how many of them the existing quality gate would accept (the old capture already
ran the reconstruction + gate on every turn / spin frame as a state-only advance), (ii) pick smoke episodes, (iii) estimate
cost.  v2: a frame is attributed to the action that PRODUCED it (previous trace entry; v1 used the action taken
after it).  Usage: old_capture_profile_v2.py OUT.json"""
import collections, glob, json, sys
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parent
OLD = P.parent / 'bare_redo_train_capture_20261007_r1'


def phase_of(a, prev):
    """frame of trace entry a was produced by the action of prev (None for the first entry)"""
    if a.get('phase') == 'initial_scan':
        return 'initial_scan'
    if prev is None or prev.get('phase') == 'initial_scan':
        return 'after_initial_scan'
    if prev.get('phase') == 'decision_spin':
        return 'by_spin_turn'
    act = prev.get('action')
    if act == 'MOVE_FORWARD':
        return 'by_forward'
    if act in ('TURN_LEFT', 'TURN_RIGHT'):
        return 'by_nav_turn'
    return 'by_other_' + str(act)


def main():
    out = dict(records=0, by_phase=collections.defaultdict(collections.Counter), episodes=[], chunks=[],
               err_stats=collections.defaultdict(list))
    sel = json.loads((OLD / 'selection_train600.json').read_text())['episodes']
    idx_of = {e['identity_sha256']: i for i, e in enumerate(sel)}
    for run in sorted(glob.glob(str(OLD / 'runs/cap_train_chunk*'))):
        run = Path(run)
        try:
            lj = json.loads((run / 'launch.json').read_text()); cj = json.loads((run / 'completion.json').read_text())
            out['chunks'].append(dict(run=run.name, gpu=lj['gpu'], n=len(lj['indices']), wall_s=cj['finished'] - lj['started'], exit=cj.get('exit_code')))
        except Exception as e:  # noqa
            out['chunks'].append(dict(run=run.name, error=repr(e)[:200]))
        for f in sorted(glob.glob(str(run / 'rollout/records_*.jsonl'))):
            for l in open(f):
                if not l.endswith('\n') or not l.strip():
                    continue
                r = json.loads(l)
                if r.get('status') != 'complete':
                    continue
                out['records'] += 1
                c = collections.Counter()
                for ai, a in enumerate(r['action_trace']):
                    ph = phase_of(a, r['action_trace'][ai - 1] if ai else None)
                    if a.get('phase') == 'decision_spin':
                        c['spin_view_entries:frames'] += 1
                    c[ph + ':frames'] += 1
                    u = a.get('scan_update') if ph == 'initial_scan' else a.get('navigation_point_update')
                    sch = a.get('navigation_point_update_schedule') or {}
                    if u is None:
                        c[ph + ':no_request'] += 1
                        if ph != 'initial_scan':
                            c[ph + ':no_request:' + str(sch.get('reason'))] += 1
                        continue
                    z = u.get('zplusm_runtime') or {}
                    commit = bool(u.get('point_map_commit_requested', True))
                    c[ph + ':requested'] += 1
                    if z.get('zplusm_update_skipped_reason') == 'strict_duplicate_static_sensor_pose':
                        c[ph + ':dup_pose'] += 1
                        continue
                    if z.get('zplusm_update_skipped_reason') == 'insufficient_valid_rgbd_depth_for_metric_update':
                        c[ph + ':insufficient_depth'] += 1
                        continue
                    if commit:
                        c[ph + ':commit_req'] += 1
                        acc = z.get('zplusm_update_accepted')
                        c[ph + (':commit_accepted' if acc is True else ':commit_rejected' if acc is False else ':commit_other')] += 1
                    else:
                        acc = z.get('zplusm_stream_state_advance_accepted')
                        c[ph + (':state_only_gate_pass' if acc is True else ':state_only_gate_fail' if acc is False else ':state_only_other')] += 1
                    if (commit and z.get('zplusm_update_accepted') is True) or ((not commit) and z.get('zplusm_stream_state_advance_accepted') is True):
                        m, p9 = z.get('metric_depth_error_median_m'), z.get('metric_depth_error_p90_m')
                        if m is not None and len(out['err_stats'][ph + ':median']) < 200000:
                            out['err_stats'][ph + ':median'].append(float(m)); out['err_stats'][ph + ':p90'].append(float(p9))
                    else:
                        rr = str(z.get('zplusm_update_rejected_reason'))[:60]
                        c[ph + ':reject_reason:' + rr] += 1
                for k, v in c.items():
                    out['by_phase'][k.split(':')[0]][':'.join(k.split(':')[1:])] += v
                nav = [d for d in r['decision_trace'] if d.get('phase') == 'navigation']
                out['episodes'].append(dict(index=idx_of.get(r['identity_sha256']), id=r['identity_sha256'], run=run.name, steps=r['steps'],
                                            decisions=len(nav), runtime_s=r.get('runtime_seconds'), success=r.get('success'),
                                            final_dtg=r.get('final_dtg_m'), category=r.get('object_category'), scene=r.get('scene_id'),
                                            spin=c['spin_view_entries:frames'], nav_turn=c['by_nav_turn:frames'], nav_forward=c['by_forward:frames'],
                                            commits=sum(v for k, v in c.items() if k.endswith(':commit_accepted')),
                                            state_pass=sum(v for k, v in c.items() if k.endswith(':state_only_gate_pass'))))
    es = {}
    for k, v in out['err_stats'].items():
        a = np.asarray(v)
        es[k] = dict(n=int(len(a)), p50=float(np.median(a)), p90=float(np.percentile(a, 90)), max=float(a.max()))
    out['err_stats'] = es
    out['by_phase'] = {k: dict(v) for k, v in out['by_phase'].items()}
    eps = out['episodes']
    tot = collections.Counter()
    for e in eps:
        for k in ('steps', 'decisions', 'spin', 'nav_turn', 'nav_forward', 'commits', 'state_pass'):
            tot[k] += e[k]
    out['totals'] = dict(tot)
    rt = np.asarray([e['runtime_s'] for e in eps if e['runtime_s']])
    out['runtime_s'] = dict(n=int(len(rt)), mean=float(rt.mean()), p50=float(np.median(rt)), p90=float(np.percentile(rt, 90)), sum_h=float(rt.sum() / 3600))
    w = np.asarray([c['wall_s'] for c in out['chunks'] if 'wall_s' in c])
    out['chunk_wall_s'] = dict(n=int(len(w)), mean=float(w.mean()), p50=float(np.median(w)), sum_h=float(w.sum() / 3600))
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ('episodes', 'chunks')}, indent=1))


if __name__ == '__main__':
    main()
