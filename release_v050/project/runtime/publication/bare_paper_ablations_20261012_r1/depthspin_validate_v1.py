"""PREREG_DEPTHSPIN_RERUN_ZH.md validity checks on the records of this package (read-only).
Spin: every non-first decision has nav3r_decision_input with spin_views 12, path_views_fed <= 6 and
decision_input_views == path_views_fed + 12, and is immediately preceded (in action_trace) by exactly 12 decision_spin
TURN_LEFT actions with zero displacement; spin actions occur only in complete blocks of 12 (except a budget-truncated last
block).  Depth: every depthspin_depth_audit row has near <= 0.0101 / far >= 999; pooled over rows there are frames with
max depth > 5 m and frames with min positive depth < 0.5 m.  Usage: depthspin_validate_v1.py [run_glob] [--json out]"""
import glob, json, sys
from pathlib import Path

P = Path(__file__).resolve().parent


def check_record(r):
    errs = []
    at = r['action_trace']; dt = r['decision_trace']
    if r.get('steps') != len(at): errs.append('steps != len(action_trace)')
    if len(at) > 500: errs.append('more than 500 actions')
    if sum(1 for a in at if a.get('phase') == 'initial_scan') != 12: errs.append('initial scan != 12')
    # contiguous spin blocks
    blocks = []; cur = 0
    for a in at:
        if a.get('phase') == 'decision_spin':
            cur += 1
            if a.get('action') != 'TURN_LEFT' or abs(float(a.get('displacement_m', 0.0))) > 1e-4: errs.append('spin action not a zero-displacement TURN_LEFT')
        elif cur:
            blocks.append(cur); cur = 0
    truncated = cur
    if any(b != 12 for b in blocks): errs.append(f'spin block sizes {sorted(set(blocks))}')
    nav_dec = [d for d in dt if d.get('phase') == 'navigation']
    later = nav_dec[1:]
    for d in later:
        m = d.get('nav3r_decision_input')
        if not m: errs.append(f"decision {d.get('step')} without spin input"); continue
        if m['spin_views'] != 12 or m['path_views_fed'] > 6 or m['decision_input_views'] != m['path_views_fed'] + 12 or d['observation_window_views'] != m['decision_input_views']:
            errs.append(f"decision {d.get('step')} bad input {m['spin_views']},{m['path_views_fed']},{m['decision_input_views']}")
        exp_fed = min(6, m['path_views_available']) if m['path_views_available'] <= 6 else len(list(range(0, m['path_views_available'], m['path_views_available'] // 6))[:6])
        if m['path_views_fed'] != exp_fed: errs.append('path subsample count mismatch')
    if nav_dec and nav_dec[0].get('nav3r_decision_input') is not None: errs.append('first decision has spin input')
    if len(blocks) != len(later): errs.append(f'spin blocks {len(blocks)} != later decisions {len(later)}')
    # each later decision step must directly follow a spin block: the action at decision step-1 is the 12th spin action
    steps_spin_end = {at[i]['step'] for i in range(len(at)) if at[i].get('phase') == 'decision_spin' and (i + 1 == len(at) or at[i + 1].get('phase') != 'decision_spin')}
    for d in later:
        if int(d['step']) - 1 not in steps_spin_end: errs.append(f"decision {d['step']} not preceded by a completed spin")
    prot = r.get('nav3r_protocol') or {}
    if prot.get('schema') != 'nav3r-depthspin-protocol/v1' or prot.get('spins_completed') != len(later) or prot.get('spin_actions') != sum(blocks) + truncated:
        errs.append('protocol summary mismatch')
    return errs, dict(decisions=len(nav_dec), spins=len(blocks), spin_actions=sum(blocks) + truncated, truncated_spin=truncated)


def main():
    pat = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else 'runs/*'
    recs = 0; bad = []; agg = dict(decisions=0, spins=0, spin_actions=0, truncated_spin_eps=0)
    for f in sorted(glob.glob(str(P / pat / 'rollout/records_*.jsonl'))):
        for l in open(f):
            if not l.endswith('\n') or not l.strip(): continue
            r = json.loads(l)
            if r.get('status') != 'complete': continue
            recs += 1; e, s = check_record(r)
            for k in ('decisions', 'spins', 'spin_actions'): agg[k] += s[k]
            agg['truncated_spin_eps'] += int(s['truncated_spin'] > 0)
            if e: bad.append(dict(file=f, identity=r['identity_sha256'][:12], errors=e[:5]))
    rows = [json.loads(l) for f in glob.glob(str(P / pat / 'depthspin_depth_audit.jsonl')) for l in open(f) if l.endswith('\n')]
    d = dict(rows=len(rows), planes_ok=all(x['depth_near'] is not None and x['depth_near'] <= 0.0101 and x['depth_far'] >= 999 for x in rows),
             frames=sum(x['frames'] for x in rows), frames_gt5=sum(x['frames_gt5'] for x in rows), frames_lt05=sum(x['frames_lt05'] for x in rows),
             frames_hole_gt50=sum(x['frames_hole_gt50'] for x in rows), max_depth=max([x['max_depth'] for x in rows] or [0]),
             min_pos_depth=min([x['min_pos_depth'] for x in rows if x['min_pos_depth'] is not None] or [None]) if rows else None,
             near_far_seen=sorted({(x['depth_near'], x['depth_far']) for x in rows}, key=str)[:3])
    out = dict(records=recs, records_with_errors=len(bad), errors=bad[:20], spin=agg, depth=d,
               ok=bool(recs and not bad and d['rows'] and d['planes_ok'] and d['frames_gt5'] > 0 and d['frames_lt05'] > 0))
    print(json.dumps(out, indent=1))
    if '--json' in sys.argv: Path(sys.argv[sys.argv.index('--json') + 1]).write_text(json.dumps(out, indent=1))
    return 0 if out['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
