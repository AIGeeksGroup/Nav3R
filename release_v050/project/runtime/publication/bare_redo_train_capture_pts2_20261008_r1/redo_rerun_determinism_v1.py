"""PTS2 build (2026-10-08), READ-ONLY reference: how reproducible is the REDO capture itself?  The redo package ran two
identities twice with the SAME protocol (runs/smoke_cap_g4 = smoke before the full launch; production chunks later).
Same two-tier comparison as compare_old_identity_v1.py (trajectory exact; numerics = max |diff|), i.e. the run-to-run
floor of MTU3D's GPU numerics that any PTS2-vs-redo comparison must be read against.
Usage: redo_rerun_determinism_v1.py OUT.json"""
import glob, json, sys
from pathlib import Path

sys.dont_write_bytecode = True
P = Path(__file__).resolve().parent
OLD = P.parent / 'bare_redo_train_capture_20261007_r1'
sys.path.insert(0, str(P))
from compare_old_identity_v1 import REC_KEYS, ACT_KEYS, TARGET_KEYS, TOL_TARGET, first_diff, split_diff, dec_view, heads  # noqa: E402


def recs(run):
    out = {}
    for f in glob.glob(str(run / 'rollout/records_*.jsonl')):
        for l in open(f):
            if l.endswith('\n') and l.strip():
                r = json.loads(l)
                if r.get('status') == 'complete':
                    out[r['identity_sha256']] = r
    return out


def main():
    smoke = OLD / 'runs/smoke_cap_g4'
    prof = json.loads((P / 'analysis/old_capture_profile_v2.json').read_text())
    rows = []
    for ident, r1 in sorted(recs(smoke).items()):
        run = next(e['run'] for e in prof['episodes'] if e['id'] == ident)
        r2 = recs(OLD / 'runs' / run)[ident]
        row = dict(identity=ident[:16], smoke_run=smoke.name, prod_run=run,
                   record_diff=first_diff({k: r1.get(k) for k in REC_KEYS}, {k: r2.get(k) for k in REC_KEYS}),
                   action_diff=first_diff([{k: a.get(k) for k in ACT_KEYS} for a in r1['action_trace']], [{k: a.get(k) for k in ACT_KEYS} for a in r2['action_trace']], 'actions'))
        acc = dict(discrete=None, float={})
        d1 = [dec_view(d) for d in r1['decision_trace']]; d2 = [dec_view(d) for d in r2['decision_trace']]
        if len(d1) != len(d2):
            acc['discrete'] = f'decision entries {len(d1)} != {len(d2)}'
        else:
            for i, (x, y) in enumerate(zip(d1, d2)):
                split_diff(x, y, f'decisions[{i}]', acc)
        row['decision_discrete_diff'] = acc['discrete']; row['decision_float_max_abs_diff'] = acc['float']
        row['target_max_abs_diff'] = max([acc['float'].get(k, 0.0) for k in TARGET_KEYS])
        n = min(len([d for d in r1['decision_trace'] if d.get('phase') == 'navigation']), len([d for d in r2['decision_trace'] if d.get('phase') == 'navigation']))
        row['heads'] = heads(OLD / 'runs' / run, smoke, ident, n)
        row['trajectory_identical'] = bool(not row['record_diff'] and not row['action_diff'] and not row['decision_discrete_diff'] and row['target_max_abs_diff'] <= TOL_TARGET)
        rows.append(row)
    out = dict(rows=rows)
    print(json.dumps(out, indent=1))
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
