"""CPU test of the EVERY v1.1 relaxation (2026-10-19).  Read-only on every run dir; writes only OUT_JSON (new file).
  T1  validate_every_v1 and validate_every_v1_1 on the completed production runs (chunk0000/0004/0012/0016) and the smoke runs:
      v1.1 validated must be True everywhere; per episode v1.1 'validated_v1_rule' must equal the v1 verdict and every v1.1 gate
      must equal the corresponding v1 field (=> v1 behaviour otherwise unchanged); native diagnostics recorded.
  T2  every_natives_v1_1.diagnose (the read-out's every branch) on every decision of those runs: z = the re-capture inflow, hc = the
      original head cache; must never raise; counts of candidate-set / baseline-answer / tolerance differences.
Usage: python test_every_v1_1.py OUT_JSON"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parents[1]
PUB = H.parent
F = PUB / 'bare_und_fixed_abl_ext360_20261019_r1'
sys.path.insert(0, str(H)); sys.path.insert(0, str(F))
import validate_every_v1 as V1  # noqa: E402
import validate_every_v1_1 as V11  # noqa: E402
import every_natives_v1_1 as EN  # noqa: E402

RUNS = ['runs/und_every_chunk0000_g6', 'runs/und_every_chunk0004_g7', 'runs/und_every_chunk0012_g7', 'runs/und_every_chunk0016_g6',
        'smoke_runs/smoke_every_i19_g4', 'smoke_runs/smoke_every_i50_g6', 'smoke_runs/smoke_every_i90_g4', 'smoke_runs/smoke_every_i90b_g4']
GATES = ('actions_identical', 'decision_steps_identical', 'decision_count_identical', 'stop_identical', 'frame_keys_identical')


def main():
    out = Path(sys.argv[1]).resolve(); assert H in out.parents and not out.exists()
    res = dict(T1={}, T2={}); ok = True
    for rel in RUNS:
        run = H / rel; ids = sorted(V1.complete(run))
        a = V1.validate_every(run, ids); b = V11.validate_every(run, ids)
        cmp = {}
        for k in ids:
            e1, e2 = a['per_episode'][k], b['per_episode'][k]
            same_gates = all(e1.get(g) == e2.get(g) for g in GATES) and e1.get('requests_without_commit') == e2.get('requests_without_commit') and e1.get('schedule') == e2.get('schedule')
            same_diag = all(e1.get(g) == e2.get(g) for g in ('native_max_abs_diff', 'candidate_sets_identical', 'baseline_answer_identical', 'inflow_merges', 'original_inflow_merges'))
            cmp[k[:10]] = dict(v1=e1['validated'], v1_1=e2['validated'], v1_1_says_v1=e2.get('validated_v1_rule'), same_gates=same_gates, same_diagnostics=same_diag,
                               inflow_complete=e2.get('inflow_complete'), natives_within_v1_tol=e2.get('natives_within_v1_tolerance'),
                               candidate_sets_identical=e2.get('candidate_sets_identical'), baseline_answer_identical=e2.get('baseline_answer_identical'),
                               decisions_baseline_answer_differs=e2.get('decisions_baseline_answer_differs'), native_max_abs_diff=e2.get('native_max_abs_diff'))
            ok = ok and e2['validated'] and e2.get('validated_v1_rule') == e1['validated'] and same_gates and same_diag
        res['T1'][rel] = dict(v1_validated=a['validated'], v1_1_validated=b['validated'], native_diagnostics=b['native_diagnostics'], episodes=cmp)
        ok = ok and b['validated']
        # T2: read-out every-branch diagnostic on every decision with an inflow file
        rows = {}
        for row in V1.jsonl(run / 'rollout/paired_evaluation.jsonl'):
            rows[(row['pair']['episode_identity_sha256'], int(row['pair']['decision_index']))] = row['pair']
        orig = V1.original(set(ids)); c = dict(decisions=0, not_candidate_identical=0, baseline_answer_differs=0, outside_v1_tol=0, errors=0)
        for (k, dec), pn in sorted(rows.items()):
            if k not in ids or pn['inflow_path'] is None:
                continue
            try:
                with np.load(pn['inflow_path']) as z, np.load(orig[k]['pairs'][dec]['cache_path']) as hc:
                    d = EN.diagnose({kk: np.array(z[kk]) for kk in EN.KEYS}, {kk: np.array(hc[kk]) for kk in EN.KEYS})
                c['decisions'] += 1; c['not_candidate_identical'] += int(not d['candidate_set_identical'])
                c['baseline_answer_differs'] += int(d['baseline_answer_identical'] is False); c['outside_v1_tol'] += int(not d['within_v1_tolerance'])
            except Exception as err:  # noqa: BLE001
                c['errors'] += 1; c['last_error'] = repr(err)[:300]
        res['T2'][rel] = c; ok = ok and c['errors'] == 0
    res['passed'] = bool(ok)
    out.write_text(json.dumps(res, indent=1, default=str)); print(json.dumps(dict(passed=ok, T1={r: (v['v1_validated'], v['v1_1_validated'], v['native_diagnostics']) for r, v in res['T1'].items()}, T2=res['T2']), indent=1, default=str))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
