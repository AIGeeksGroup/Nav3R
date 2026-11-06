"""A10 negative controls (build-readout 2026-10-08): r5_aligned_readout_v1_2.check_prev must pass on every real add-on prev row
and fire on tampered copies.  CPU.  Usage: test_r5_v1_2_negctl.py <add-on dir> <runs glob> <out json>"""
import copy, glob, json, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import und_readout_common_v1_2 as U  # noqa: E402
import r4_prev_decision_v1_2 as RP  # noqa: E402
import r5_aligned_readout_v1_2 as R5  # noqa: E402

comp = U.load_components(Path(__file__).resolve().parents[1] / 'components.json')
epsP, prevP, checksP, _ = RP.load_prev(sys.argv[1])
sel, _ = U.load_selection(); idx = U.route_index(sorted(glob.glob(sys.argv[2])), sel)
res = dict(rows=0, untouched_fail=0, fired=dict(inflow_sha=0, logits_sha=0, p_raw=0, inflow_presence=0), tampered=dict(inflow_sha=0, logits_sha=0, p_raw=0, inflow_presence=0))
for (ident, d, pol), row in prevP.items():
    if ident not in idx:
        continue
    e = idx[ident]; res['rows'] += 1
    res['untouched_fail'] += int(bool(R5.check_prev(e, d, row, comp['p1'])))
    if not row['inflow']:
        continue
    cases = dict(inflow_sha=('inflow_sha256', '0' * 64), logits_sha=('inflow_logits_sha256', '1' * 64), inflow_presence=('inflow', False))
    if row.get('has_cloud') and row.get('proposals'):
        cases['p_raw'] = ('p_raw_best', row['p_raw_best'] + 1e-12)
    for name, (k, v) in cases.items():
        t = copy.deepcopy(row); t[k] = v; res['tampered'][name] += 1
        res['fired'][name] += int(any(f.startswith('A10') for f in R5.check_prev(e, d, t, comp['p1'])))
res['ok'] = res['rows'] > 0 and res['untouched_fail'] == 0 and all(res['fired'][k] == res['tampered'][k] for k in res['fired']) and res['tampered']['p_raw'] > 0
Path(sys.argv[3]).write_text(json.dumps(res, indent=1))
print(json.dumps(res))
sys.exit(0 if res['ok'] else 1)
