"""Per-decision P1 persistence trace of the e1p1 smoke records (read-only) -> tests/persist_trace_e1p1_v1.json"""
import glob, json
from pathlib import Path
P = Path(__file__).resolve().parents[1]; out = {}
for f in glob.glob(str(P / 'runs/smoke_e1p1_*/rollout/records_*.jsonl')):
    for l in open(f):
        r = json.loads(l)
        if r.get('status') != 'complete': continue
        rows = []
        for k, d in enumerate(r['decision_trace']):
            pa = (d.get('details') or {}).get('p1_audit') or {}
            rows.append(dict(k=k, step=d['step'], reason=pa.get('reason'), best_q=None if pa.get('best_q') is None else round(pa['best_q'], 3),
                             p_raw=None if pa.get('p_raw_best') is None else round(pa['p_raw_best'], 3), streak=pa.get('persist_streak'), inserted=pa.get('winner') is not None,
                             target_is_object=d.get('is_object_target')))
        out[r['identity_sha256'][:12]] = dict(index_success=(r['stop_called'] and r['final_dtg_m'] < 0.1), steps=r['steps'], decisions=rows)
(P / 'tests/persist_trace_e1p1_v1.json').write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(k, 'success', v['index_success'], 'steps', v['steps'])
    for x in v['decisions']: print('  ', x)
