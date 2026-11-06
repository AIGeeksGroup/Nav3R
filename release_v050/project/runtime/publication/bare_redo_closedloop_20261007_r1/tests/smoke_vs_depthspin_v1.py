"""Descriptive regression check of the placeholder smoke: same arm, same episode, OLD components -> the new runner (BFIX a+b,
C0 hook, F4, provenance) should reproduce the depthspin re-run trajectory unless a BFIX / F4 event occurs.  Compares the action
sequence, decision steps, targets and outcome per (arm, identity).  Read-only on both packages.  Output: tests/smoke_vs_depthspin_v1.json"""
import glob, json
from pathlib import Path
P = Path(__file__).resolve().parents[1]; DS = P.parents[0] / 'bare_depthspin_rerun_20261006_r1'
OLD = {'E1': 'E1', 'head_q_dec': 'head_q_dec', 'p3mh': 'p3mh_M5t09'}


def recs(pattern):
    out = {}
    for f in glob.glob(pattern):
        arm = json.loads((Path(f).parents[1] / 'launch.json').read_text())['arm']
        for l in open(f):
            r = json.loads(l)
            if r.get('status') == 'complete': out[(arm, r['identity_sha256'])] = r
    return out


new = recs(str(P / 'runs/smoke_*/rollout/records_*.jsonl'))
ids = {k[1] for k in new}
old = {}
for f in glob.glob(str(DS / 'runs/*_chunk*/rollout/records_*.jsonl')):
    for l in open(f):
        if not any(i in l[:2000] for i in ids): continue
        r = json.loads(l)
        if r.get('status') == 'complete' and r['identity_sha256'] in ids:
            old[(json.loads((Path(f).parents[1] / 'launch.json').read_text())['arm'], r['identity_sha256'])] = r
res = {}
for (arm, i), r in sorted(new.items()):
    o = old.get((OLD[arm], i))
    if o is None: res[f'{arm}:{i[:12]}'] = 'no old record'; continue
    a_new = [(a.get('phase'), a.get('action')) for a in r['action_trace']]; a_old = [(a.get('phase'), a.get('action')) for a in o['action_trace']]
    d_new = [(d['step'], d['decision_reason'], d['is_object_target'], [round(x, 4) for x in d['target_world']]) for d in r['decision_trace'] if d.get('phase') == 'navigation']
    d_old = [(d['step'], d['decision_reason'], d['is_object_target'], [round(x, 4) for x in d['target_world']]) for d in o['decision_trace'] if d.get('phase') == 'navigation']
    first = next((k for k, (x, y) in enumerate(zip(a_new, a_old)) if x != y), None)
    res[f'{arm}:{i[:12]}'] = dict(actions_identical=a_new == a_old, first_action_diff=first, decisions_identical=d_new == d_old,
                                  steps=(len(a_old), len(a_new)), final_dtg=(o['final_dtg_m'], r['final_dtg_m']), stop=(o['stop_called'], r['stop_called']))
Path(P / 'tests/smoke_vs_depthspin_v1.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
