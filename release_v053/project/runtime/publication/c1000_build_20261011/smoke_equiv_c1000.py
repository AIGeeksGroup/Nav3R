"""c1000 smoke equivalence: new-package smoke records vs the OLD package records of the same identities (read-only)."""
import glob, json, sys
from pathlib import Path

PUB = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication')
PAIRS = (('E1', PUB / 'bare_redo_closedloop_c1000_E1_20261011_r1', PUB / 'bare_redo_closedloop_20261007_r1'),
         ('e1p1', PUB / 'bare_redo_closedloop_c1000_e1p1_20261011_r1', PUB / 'bare_redo_closedloop_e1p1_20261008_r1'))


def recs(files):
    out = {}
    for f in files:
        for l in open(f):
            if l.endswith('\n') and l.strip():
                r = json.loads(l)
                if r.get('status') == 'complete':
                    out.setdefault(r['identity_sha256'], r)
    return out


res = {}
for arm, new, old in PAIRS:
    n = recs(glob.glob(str(new / 'runs/smoke_*/rollout/records_*.jsonl')))
    o = recs(glob.glob(str(old / f'runs/{arm}_chunk*/rollout/records_*.jsonl')))
    rows = []
    for i, r in n.items():
        x = o[i]
        act_n = [a.get('action') if isinstance(a, dict) else a for a in r['action_trace']]
        act_o = [a.get('action') if isinstance(a, dict) else a for a in x['action_trace']]
        rows.append(dict(identity=i[:12], success_new=r['success_010m'], success_old=x['success_010m'], steps_new=r['steps'], steps_old=x['steps'],
                         dtg_new=round(r['final_dtg_m'], 4), dtg_old=round(x['final_dtg_m'], 4), decisions_new=r['decision_count'], decisions_old=x['decision_count'],
                         actions_identical=act_n == act_o,
                         targets_identical=[d.get('target_world') for d in r['decision_trace']] == [d.get('target_world') for d in x['decision_trace']],
                         component_map_same_except_runner={k: v for k, v in (r.get('nav3r_component_sha256') or {}).items() if 'run_redo' not in k} ==
                                                          {k: v for k, v in (x.get('nav3r_component_sha256') or {}).items() if 'run_redo' not in k}))
    res[arm] = rows
print(json.dumps(res, indent=1))
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
