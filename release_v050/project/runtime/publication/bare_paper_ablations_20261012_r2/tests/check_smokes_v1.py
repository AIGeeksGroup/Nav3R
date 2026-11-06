"""Inspect the ablation smoke shards: completion, records, per-decision P1 audit (reasons / insertions / ws donors / controls)."""
import collections, glob, json, sys
from pathlib import Path

A = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/publication'.replace('workspace/publication', 'workspace/physbench_nav3r_objectnav_20260814/runtime/publication')) / 'bare_paper_ablations_20261012_r2'
for d in sorted(A.glob('runs/smoke_*')):
    comp = d / 'completion.json'; cj = json.loads(comp.read_text()) if comp.exists() else None
    recs = []
    for f in d.glob('rollout/records_*.jsonl'):
        for l in open(f):
            if l.strip() and l.endswith('\n'):
                r = json.loads(l)
                if r.get('status') == 'complete': recs.append(r)
    aud = [json.loads(l) for l in open(d / 'actual_execution_audit.jsonl')] if (d / 'actual_execution_audit.jsonl').exists() else []
    reasons = collections.Counter(a.get('p1_reason') for a in aud)
    ins = sum(bool(a.get('p1_proposal_inserted')) for a in aud)
    ws = [a.get('ws_donor') for a in aud if a.get('ws_donor')]
    print(f"{d.name:28s} done={cj is not None and cj.get('exit_code')} missing={cj and cj.get('missing_indices')} recs={len(recs)} "
          f"succ={[r['success_010m'] for r in recs]} steps={[r['steps'] for r in recs]} sched={[r.get('zplusm_navigation_update_schedule') for r in recs][:1]} "
          f"src={[r.get('point_source_mode') for r in recs][:1]} ctl={[a.get('p1_control') for a in aud][:1]}/{[a.get('point_control') for a in aud][:1]} audits={len(aud)} ins={ins} reasons={dict(reasons)}")
    if ws: print('      ws donors:', ws[:2])
    tail = (d / 'navigation.log').read_text(errors='replace')[-600:] if (d / 'navigation.log').exists() else ''
    if 'Traceback' in tail or 'Error' in tail.split('SSD Load Failure')[-1]:
        print('      LOG TAIL:', tail[-400:].replace('\n', ' | '))
