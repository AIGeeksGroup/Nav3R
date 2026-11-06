"""Read-only availability audit before metric revision; no model, replay, or scoring."""
from pathlib import Path
import json,numpy as np
H=Path(__file__).resolve().parent
rows=[json.loads(x) for x in (H/'summary_r1/all_state_scores.jsonl').read_text().splitlines() if json.loads(x)['last_natural_decision']]
cats=set();missing=set();targetcats={}
for row in rows:
    o=json.loads((H.parent/'bare_understanding_iou_e1p1_20261009_r1/gt_boxes_glb_v3'/(row['scene']+'.json')).read_text())['objects']
    for name in ('native','deployed'):
        for k,n in row['metrics']['0.1'][name]['counts'].items():
            if int(k)>0 and k in o:cats.add(o[k]['category'])
            elif int(k)>0:missing.add((row['scene'],k))
    for i in row['observed_instances']:
        targetcats.setdefault(row['category'],set()).add(o[str(i)]['category'])
p=next((H/'E1/runs').glob('*/understanding/active_decisions.jsonl'));m=json.loads(p.read_text().splitlines()[0])
with np.load(m['points_path']) as z:keys=list(z.files)
print(json.dumps(dict(rows=len(rows),categories=sorted(cats),missing=sorted(missing),task_to_observed_semantic={k:sorted(v) for k,v in targetcats.items()},point_npz_keys=keys),ensure_ascii=False,indent=2))
