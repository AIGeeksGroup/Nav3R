"""Verify actual observed training batches, not just declared split configuration."""
import json
import math
from pathlib import Path
import statistics

base=Path(__file__).resolve().parent
data=json.loads((base/'historical_data_audit.json').read_text())
train={r['scene'] for r in data['per_scene']['scans_train']}
test={r['scene'] for r in data['per_scene']['scans_test']}
rows=[json.loads(line) for line in (base/'formal_r1/training_trace.jsonl').read_text().splitlines()]
assert [r['step'] for r in rows]==list(range(1,101))
seen=[]
for row in rows:
    assert len(row['labels'])==8 and len(row['shapes'])==8
    labels=[item[0] for item in row['labels']]
    scenes=[label.rsplit('_',1)[0] for label in labels]
    assert all(s in train and s not in test for s in scenes),scenes
    assert math.isfinite(row['loss']) and math.isfinite(row['grad_norm']) and row['grad_norm']>0
    assert all(shape[:2]==[1,3] for shape in row['shapes'])
    seen.extend(scenes)
out={'passed':True,'optimizer_updates':len(rows),'observed_view_samples':len(seen),
     'eligible_train_scenes':len(train),'observed_unique_train_scenes':len(set(seen)),
     'observed_scenes':sorted(set(seen)),'test_scene_overlap':sorted(set(seen)&test),
     'loss_mean':statistics.mean(r['loss'] for r in rows),'loss_min':min(r['loss'] for r in rows),
     'loss_max':max(r['loss'] for r in rows),'first_loss':rows[0]['loss'],'last_loss':rows[-1]['loss'],
     'note':'Different minibatches have different scene difficulty; first/last loss is not a fixed-sample performance comparison.'}
dest=base/'formal_r1/training_data_exposure_audit.json'
assert not dest.exists()
dest.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
