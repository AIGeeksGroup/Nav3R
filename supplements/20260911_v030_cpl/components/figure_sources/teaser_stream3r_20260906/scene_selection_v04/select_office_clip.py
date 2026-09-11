"""Freeze a causal qualitative prefix, not a point-level filter."""
from pathlib import Path
import json,shutil
import numpy as np
HERE=Path(__file__).resolve().parent;SRC=HERE/'data/candidates/cvZr5TUy5C5_scan2';OUT=HERE/'data/candidates/cvZr5TUy5C5_clip12'
N=12
OUT.mkdir(exist_ok=False)
for d in ['observations','dense']:(OUT/d).mkdir()
manifest=json.loads((SRC/'manifest.json').read_text());obs=json.loads((SRC/'observations.json').read_text())
for i in range(N):
 for relative in [f'dense/view_{i:03d}.npz',f'observations/rgb_{i:03d}.png',f'observations/depth_{i:03d}.npz']:shutil.copy2(SRC/relative,OUT/relative)
with np.load(SRC/'camera_poses.npz') as p:np.savez_compressed(OUT/'camera_poses.npz',poses=p['poses'][:N])
manifest.update(sequence='cvZr5TUy5C5_clip12',observations=N,rows=manifest['rows'][:N],
 source_full_sequence=str(SRC),source_full_sequence_observations=46,
 qualitative_prefix_selection='First 12 retained camera-sweep observations; selected for scene coherence and legible office-corner coverage. No points removed within any selected observation; no future observations used.')
obs.update(sequence='cvZr5TUy5C5_clip12',rendered_views=N,rows=obs['rows'][:N],source_full_sequence_observations=46,
 source_full_sequence=str(SRC),prefix_views=N,
 selection=manifest['qualitative_prefix_selection']+' Original full-sweep input-quality selection and all excluded views remain documented in the source sequence.')
for n,payload in [('manifest.json',manifest),('observations.json',obs)]:
 (OUT/n).write_text(json.dumps(payload,indent=2))
for n in ['source_before.json','source_after.json','inference_source_before.json','inference_source_after.json']:shutil.copy2(SRC/n,OUT/n)
(OUT/'completion.json').write_text(json.dumps(dict(completed=True,observations=N,accepted=sum(r['accepted'] for r in manifest['rows']),dense_points=manifest['rows'][-1]['dense_cumulative_points']),indent=2))
print(OUT)
