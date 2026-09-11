"""Framing-only convex hulls; render still uses every original point."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial import ConvexHull
ROOT=Path(__file__).resolve().parent
rows=json.loads((ROOT/'data/manifest.json').read_text())['rows']
chunks=[];result={};stats=[]
for i,row in enumerate(rows):
    with np.load(ROOT/'data'/row['file']) as d:chunks.append(d['points'])
    if i in [0,7,39]:
        p=np.concatenate(chunks)
        hull=ConvexHull(p)
        result[f'hull_{i}']=p[hull.vertices]
        stats.append(dict(view=i+1,points=len(p),bounds=[p.min(0).tolist(),p.max(0).tolist()],hull_vertices=len(hull.vertices)))
np.savez_compressed(ROOT/'framing_hulls.npz',**result)
(ROOT/'density_stats.json').write_text(json.dumps(stats,indent=2))
print(json.dumps(stats,indent=2))
