"""Exact framing support; every prediction remains available for rendering."""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.spatial import ConvexHull
ROOT=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,default=ROOT.parent/'data/candidates/cvZr5TUy5C5_scan2');a=ap.parse_args()
m=json.loads((a.data/'manifest.json').read_text());n=len(m['rows']);stages=[0,n//4,n-1]
chunks=[];hulls={};stats=[]
for i,r in enumerate(m['rows']):
 with np.load(a.data/r['file']) as d:chunks.append(d['points'])
 if i in stages:
  p=np.concatenate(chunks);h=ConvexHull(p);hulls[f'hull_{i}']=p[h.vertices]
  stats.append(dict(view=i+1,points=len(p),hull_vertices=len(h.vertices),bounds=[p.min(0).tolist(),p.max(0).tolist()]))
np.savez_compressed(ROOT/'framing_hulls.npz',**hulls)
(ROOT/'framing_stats.json').write_text(json.dumps(dict(data=str(a.data.resolve()),stages=stages,stats=stats),indent=2))
print(json.dumps(stats,indent=2))
