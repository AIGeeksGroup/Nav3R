"""Selection diagnostic only: coverage of sensor-observed surfaces, not whole-room completeness.

Simulator depth is only a read-only reference here and is never used as display geometry.
The reference uses every eighth depth pixel and 2 cm reference voxels; predictions are not decimated.
"""
from pathlib import Path
import argparse,json,math
import numpy as np
from scipy.spatial import cKDTree
HERE=Path(__file__).resolve().parent
def check(name,dense,obs):
    m=json.loads((dense/'manifest.json').read_text());poses=np.load(obs/'camera_poses.npz')['poses']
    chunks=[];reference=[];counts=[]
    for row in m['rows']:
        i=row['index']
        with np.load(dense/row['file']) as d:chunks.append(d['points']);counts.append(len(d['points']))
        with np.load(obs/'observations'/f'depth_{i:03d}.npz') as d:depth=d['depth']
        h,w=depth.shape;y,x=np.mgrid[0:h:8,0:w:8];z=depth[y,x]
        ok=np.isfinite(z)&(z>=.5)&(z<5);z=z[ok];f=w*.5/math.tan(math.radians(42)*.5)
        p=np.stack([(x[ok]-(w-1)*.5)*z/f,-(y[ok]-(h-1)*.5)*z/f,-z],axis=1)
        reference.append((p@poses[i,:3,:3].T+poses[i,:3,3]).astype(np.float32))
    points=np.concatenate(chunks);ref=np.concatenate(reference)
    # Only the evaluation reference is voxel-balanced. Rendering uses all predictions.
    _,indices=np.unique(np.floor(ref/.02).astype(np.int32),axis=0,return_index=True);ref=ref[indices]
    tree=cKDTree(points);distance,_=tree.query(ref,k=1,workers=4)
    return dict(scene=name,observations=len(poses),accepted=sum(r['accepted'] for r in m['rows']),
        predicted_point_observations=len(points),reference_observed_surface_samples=len(ref),
        reference_pixel_stride=8,reference_voxel_m=.02,reference_range_m=[.5,5],
        observed_surface_recall_5cm=float((distance<=.05).mean()),observed_surface_recall_10cm=float((distance<=.1).mean()),
        median_reference_to_prediction_m=float(np.median(distance)),p90_reference_to_prediction_m=float(np.percentile(distance,90)),
        prediction_decimation=False,reference_is_not_display_geometry=True,
        limitation='Qualitative selection diagnostic restricted to observed depth surfaces, not full scene-mesh completeness or benchmark evaluation.')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--scene',required=True);a=ap.parse_args()
    if a.scene=='previous_bedroom':dense=HERE.parent/'dense_v03/data';obs=HERE.parent/'data'
    else:dense=obs=HERE/'data/candidates'/a.scene
    result=check(a.scene,dense,obs);out=HERE/'coverage';out.mkdir(exist_ok=True)
    (out/(a.scene+'.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
