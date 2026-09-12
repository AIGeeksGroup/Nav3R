"""Check lazy MVSplat imports and Open3D/NumPy ABI before loading checkpoints.

Run with the exact PYTHONPATH intended for the frozen evaluator. No GPU use,
no model download and no external experiment-tracking session.
"""
import argparse
import importlib
import importlib.metadata
import json
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    checks = []
    for name in ['skvideo.io', 'wandb', 'src.model.encoder',
                 'src.model.encoder.encoder_costvolume', 'nav3r.eval.in_domain']:
        try:
            importlib.import_module(name)
            checks.append({'module':name, 'passed':True})
        except Exception as e:
            checks.append({'module':name, 'passed':False, 'error':repr(e)})
    import numpy as np
    import open3d as o3d
    points = np.array([[0.,0.,0.],[1.,1.,1.]])
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    checks.append({'module':'open3d_numpy_roundtrip',
                   'passed':bool(np.array_equal(np.asarray(cloud.points), points))})
    result = {'passed':all(x['passed'] for x in checks), 'checks':checks,
              'versions':{name:importlib.metadata.version(name) for name in
                          ['numpy','torch','open3d','scikit-video','wandb','scipy']}}
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    raise SystemExit(0 if result['passed'] else 1)

if __name__ == '__main__': main()
