"""Verify all historical HM3D frame triplets and preserve the original scene split."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from PIL import Image

BASE=Path(__file__).resolve().parent
ROOT=BASE/'original_archive_extracted/data/processed_hm3d'

def check_scene(path):
    with np.load(path/'new_scene_metadata.npz',allow_pickle=True) as meta:
        names=[str(x) for x in meta['images']]
    assert len(names)==len(set(names)),path
    missing=[]
    for name in names:
        for rel in [f'color/{name}.jpg',f'depth/{name}.png',f'cam/{name}.npz']:
            f=path/rel
            if not f.is_file() or f.stat().st_size==0:missing.append(rel)
    if missing:raise ValueError({'scene':path.name,'missing':missing[:10],'total':len(missing)})
    invalid=[]
    for name in names:
        with np.load(path/'cam'/f'{name}.npz') as cam:
            k,p=cam['intrinsics'],cam['pose']
            if k.shape!=(3,3) or p.shape!=(4,4) or not np.isfinite(k).all() or not np.isfinite(p).all():invalid.append(name)
    assert not invalid,(path.name,invalid)
    samples=[]
    for name in [names[0],names[-1]]:
        with Image.open(path/'color'/f'{name}.jpg') as rgb,Image.open(path/'depth'/f'{name}.png') as dep:
            assert rgb.size==dep.size
            depth=np.asarray(dep)
            assert depth.ndim==2 and np.issubdtype(depth.dtype,np.integer)
            samples.append({'frame':name,'width':rgb.width,'height':rgb.height,'depth_dtype':str(depth.dtype)})
    return {'scene':path.name,'frames':len(names),'frame_order_sha256':hashlib.sha256('\n'.join(names).encode()).hexdigest(),'sample_shapes':samples}

def main():
    out=BASE/'historical_data_audit.json'
    if out.exists():raise FileExistsError(out)
    assert json.loads((BASE/'assets_ready.json').read_text())['status']=='passed'
    manifest=json.loads((BASE/'hm3d_nav3r_v1.json').read_text())
    paths={s:sorted(p for p in (ROOT/s).iterdir() if p.is_dir() and p.name.startswith('hm3d')) for s in ['scans_train','scans_test']}
    assert len(paths['scans_train'])==57 and len(paths['scans_test'])==6
    assert {p.name for p in paths['scans_train']}==set(manifest['frame_counts'])
    assert not ({p.name for p in paths['scans_train']}&{p.name for p in paths['scans_test']})
    result={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for split,ps in paths.items():result[split]=list(pool.map(check_scene,ps))
    for row in result['scans_train']:assert row['frames']==manifest['frame_counts'][row['scene']],row
    total=sum(r['frames'] for rows in result.values() for r in rows)
    assert total==10267,total
    # Derived loader caches go to a new directory, never into the original archive tree.
    work=BASE/'training_data/processed_hm3d'
    work.mkdir(parents=True,exist_ok=False)
    for split in paths:(work/split).symlink_to(ROOT/split,target_is_directory=True)
    copied=[]
    for p in ROOT.glob('*.pkl'):
        shutil.copy2(p,work/p.name)
        copied.append(p.name)
    rec={'status':'passed','source_dataset_revision':'8e07bbe128e4be22c613f76c039c582bd6391890',
         'source_archive_sha256':'defd8a3b1f28c0eaee0d37412629a320d49be98cb61d64065e6252fb154874b6',
         'root':str(ROOT),'training_work_root':str(work),
         'scene_counts':{k:len(v) for k,v in result.items()},'total_images':total,
         'cam_npz_files':len(list(ROOT.rglob('*.npz'))),'per_scene':result,
         'original_loader_caches_copied':copied,
         'historical_binary_training_scene_count':57,'later_confidence_training_scene_count':51,
         'later_validation_scene_count':6,'no_new_trajectories_generated':True,
         'scope':'All referenced frame files exist; all K/pose finite; first/last image/depth headers per scene checked; archive SHA matches historical report'}
    out.write_text(json.dumps(rec,indent=2)+'\n')
    print(json.dumps({k:v for k,v in rec.items() if k!='per_scene'},indent=2))

if __name__=='__main__':main()
