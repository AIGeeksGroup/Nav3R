"""Recover exact historical assets on the new research server only; no training."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import time
from huggingface_hub import HfApi, hf_hub_download

BASE = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/physbench_binary5_reproduction_20260912')
ASSETS = [
    dict(repo_id='AIGeeksGroup/Nav3R',repo_type='dataset',revision='8e07bbe128e4be22c613f76c039c582bd6391890',filename='data.tar.gz',bytes=36492507797,sha256='defd8a3b1f28c0eaee0d37412629a320d49be98cb61d64065e6252fb154874b6'),
    dict(repo_id='AIGeeksGroup/Nav3R',repo_type='model',revision='ca730370406b5c94f009fc3a09c0c0a91453540a',filename='nav3r/model_mvsplat_prior.safetensors',bytes=4764169920,sha256='112dd82a913d97201c130151513cf2a50bf82f43cde218b3a748c395aeaa471c'),
]

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(16<<20),b''):h.update(b)
    return h.hexdigest()

def write(name,obj):
    (BASE/name).write_text(json.dumps(obj,indent=2)+'\n')

def fetch(spec):
    api=HfApi()
    info=api.repo_info(spec['repo_id'],repo_type=spec['repo_type'],revision=spec['revision'],files_metadata=True)
    item=next(x for x in info.siblings if x.rfilename==spec['filename'])
    assert item.size==spec['bytes'] and item.lfs.sha256==spec['sha256']
    print(json.dumps({'phase':'download_start','file':spec['filename'],'bytes':spec['bytes']}),flush=True)
    dest=BASE/'downloads'/spec['repo_type']
    path=Path(hf_hub_download(**{k:spec[k] for k in ('repo_id','repo_type','revision','filename')},local_dir=dest))
    assert path.stat().st_size==spec['bytes'] and sha(path)==spec['sha256']
    out=dict(spec,local_path=str(path),sha256_verified=True)
    print(json.dumps({'phase':'download_verified','file':spec['filename']}),flush=True)
    return out

def main():
    BASE.mkdir(parents=True,exist_ok=True)
    if (BASE/'assets_ready.json').exists():raise FileExistsError('Already complete: do not repeat')
    if (BASE/'asset_prepare_running.json').exists():raise FileExistsError('Prior attempt: inspect before restarting')
    assert shutil.disk_usage(BASE).free>150_000_000_000
    write('asset_prepare_running.json',{'pid':os.getpid(),'started_unix':time.time(),'assets':ASSETS})
    start=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        verified=list(pool.map(fetch,ASSETS))
    write('download_receipt.json',{'status':'passed','assets':verified})
    arc=Path(verified[0]['local_path'])
    output=BASE/'original_archive_extracted'
    output.mkdir(exist_ok=False)
    counts={'files':0,'bytes':0}
    print(json.dumps({'phase':'extract_start'}),flush=True)
    # No extractall: reject traversal, links and devices; never overwrite files.
    with tarfile.open(arc,'r|gz') as tf:
        for member in tf:
            rel=PurePosixPath(member.name)
            if rel.is_absolute() or '..' in rel.parts:raise ValueError(member.name)
            dst=output.joinpath(*rel.parts)
            if not dst.resolve().is_relative_to(output.resolve()):raise ValueError(member.name)
            if member.isdir():
                dst.mkdir(parents=True,exist_ok=True)
                continue
            if not member.isfile():raise ValueError('Unexpected non-regular tar member: '+member.name)
            dst.parent.mkdir(parents=True,exist_ok=True)
            with tf.extractfile(member) as src,dst.open('xb') as target:
                shutil.copyfileobj(src,target,16<<20)
            assert dst.stat().st_size==member.size
            counts['files']+=1
            counts['bytes']+=member.size
            if counts['files']%5000==0:
                print(json.dumps({'phase':'extract_progress',**counts}),flush=True)
    write('assets_ready.json',{'status':'passed','elapsed_seconds':time.monotonic()-start,
          'assets':verified,'extraction':dict(root=str(output),**counts),
          'training_started':False,'historical_trained_binary_sha256':'a8150018a25bc572f50cfb7ba57d82b5cc8141746e679d1c7d48be36e57064ed',
          'initial_weight_is_not_historical_trained_baseline':True,
          'scope':'Exact compressed asset hashes and safe extraction; scene/frame audit is separate'})
    print(json.dumps({'phase':'assets_ready',**counts}),flush=True)

if __name__=='__main__':main()
