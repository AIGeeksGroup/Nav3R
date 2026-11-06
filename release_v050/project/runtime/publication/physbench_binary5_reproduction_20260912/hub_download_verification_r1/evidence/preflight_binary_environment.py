"""CPU dependency preflight; copy frozen code into a new isolated staging tree."""
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import argparse
BASE=Path(__file__).resolve().parent
PUB=BASE.parent/'nav3r_v030_supplement_20260911'
SOURCE=PUB/'independent_audit_20260912/supplements/20260911_v030_cpl/components/reconstruction_frozen_release'
CODE=BASE/'frozen_code'
OVERLAY=PUB/'reconstruction_dependency_overlay_r2_20260912'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-name',default='environment_preflight.json')
    parser.add_argument('--training-overlay',type=Path)
    args=parser.parse_args()
    out=BASE/args.output_name
    if out.exists():raise FileExistsError(out)
    if not CODE.exists():shutil.copytree(SOURCE,CODE,symlinks=True)
    # Training entry rootutils needs a sentinel; publication excludes dotfiles.
    marker_added=not (CODE/'.project-root').exists()
    if marker_added:(CODE/'.project-root').touch(exist_ok=False)
    paths=[CODE,CODE/'stream3r',CODE/'mvsplat']
    if args.training_overlay:paths.append(args.training_overlay)
    paths.append(OVERLAY)
    for p in reversed(paths):sys.path.insert(0,str(p))
    os.environ['WANDB_MODE']='disabled'
    os.chdir(CODE)
    checks=[]
    for name in ['lightning','hydra','rootutils','pl_bolts','stream3r.train',
                 'stream3r.models.multiview_dust3r_module','stream3r.data.multiview_dust3r_datamodule',
                 'stream3r.dust3r.datasets_cut3r.hm3d','src.model.encoder.encoder_costvolume']:
        try:
            mod=importlib.import_module(name)
            checks.append({'module':name,'passed':True,'origin':str(getattr(mod,'__file__',None))})
        except Exception as exc:checks.append({'module':name,'passed':False,'error':repr(exc)})
    versions={}
    for x in ['torch','torchvision','lightning','pytorch-lightning','lightning-bolts','numpy','omegaconf','hydra-core','timm','safetensors']:
        try:versions[x]=importlib.metadata.version(x)
        except importlib.metadata.PackageNotFoundError:versions[x]=None
    files=['stream3r/train.py','stream3r/models/multiview_dust3r_module.py','stream3r/models/stream3r.py',
           'stream3r/data/multiview_dust3r_datamodule.py','stream3r/dust3r/datasets_cut3r/hm3d.py']
    hashes={}
    for f in files:
        h=hashlib.sha256((CODE/f).read_bytes()).hexdigest()
        assert h==hashlib.sha256((SOURCE/f).read_bytes()).hexdigest()
        hashes[f]=h
    result={'passed':all(x['passed'] for x in checks),'checks':checks,'versions':versions,
            'python':sys.executable,'copied_frozen_source':str(SOURCE),'code':str(CODE),
            'source_hashes':hashes,'added_empty_rootutils_marker_only':marker_added,
            'gpu_used':False,'training_started':False}
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    return 0 if result['passed'] else 1

if __name__=='__main__':raise SystemExit(main())
