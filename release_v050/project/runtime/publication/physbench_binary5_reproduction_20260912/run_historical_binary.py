"""Use the saved phase1 config directly; do not inherit later six-channel defaults."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

BASE=Path(__file__).resolve().parent
CODE=BASE/'frozen_code'
PUB=BASE.parent/'nav3r_v030_supplement_20260911'
RUNTIME=BASE.parents[1]
PATHS=[BASE,CODE,CODE/'stream3r',CODE/'mvsplat',BASE/'training_dependency_overlay_r1',PUB/'reconstruction_dependency_overlay_r2_20260912']
for p in reversed(PATHS):sys.path.insert(0,str(p))
os.environ['PYTHONPATH']=':'.join(map(str,PATHS))
os.environ['WANDB_MODE']='disabled'
os.chdir(CODE)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(16<<20),b''):h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage',choices=['smoke','formal'],required=True)
    ap.add_argument('--output-name',required=True)
    ap.add_argument('--gpu',choices=[4,5,6,7],type=int,required=True)
    ap.add_argument('--smoke-proof',default='smoke_r2')
    a=ap.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=str(a.gpu)
    from omegaconf import OmegaConf,open_dict
    from stream3r.train import train
    out=BASE/a.output_name
    assert out.parent==BASE and not out.exists()
    assert json.loads((BASE/'environment_preflight_r3.json').read_text())['passed']
    audit=json.loads((BASE/'historical_data_audit.json').read_text())
    assert audit['status']=='passed' and audit['total_images']==10267
    cfg=OmegaConf.load(BASE/'config.yaml')
    assert sha(BASE/'config.yaml')=='fc952c0585b8509be858131af47d812af5d82c3ef57a984bb2f6f8fe886940bb'
    assert cfg.seed==42 and cfg.model.net.in_chans==5
    assert cfg.trainer.limit_train_batches==100 and cfg.trainer.accumulate_grad_batches==1
    assert cfg.data.data_module.batch_size_per_device==1 and cfg.data.num_views==8
    assert 'scene_list_file' not in cfg.data.data_module.train_datasets[0]
    weights=BASE/'downloads/model/nav3r/model_mvsplat_prior.safetensors'
    mvs=RUNTIME/'mvsplat/checkpoints/re10k.ckpt'
    assert sha(weights)=='112dd82a913d97201c130151513cf2a50bf82f43cde218b3a748c395aeaa471c'
    assert sha(mvs)=='83d0d9eaa753fa4a1f925288dc1f90b8c3297fad0ab0f6ed1f11a1c5946da25a'
    steps=2 if a.stage=='smoke' else 100
    if a.stage=='formal':
        assert Path(a.smoke_proof).name==a.smoke_proof
        smoke=json.loads((BASE/a.smoke_proof/'training_integrity_audit.json').read_text())
        assert smoke['passed']
    out.mkdir()
    with open_dict(cfg):
        cfg.data.data_root=str(BASE/'training_data')
        cfg.model.pretrained=str(weights)
        cfg.model.nav3r_mvsplat_ckpt=str(mvs)
        cfg.model.nav3r_mvsplat_encoder_cfg=str(CODE/'mvsplat/config/model/encoder/costvolume_re10k.yaml')
        cfg.paths.root_dir=str(CODE)
        cfg.paths.output_dir=str(out)
        cfg.paths.work_dir=str(CODE)
        cfg.paths.run_folder_name=a.output_name
        cfg.callbacks.reproduction_audit={'_target_':'binary_repro_hooks.AuditCallback','output':str(out),'expected_steps':steps}
        if a.stage=='smoke':
            cfg.trainer.limit_train_batches=2
            cfg.callbacks.model_checkpoint=None
            cfg.trainer.enable_checkpointing=False
    OmegaConf.resolve(cfg)
    OmegaConf.save(cfg,out/'effective_config.yaml')
    pre={'stage':a.stage,'gpu':a.gpu,'historical_config_sha256':sha(BASE/'config.yaml'),
         'effective_config_sha256':sha(out/'effective_config.yaml'),'steps':steps,
         'protocol':'Saved phase1 57-train-scene binary5 adapter-only seed42; no validation, no test-based selection',
         'allowed_changes':['absolute asset/output paths','read-only audit callback','H100/runtime instead of historical L40S/runtime'],
         'smoke_only_changes':['two batches','no checkpoint saving'] if a.stage=='smoke' else [],
         'historical_state_sha256_not_promised':True,'training_test_sets_disjoint':True,
         'code_sha256':{str(p.relative_to(CODE)):sha(p) for p in [CODE/'stream3r/train.py',CODE/'stream3r/models/stream3r.py',CODE/'stream3r/models/multiview_dust3r_module.py']}}
    (out/'preregistration.json').write_text(json.dumps(pre,indent=2)+'\n')
    start=time.monotonic()
    try:
        metrics,objects=train(cfg)
        result={'exit_code':0,'elapsed_seconds':time.monotonic()-start,'global_step':objects['trainer'].global_step,
                'metrics':{k:float(v.detach().cpu()) if hasattr(v,'detach') else v for k,v in metrics.items()}}
    except Exception as exc:
        (out/'process_receipt.json').write_text(json.dumps({'exit_code':1,'elapsed_seconds':time.monotonic()-start,'error':repr(exc)},indent=2)+'\n')
        raise
    (out/'process_receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
