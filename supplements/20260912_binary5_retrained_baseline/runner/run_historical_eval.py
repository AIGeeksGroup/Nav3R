"""Replay every saved historical evaluator argument; refuse protocol drift."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

BASE=Path(__file__).resolve().parent
CODE=BASE/'frozen_code'
RUNTIME=BASE.parents[1]
PUB=BASE.parent/'nav3r_v030_supplement_20260911'

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--weights',required=True)
    ap.add_argument('--output-name',required=True)
    ap.add_argument('--gpu',type=int,choices=[4,5,6,7],required=True)
    a=ap.parse_args()
    out=BASE/a.output_name
    assert out.parent==BASE and not out.exists()
    weights=Path(a.weights).resolve()
    assert weights.is_file()
    out.mkdir()
    os.environ['CUDA_VISIBLE_DEVICES']=str(a.gpu)
    os.environ['PYTHONPATH']=':'.join(map(str,[CODE,CODE/'stream3r',CODE/'mvsplat',BASE/'training_dependency_overlay_r1',PUB/'reconstruction_dependency_overlay_r2_20260912']))
    saved=json.loads((BASE/'historical_eval_config.json').read_text())
    overrides={'data_root':str(BASE/'training_data/processed_hm3d'),'weights':str(weights),
               'output_dir':str(out),'device':'cuda:0','scene_list_file':str(BASE/'hm3d_nav3r_v1_test.txt'),
               'mvsplat_ckpt':str(RUNTIME/'mvsplat/checkpoints/re10k.ckpt'),
               'mvsplat_encoder_cfg':str(CODE/'mvsplat/config/model/encoder/costvolume_re10k.yaml')}
    args={**saved,**overrides}
    cmd=[sys.executable,'-u',str(CODE/'nav3r/eval/in_domain.py')]
    # False flags below are BooleanOptionalAction; other diagnostics are store_true.
    optional_bools={'local_hint_fusion','mvsplat_adaptive_depth','uncertainty_aware_hint_gate'}
    for k,v in args.items():
        if k=='geometry_camera_mode' or v is None:continue
        if isinstance(v,bool):
            if v:cmd+=['--'+k]
            elif k in optional_bools:cmd+=['--no-'+k]
        elif isinstance(v,list):cmd+=['--'+k]+list(map(str,v))
        else:cmd+=['--'+k,str(v)]
    receipt={'argv':cmd,'gpu':a.gpu,'allowed_changes':overrides,
             'historical_protocol_unchanged':True,'test_used_for_tuning':False,
             'source_eval_sha256':hashlib.sha256((CODE/'nav3r/eval/in_domain.py').read_bytes()).hexdigest()}
    (out/'evaluation_preregistration.json').write_text(json.dumps(receipt,indent=2)+'\n')
    started=time.monotonic()
    with (out/'evaluator.log').open('x') as log:
        p=subprocess.run(cmd,cwd=CODE,stdout=log,stderr=subprocess.STDOUT)
    receipt.update(exit_code=p.returncode,elapsed_seconds=time.monotonic()-started)
    if p.returncode==0:
        actual=json.loads((out/'HM3D/run_config.json').read_text())
        mismatches={k:[v,actual.get(k)] for k,v in saved.items() if k not in overrides and actual.get(k)!=v}
        receipt['protocol_mismatches']=mismatches
        metrics=json.loads((out/'HM3D/metrics.json').read_text())
        expected=[s.strip() for s in (BASE/'hm3d_nav3r_v1_test.txt').read_text().splitlines() if s.strip() and not s.startswith('#')]
        receipt['scene_order_exact']=[r['scene_id'] for r in metrics['scenes']]==expected
        receipt['all_scenes_eight_views']=all(r['num_views']==8 for r in metrics['scenes'])
        receipt['passed']=not mismatches and receipt['scene_order_exact'] and receipt['all_scenes_eight_views']
    else:receipt['passed']=False
    (out/'evaluation_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))
    assert receipt['passed']

if __name__=='__main__':main()
