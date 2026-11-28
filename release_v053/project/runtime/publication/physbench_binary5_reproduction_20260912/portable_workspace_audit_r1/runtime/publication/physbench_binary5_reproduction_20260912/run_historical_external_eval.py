"""Replay the 27 fixed external sequences without any new model selection."""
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
    manifest=BASE/'nav3r_external_blind_v1.json'
    assert hashlib.sha256(manifest.read_bytes()).hexdigest()=='7dec5cad207be8a42220f461e782b7fae8b5756cad7c4883488b6b12628d3046'
    saved=json.loads((BASE/'historical_external_config.json').read_text())
    overrides={'weights':str(weights),'output_dir':str(out),'device':'cuda:0','external_manifest':str(manifest),
               'root_7scenes':str(BASE/'original_archive_extracted/data/7scenes'),
               'root_nrgbd':str(BASE/'original_archive_extracted/data/neural_rgbd'),
               'mvsplat_ckpt':str(RUNTIME/'mvsplat/checkpoints/re10k.ckpt'),
               'mvsplat_encoder_cfg':str(CODE/'mvsplat/config/model/encoder/costvolume_re10k.yaml')}
    generated={'external_manifest_sha256','weights_sha256','resolution','program_started_unix'}
    args={**saved,**overrides}
    cmd=[sys.executable,'-u',str(CODE/'nav3r/eval/out_of_domain_mv_recon.py')]
    optional_bools={'local_hint_fusion','mvsplat_adaptive_depth','uncertainty_aware_hint_gate','no_save_artifacts'}
    for k,v in args.items():
        if k in generated or v is None:continue
        if isinstance(v,bool):
            if v:cmd+=['--'+k]
            elif k in optional_bools:cmd+=['--no-'+k]
        elif isinstance(v,list):cmd+=['--'+k]+list(map(str,v))
        else:cmd+=['--'+k,str(v)]
    receipt={'argv':cmd,'gpu':a.gpu,'allowed_changes':overrides,'historical_protocol_unchanged':True,
             'model_selection_or_tuning':False,'source_eval_sha256':hashlib.sha256((CODE/'nav3r/eval/out_of_domain_mv_recon.py').read_bytes()).hexdigest()}
    (out/'evaluation_preregistration.json').write_text(json.dumps(receipt,indent=2)+'\n')
    started=time.monotonic()
    with (out/'evaluator.log').open('x') as log:
        # Frozen inventory validator reads manifest-relative data roots from cwd.
        p=subprocess.run(cmd,cwd=BASE/'original_archive_extracted',stdout=log,stderr=subprocess.STDOUT)
    receipt.update(exit_code=p.returncode,elapsed_seconds=time.monotonic()-started)
    if p.returncode==0:
        actual=json.loads((out/'run_config.json').read_text())
        mismatches={k:[v,actual.get(k)] for k,v in saved.items() if k not in overrides and k not in {'weights_sha256','program_started_unix'} and actual.get(k)!=v}
        receipt['protocol_mismatches']=mismatches
        expected=json.loads(manifest.read_text())
        checks={}
        for dataset in ['7scenes','NRGBD']:
            metrics=json.loads((out/dataset/'metrics.json').read_text())
            checks[dataset]={'sequence_count':metrics['sequence_count'],
                             'expected_count':expected['datasets'][dataset]['sequence_count']}
        receipt['inventory']=checks
        receipt['passed']=not mismatches and all(r['sequence_count']==r['expected_count'] for r in checks.values())
    else:receipt['passed']=False
    (out/'evaluation_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))
    assert receipt['passed']

if __name__=='__main__':main()
