"""One availability-selected test scene, frozen six-channel model, no training.

Run with the prepared reconstruction environment's Python. Output must be new.
Does not replace Table II or select a checkpoint by its outcome.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    for name in ('code', 'data', 'weights', 'mvsplat', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--gpu', type=int, choices=[4,5,6,7], required=True)
    p.add_argument('--dependency-overlay', type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    for f, expected in [(a.weights, '68d306536b2652ce9f4a0f70ab59ad8aa221cd989a144147dfe1a33eecfcade1'),
                        (a.mvsplat, '83d0d9eaa753fa4a1f925288dc1f90b8c3297fad0ab0f6ed1f11a1c5946da25a')]:
        assert sha(f) == expected, f
    scene = a.output/'scene.txt'
    scene.write_text('hm3d-QHhQZWdMpGJ\n')
    cmd = [sys.executable, str(a.code/'nav3r/eval/in_domain.py'),
           '--data_root',str(a.data),'--split','test','--scene_list_file',str(scene),
           '--kf_every','1','--max_views','8','--prior_source','mvsplat',
           '--mvsplat_ckpt',str(a.mvsplat), '--mvsplat_encoder_cfg',str(a.code/'mvsplat/config/model/encoder/costvolume_re10k.yaml'),
           '--mvsplat_near','0.5','--mvsplat_far','20.0','--point_outlier_quantile','0.99',
           '--no-mvsplat_adaptive_depth','--geometry_camera_policy','input_both','--no_save_artifacts',
           '--weights',str(a.weights),'--output_dir',str(a.output/'evaluation'),
           '--in_chans','6','--hint_confidence_mode','mask_confidence','--local_hint_fusion','--local_hint_hidden_dim','64']
    provenance = {'scope':'one complete available historical test scene; not full six-scene reproduction',
                  'selected_by':'input completeness before inference; no outcome selection', 'training':False,
                  'command':cmd,'gpu':a.gpu,'code_sha256':{x:sha(a.code/x) for x in ['nav3r/eval/in_domain.py','nav3r/eval/common.py','stream3r/models/stream3r.py']}}
    (a.output/'preregistration.json').write_text(json.dumps(provenance,indent=2)+'\n')
    paths = [a.code, a.code/'stream3r', a.code/'mvsplat']
    if a.dependency_overlay:
        if not a.dependency_overlay.is_dir(): raise FileNotFoundError(a.dependency_overlay)
        paths.append(a.dependency_overlay)
    env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),PYTHONPATH=':'.join(map(str, paths)))
    (a.output/'runtime_environment.json').write_text(json.dumps({
        'python':sys.executable, 'python_version':sys.version,
        'dependency_overlay':str(a.dependency_overlay) if a.dependency_overlay else None,
        'pythonpath':paths and list(map(str, paths)),
        'runner_sha256':sha(Path(__file__)),
    },indent=2)+'\n')
    start=time.monotonic()
    with (a.output/'run.log').open('w') as f:
        rc=subprocess.call(cmd,cwd=a.code,env=env,stdout=f,stderr=subprocess.STDOUT)
    (a.output/'process_receipt.json').write_text(json.dumps({'exit_code':rc,'elapsed_seconds':time.monotonic()-start,'model_success_not_inferred_from_exit_code':True},indent=2)+'\n')
    raise SystemExit(rc)


if __name__=='__main__':main()
