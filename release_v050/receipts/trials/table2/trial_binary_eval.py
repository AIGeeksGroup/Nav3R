"""Thin driver for the Binary column. Same logic as run_historical_eval.py in physbench_binary5_reproduction_20260912.

run_historical_eval.py cannot be limited to one scene: it hard-codes the six-scene list, the data root and an output inside the package.
This driver reads the same historical_eval_config.json, builds the same argv, and changes only data_root, scene_list_file and output_dir.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

W = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814')
BASE = W / 'runtime/publication/physbench_binary5_reproduction_20260912'
CODE = BASE / 'frozen_code'
RUNTIME = BASE.parents[1]
PUB = BASE.parent / 'nav3r_v030_supplement_20260911'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--scene-list', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--gpu', type=int, choices=[4, 5], required=True)
    ap.add_argument('--overlay', default=str(PUB / 'reconstruction_dependency_overlay_r2_20260912'))
    a = ap.parse_args()
    out = Path(a.output)
    assert not out.exists()
    out.mkdir(parents=True)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(a.gpu)
    os.environ['PYTHONPATH'] = ':'.join(map(str, [CODE, CODE / 'stream3r', CODE / 'mvsplat', BASE / 'training_dependency_overlay_r1', a.overlay]))
    saved = json.loads((BASE / 'historical_eval_config.json').read_text())
    overrides = {'data_root': a.data_root, 'weights': a.weights, 'output_dir': str(out), 'device': 'cuda:0', 'scene_list_file': a.scene_list,
                 'mvsplat_ckpt': str(RUNTIME / 'mvsplat/checkpoints/re10k.ckpt'),
                 'mvsplat_encoder_cfg': str(CODE / 'mvsplat/config/model/encoder/costvolume_re10k.yaml')}
    args = {**saved, **overrides}
    cmd = [sys.executable, '-u', str(CODE / 'nav3r/eval/in_domain.py')]
    optional_bools = {'local_hint_fusion', 'mvsplat_adaptive_depth', 'uncertainty_aware_hint_gate'}
    for k, v in args.items():
        if k == 'geometry_camera_mode' or v is None:
            continue
        if isinstance(v, bool):
            if v:
                cmd += ['--' + k]
            elif k in optional_bools:
                cmd += ['--no-' + k]
        elif isinstance(v, list):
            cmd += ['--' + k] + list(map(str, v))
        else:
            cmd += ['--' + k, str(v)]
    rec = json.loads((BASE / 'hm3d_eval_r1/evaluation_preregistration.json').read_text())
    frozen, ours = rec['argv'][1:], cmd[1:]
    diff = [(x, y) for x, y in zip(frozen, ours) if x != y]
    receipt = {'argv': cmd, 'gpu': a.gpu, 'argv_length_equal_to_frozen': len(frozen) == len(ours), 'argv_differences_vs_frozen_record': diff,
               'source_eval_sha256': hashlib.sha256((CODE / 'nav3r/eval/in_domain.py').read_bytes()).hexdigest(),
               'frozen_source_eval_sha256': rec['source_eval_sha256']}
    (out / 'driver_preregistration.json').write_text(json.dumps(receipt, indent=2) + '\n')
    t = time.monotonic()
    with (out / 'evaluator.log').open('x') as log:
        p = subprocess.run(cmd, cwd=CODE, stdout=log, stderr=subprocess.STDOUT)
    receipt.update(exit_code=p.returncode, elapsed_seconds=time.monotonic() - t)
    (out / 'driver_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({k: v for k, v in receipt.items() if k != 'argv'}, indent=1))
    sys.exit(p.returncode)


if __name__ == '__main__':
    main()
