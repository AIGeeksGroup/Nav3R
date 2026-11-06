"""CPU-only post-publication test: restore model and reaggregate evidence.

Requires download_published_artifacts.py --with-initializer to have completed.
Never trains or modifies existing experiment results. Writes only a new model,
log and receipt beneath the caller-specified download directory.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PREFIX = 'experiments/nav3r_binary5_retrained_baseline_20260912'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(16 << 20), b''):
            h.update(b)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--download-root', required=True, type=Path)
    a = p.parse_args()
    root = a.download_root.resolve()
    download = json.loads((root / 'download_verification.json').read_text())
    assert download['passed'] and download['with_initializer']
    package = root / PREFIX
    manifest = json.loads((package / 'adapter_manifest.json').read_text())
    output = root / 'restored_from_hub.safetensors'
    receipt = root / 'post_download_verification.json'
    assert not output.exists() and not receipt.exists()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    cmds = [
        [sys.executable, str(HERE / 'runner/restore_adapter_weight.py'),
         '--initializer', str(root / 'initializer/nav3r/model_mvsplat_prior.safetensors'),
         '--adapter', str(package / 'binary5_retrained_adapter.safetensors'),
         '--manifest', str(package / 'adapter_manifest.json'), '--output', str(output)],
        [sys.executable, str(HERE / 'verify_published_metrics.py'), '--evidence', str(root / 'evidence')],
    ]
    records = []
    with (root / 'post_download_verification.log').open('x') as log:
        for cmd in cmds:
            result = subprocess.run(cmd, env=env, text=True, capture_output=True)
            log.write(result.stdout + result.stderr)
            log.flush()
            assert result.returncode == 0, result.stderr
            records.append(json.loads(result.stdout))
    actual = sha(output)
    assert actual == manifest['retrained_network_sha256']
    result = {'passed': True, 'hf_revision': download['revision'],
              'download_checksums_verified': download['verified_files'],
              'full_restored_model_sha256': actual, 'full_restored_model_bytes': output.stat().st_size,
              'original_historical_checkpoint_recovered': False,
              'gpu_used': False, 'new_training_or_inference_started': False,
              'checks': records}
    receipt.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
