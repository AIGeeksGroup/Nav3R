"""Create a relocatable Linux workspace; no model/data download or training.

Preserves the observed runner layout, optimizer, dataset and model code. Refuses
existing workspaces. Optional overlays are paths to already installed packages;
without them, dependencies must be installed in the selected Python environment.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
FROZEN = Path('supplements/20260911_v030_cpl/components/reconstruction_frozen_release')
MVS_SHA = '83d0d9eaa753fa4a1f925288dc1f90b8c3297fad0ab0f6ed1f11a1c5946da25a'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(16 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def link_or_empty(path, target):
    if target is None:
        path.mkdir(parents=True)
    else:
        assert target.is_dir(), target
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(target.resolve(), target_is_directory=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workspace', required=True, type=Path)
    p.add_argument('--repo', type=Path, default=HERE.parents[1])
    p.add_argument('--mvsplat-checkpoint', required=True, type=Path)
    p.add_argument('--inference-overlay', type=Path)
    p.add_argument('--training-overlay', type=Path)
    a = p.parse_args()
    work = a.workspace.resolve()
    assert not work.exists(), 'Use a NEW workspace; never overlay existing runs'
    source = (a.repo / FROZEN).resolve()
    assert source.is_dir(), source
    assert sha(a.mvsplat_checkpoint) == MVS_SHA
    observed = json.loads((HERE / 'observed_code_environment.json').read_text())
    # Only Python/config files affect the actual computation. Historical .md
    # and auxiliary receipts remain available in the pinned source tree.
    checked = []
    for row in observed['files']:
        rel = Path(row['path'])
        if rel.parts[0] != 'frozen_code' or rel.suffix not in {'.py', '.yaml', '.yml', '.json'}:
            continue
        f = source.joinpath(*rel.parts[1:])
        assert f.is_file() and sha(f) == row['sha256'], str(f)
        checked.append(row)
    assert len(checked) > 100
    run = work / 'runtime/publication/physbench_binary5_reproduction_20260912'
    pub = run.parent / 'nav3r_v030_supplement_20260911'
    run.mkdir(parents=True)
    for f in (HERE / 'runner').iterdir():
        if f.is_file() and f.name not in {'reproduction_comparison.json', 'small_delivery_receipt.json'}:
            shutil.copy2(f, run / f.name)
    code_link = pub / 'independent_audit_20260912' / FROZEN
    code_link.parent.mkdir(parents=True)
    code_link.symlink_to(source, target_is_directory=True)
    link_or_empty(pub / 'reconstruction_dependency_overlay_r2_20260912', a.inference_overlay)
    link_or_empty(run / 'training_dependency_overlay_r1', a.training_overlay)
    mvs = work / 'runtime/mvsplat/checkpoints/re10k.ckpt'
    mvs.parent.mkdir(parents=True)
    mvs.symlink_to(a.mvsplat_checkpoint.resolve())
    receipt = {'workspace': str(work), 'run': str(run), 'source': str(source),
               'verified_computational_source_files': len(checked), 'mvsplat_sha256': MVS_SHA,
               'model_or_loss_or_hyperparameter_changes': False,
               'runner_portability_change': 'prepare_historical_assets.BASE uses __file__',
               'training_started': False}
    (work / 'workspace_preparation.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))

if __name__ == '__main__':
    main()
