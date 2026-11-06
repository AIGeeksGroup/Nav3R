"""Additive small HF release on server. No deletes or credential inspection."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from huggingface_hub import HfApi

BASE = Path(__file__).resolve().parent
PREFIX = 'experiments/nav3r_binary5_retrained_baseline_20260912'
REPO = 'AIGeeksGroup/Nav3R'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(16 << 20), b''):
            h.update(b)
    return h.hexdigest()

def snapshot():
    info = HfApi().model_info(REPO, files_metadata=True)
    return info.sha, {r.rfilename: {'bytes': r.size, 'blob_id': r.blob_id,
                          'lfs_sha256': r.lfs.sha256 if r.lfs else None} for r in info.siblings}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['prepare', 'upload', 'verify'])
    a = ap.parse_args()
    dest = BASE / 'hf_release_payload'
    before_path = BASE / 'hf_publication_before.json'
    receipt_path = BASE / 'hf_publication_receipt.json'
    if a.action == 'prepare':
        revision, before = snapshot()
        assert not any(p.startswith(PREFIX + '/') for p in before), 'New prefix must not exist'
        assert not before_path.exists() and not dest.exists()
        before_path.write_text(json.dumps({'revision': revision, 'files': before}, indent=2) + '\n')
        dest.mkdir()
        entries = {
            'binary5_retrained_adapter.safetensors': BASE / 'formal_r1/binary5_retrained_adapter.safetensors',
            'adapter_manifest.json': BASE / 'formal_r1/adapter_manifest.json',
            'binary5_reproduction_small_delivery.tar.gz': BASE / 'binary5_reproduction_small_delivery.tar.gz',
            'small_delivery_receipt.json': BASE / 'small_delivery_receipt.json',
            'reproduction_comparison.json': BASE / 'reproduction_comparison.json',
            'README.md': BASE / 'release_code/HF_README.md',
        }
        rows = []
        for name, src in entries.items():
            assert src.is_file() and src.stat().st_size < 2_000_000, src
            shutil.copy2(src, dest / name)
            rows.append({'path': name, 'bytes': src.stat().st_size, 'sha256': sha(src)})
        m = json.loads((dest / 'adapter_manifest.json').read_text())
        assert sha(dest / 'binary5_retrained_adapter.safetensors') == m['adapter_sha256']
        r = {'format': 'binary5-retrained-baseline-release-v1', 'files': rows,
             'original_historical_weight_recovered': False, 'new_training_run': True,
             'data_and_initializer_reused_not_reuploaded': True,
             'total_payload_bytes_excluding_manifest': sum(r['bytes'] for r in rows)}
        (dest / 'release_manifest.json').write_text(json.dumps(r, indent=2) + '\n')
        print(json.dumps(r, indent=2))
    elif a.action == 'upload':
        before = json.loads(before_path.read_text())
        revision, files = snapshot()
        assert revision == before['revision'] and files == before['files'], 'Repo changed; inspect before retry'
        assert not receipt_path.exists()
        cli = Path(sys.executable).with_name('hf')
        subprocess.run([str(cli), 'upload', REPO, str(dest), PREFIX, '--type', 'model',
            '--commit-message', 'Add retrained Binary-hint baseline adapter and complete 33-sequence audit evidence',
            '--commit-description', 'Additive 20260912 supplement. New historical-recipe retraining, not recovered original checkpoint. Reuses pinned original data and initializer. No existing files changed.'], check=True)
    else:
        before = json.loads(before_path.read_text())
        revision, after = snapshot()
        altered = [p for p, v in before['files'].items() if after.get(p) != v]
        added = sorted(set(after) - set(before['files']))
        expected = sorted(PREFIX + '/' + p.name for p in dest.iterdir() if p.is_file())
        assert not altered and added == expected, (altered, added, expected)
        receipt = {'passed': True, 'repo': REPO, 'repo_type': 'model', 'prefix': PREFIX,
                   'previous_revision': before['revision'], 'revision': revision,
                   'preserved_existing_files': len(before['files']), 'modified_or_removed_existing_files': altered,
                   'added_files': added, 'added_bytes': sum(after[p]['bytes'] for p in added),
                   'weights_downloaded_to_desktop': False,
                   'note': 'Post-download SHA and complete weight restoration checked separately.'}
        assert not receipt_path.exists()
        receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
        print(json.dumps(receipt, indent=2))

if __name__ == '__main__':
    main()
