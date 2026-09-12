"""Download only this small supplement, optionally the pinned initializer.

Run on a research server, NOT a desktop that must not store weights. No tokens
are accepted as arguments; use the normal authenticated Hugging Face setup.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from huggingface_hub import hf_hub_download

PREFIX = 'experiments/nav3r_binary5_retrained_baseline_20260912'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(16 << 20), b''):
            h.update(b)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--revision', required=True, help='Pinned 40-character HF commit from publication_receipt.json')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--with-initializer', action='store_true')
    a = p.parse_args()
    assert len(a.revision) == 40 and all(c in '0123456789abcdef' for c in a.revision)
    a.output.mkdir(parents=True, exist_ok=False)
    def get(name):
        return Path(hf_hub_download('AIGeeksGroup/Nav3R', PREFIX + '/' + name,
                                   repo_type='model', revision=a.revision, local_dir=a.output))
    manifest_file = get('release_manifest.json')
    release = json.loads(manifest_file.read_text())
    for row in release['files']:
        rel = PurePosixPath(row['path'])
        assert not rel.is_absolute() and '..' not in rel.parts
        f = get(row['path'])
        assert f.stat().st_size == row['bytes'] and sha(f) == row['sha256'], row['path']
    evidence = a.output / 'evidence'
    evidence.mkdir()
    with tarfile.open(a.output / PREFIX / 'binary5_reproduction_small_delivery.tar.gz', 'r:gz') as tf:
        for member in tf:
            rel = PurePosixPath(member.name)
            assert not rel.is_absolute() and '..' not in rel.parts
            dst = evidence.joinpath(*rel.parts)
            assert dst.resolve().is_relative_to(evidence.resolve())
            assert member.isfile(), member.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(member) as src, dst.open('xb') as out:
                shutil.copyfileobj(src, out)
    if a.with_initializer:
        m = json.loads((a.output / PREFIX / 'adapter_manifest.json').read_text())
        f = Path(hf_hub_download(m['initializer_repo'], m['initializer_filename'],
                     repo_type=m['initializer_repo_type'], revision=m['initializer_revision'],
                     local_dir=a.output / 'initializer'))
        assert sha(f) == m['initializer_sha256']
    receipt = {'passed': True, 'revision': a.revision, 'verified_files': len(release['files']),
               'evidence': str(evidence), 'with_initializer': a.with_initializer}
    (a.output / 'download_verification.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))

if __name__ == '__main__':
    main()
