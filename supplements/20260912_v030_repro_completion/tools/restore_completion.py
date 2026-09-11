"""Restore this additive asset package on a research server; never overwrite.

Use --local-package for a locally available server-side archive set, otherwise
pin --revision to a Hugging Face commit. Every extracted file is SHA checked.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile

PREFIX = 'experiments/nav3r_v030_repro_completion_20260912'


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument('--revision')
    source.add_argument('--local-package', type=Path)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--group', action='append')
    a = ap.parse_args()
    if a.revision and (len(a.revision) != 40 or any(c not in '0123456789abcdef' for c in a.revision)):
        raise ValueError('Pin a 40-character Hub commit, not main')
    def get(name):
        if a.local_package: return a.local_package / name
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download('AIGeeksGroup/Nav3R', PREFIX + '/' + name, revision=a.revision))
    mp = get('asset_manifest.json')
    m = json.loads(mp.read_text())
    assert m['schema'] == 'nav3r-v030-additive-completion-assets/v1'
    groups = set(a.group or [f['group'] for f in m['files']])
    assert groups <= {f['group'] for f in m['files']}, 'Unknown group'
    a.output.mkdir(parents=True, exist_ok=False)
    handles = {}
    count = 0
    try:
        for f in m['files']:
            if f['group'] not in groups: continue
            rel = PurePosixPath(f['path'])
            if rel.is_absolute() or '..' in rel.parts: raise ValueError('Unsafe path')
            dst = a.output / Path(*rel.parts)
            if not dst.resolve().is_relative_to(a.output.resolve()): raise ValueError('Escaping path')
            if f['archive'] not in handles:
                arc = next(x for x in m['archives'] if x['path'] == f['archive'])
                path = get(arc['path'])
                assert path.stat().st_size == arc['bytes'] and sha(path) == arc['sha256']
                handles[f['archive']] = tarfile.open(path, 'r:gz')
            tf = handles[f['archive']]
            member = tf.getmember(f['path'])
            assert member.isfile() and member.size == f['bytes']
            dst.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(member) as src, dst.open('xb') as out: shutil.copyfileobj(src, out)
            assert sha(dst) == f['sha256'], f['path']
            count += 1
    finally:
        for tf in handles.values(): tf.close()
    receipt = {'status': 'passed', 'files_verified': count, 'groups': sorted(groups),
               'revision': a.revision, 'manifest_sha256': sha(mp), 'scope': 'archive integrity; not model inference or training reproduction'}
    (a.output / 'restore_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__': main()
