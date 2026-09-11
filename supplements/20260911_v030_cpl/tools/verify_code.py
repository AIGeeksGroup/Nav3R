"""Verify the published code/docs snapshot. No model loading or networking."""
import hashlib
import json
from pathlib import Path, PurePosixPath

ROOT=Path(__file__).resolve().parents[1]

def main():
    m=json.loads((ROOT/'provenance/code_file_manifest.json').read_text(encoding='utf-8'))
    bad=[]
    for entry in m['files']:
        rel=PurePosixPath(entry['path'])
        if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe manifest path')
        p=ROOT/Path(*rel.parts)
        if not p.is_file() or p.stat().st_size!=entry['bytes']:
            bad.append(entry['path']);continue
        if hashlib.sha256(p.read_bytes()).hexdigest()!=entry['sha256']:bad.append(entry['path'])
    if bad:raise SystemExit('SHA verification failed: '+repr(bad))
    print(json.dumps({'status':'passed','verified_files':len(m['files']),
                      'scope':'code/docs snapshot only; does not verify unshipped data or run inference'}))

if __name__=='__main__':main()
