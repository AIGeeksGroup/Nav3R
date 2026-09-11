"""Verify archived source bytes without loading models or running experiments."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
m=json.loads((ROOT/'SOURCE_MANIFEST.json').read_text(encoding='utf-8'))
for e in m['files']:
    data=(ROOT/'snapshot'/e['path']).read_bytes()
    assert len(data)==e['bytes'],e['path']
    assert hashlib.sha256(data).hexdigest()==e['sha256'],e['path']
    assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==e['source_git_blob'],e['path']
print(json.dumps({'status':'passed','source_commit':m['source_commit'],'verified_files':len(m['files'])}))
