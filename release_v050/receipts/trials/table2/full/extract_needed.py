"""Stream a tar from stdin and write only the exact member names listed. Destination paths are built from the list, never from anything else in the tar."""
import hashlib
import json
import os
import sys
import tarfile

need_path, out, report = sys.argv[1:4]
need = {l.rstrip('\n') for l in open(need_path) if l.strip()}
assert all(n.startswith('data/') and '..' not in n.split('/') for n in need)
got = {}
seen = 0
with tarfile.open(fileobj=sys.stdin.buffer, mode='r|', bufsize=1 << 20) as tf:
    for m in tf:
        seen += 1
        if m.name not in need:
            continue
        assert m.isreg(), m.name
        dst = os.path.join(out, m.name)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        h = hashlib.sha256()
        src = tf.extractfile(m)
        with open(dst, 'xb') as f:
            while True:
                b = src.read(1 << 20)
                if not b:
                    break
                h.update(b)
                f.write(b)
        got[m.name] = {'bytes': m.size, 'sha256': h.hexdigest()}
missing = sorted(need - set(got))
json.dump({'members_seen': seen, 'extracted': got, 'missing': missing}, open(report, 'w'))
print('members seen', seen, 'extracted', len(got), 'bytes', sum(v['bytes'] for v in got.values()), 'missing', len(missing), missing[:5])
sys.exit(1 if missing else 0)
