"""Reduce a strace log to the unique files a run opened for reading, grouped by origin. Runs on the server."""
import collections
import gzip
import json
import os
import re
import sys

W = sys.argv[1]
H = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju'
R = H + '/workspace/physbench_nav3r_objectnav_20260814/runtime'
pat = re.compile(r'^\d+\s+(?:\S+\s+)?(open|openat|execve)\((?:AT_FDCWD, |\d+<[^>]*>, )?"([^"]+)"(?:, ([A-Z_|]+))?')
cwd = {}
files = collections.Counter()
writes = collections.Counter()
for line in open(W + '/strace.log', errors='replace'):
    m = pat.match(line)
    if not m:
        mc = re.match(r'^(\d+)\s+chdir\("([^"]+)"', line)
        if mc:
            cwd[mc.group(1)] = mc.group(2)
        continue
    pid = line.split()[0]
    call, path, flags = m.group(1), m.group(2), m.group(3) or ''
    if not path.startswith('/'):
        path = os.path.normpath(os.path.join(cwd.get(pid, '?'), path))
    if path.startswith(('/proc', '/sys', '/dev')):
        continue
    if 'O_DIRECTORY' in flags:
        continue
    (writes if ('O_WRONLY' in flags or 'O_RDWR' in flags or 'O_CREAT' in flags) else files)[path] += 1


def group(p):
    if p.startswith(W):
        return 'run_output'
    if p.startswith(R + '/'):
        q = p[len(R) + 1:].split('/')
        if q[0] == 'publication':
            return 'publication/' + q[1]
        if q[0] == 'physbench_envs':
            return '/'.join(q[:3]) if q[1] == 'envs' else '/'.join(q[:2])
        if q[0] == 'staging':
            return '/'.join(q[:2])
        return '/'.join(q[:2])
    if p.startswith(H + '/'):
        return '~/' + '/'.join(p[len(H) + 1:].split('/')[:3])
    return 'system:' + '/'.join(p.split('/')[:3])


g = collections.defaultdict(list)
for p in files:
    g[group(p)].append(p)
sizes = {}
for p in files:
    try:
        sizes[p] = os.path.getsize(p)
    except OSError:
        sizes[p] = -1
rows = sorted(g.items(), key=lambda kv: -sum(max(sizes[x], 0) for x in kv[1]))
for k, v in rows:
    print(f'{sum(max(sizes[x], 0) for x in v) / 2**20:10.1f} MiB {len(v):6d} {k}')
print('unique read files', len(files), 'written', len(writes))
print('writes outside run dir:', [p for p in writes if not p.startswith((W, '/tmp', '/dev/shm'))][:20])
with gzip.open(W + '/trace_files.json.gz', 'wt') as f:
    json.dump(dict(read={p: sizes[p] for p in files}, written=list(writes)), f)
