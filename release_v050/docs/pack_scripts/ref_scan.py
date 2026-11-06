"""Find every literal runtime/... path in the paper-chain text files that points at a file or directory not in any save tier."""
import collections, gzip, json, os, re, sys
W, inv, bsl, lst, out = sys.argv[1:6]
src = open(bsl, encoding='utf-8').read().split('rows = []')[0]
src = src.replace("IN = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'inputs'", "IN = None").replace("OUT = HERE / 'outputs'\nOUT.mkdir(exist_ok=True)", "OUT = None")
ns = {'__file__': bsl}; exec(src, ns); tier = ns['tier']
sizes = {}
for l in gzip.open(inv, 'rt', encoding='utf-8', errors='replace'):
    s, _, p = l.rstrip('\n').split('\t', 2); sizes[p] = int(s)
t = {p: tier(p, s) for p, s in sizes.items()}
# children index: directory -> unsaved bytes and count
dn = collections.Counter(); dc = collections.Counter()
for p, s in sizes.items():
    if t[p] == 'none' and '__pycache__' not in p and not p.endswith('.pyc'):
        q = p
        while '/' in q:
            q = q.rsplit('/', 1)[0]; dn[q] += s; dc[q] += 1
pat = re.compile(r'runtime/(?:publication|ptv3|staging|habitat|mtu3d|zplusm|physbench_envs|datasets)/[A-Za-z0-9_.+\-/]+')
files = collections.defaultdict(set); dirs = collections.defaultdict(set)
for f in open(lst, encoding='utf-8').read().split('\n'):
    if not f or f.endswith(('.jsonl', '.log')):
        continue
    try:
        txt = open(os.path.join(W, f), encoding='utf-8', errors='ignore').read()
    except OSError:
        continue
    for m in pat.findall(txt):
        p = m.rstrip('/.')
        if p in t:
            if t[p] == 'none' and '__pycache__' not in p and not p.endswith('.pyc'):
                files[p].add(f)
        elif p in dn:
            dirs[p].add(f)
print('unsaved files referenced', len(files), round(sum(sizes[p] for p in files) / 2**20, 1), 'MiB')
g = collections.Counter(); n = collections.Counter()
for p in files:
    k = '/'.join(p.split('/')[:3]); g[k] += sizes[p]; n[k] += 1
for k, v in g.most_common(30):
    print(f'  {v/2**20:10.1f} MiB {n[k]:5d} {k[len("runtime/"):][:70]}')
print('directories referenced that hold unsaved files', len(dirs))
# keep only the shortest referenced directories
top = [d for d in sorted(dirs) if not any(d.startswith(e + '/') for e in dirs)]
for d in sorted(top, key=lambda d: -dn[d])[:40]:
    print(f'  {dn[d]/2**30:8.2f} GiB {dc[d]:7d} refs {len(dirs[d]):3d} {d[len("runtime/"):][:74]}')
json.dump(dict(files={p: sorted(v)[:3] for p, v in files.items()}, dirs={d: dict(bytes=dn[d], n=dc[d], refs=sorted(dirs[d])[:5]) for d in top}), open(out, 'w'), indent=0)
