"""Build shard file lists for the save tiers from the inventory. Paths stay relative to the project root. Writes lists only."""
import collections, gzip, json, os, re, sys, importlib.util
root, inv, outdir = sys.argv[1:4]
src = open(sys.argv[4], encoding='utf-8').read().split('rows = []')[0]   # reuse tier rules verbatim from build_save_list.py
src = src.replace("IN = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'inputs'", "IN = None").replace("OUT = HERE / 'outputs'\nOUT.mkdir(exist_ok=True)", "OUT = None")
ns = {'__file__': sys.argv[4]}
exec(src, ns)
tier = ns['tier']
MAX = 8 * 2**30
rows = []
for l in gzip.open(inv, 'rt', encoding='utf-8', errors='replace'):
    s, _, p = l.rstrip('\n').split('\t', 2)
    rows.append((int(s), p))
g = collections.defaultdict(list)
for s, p in rows:
    t = tier(p, s)
    if t not in ('1', '2', '3'):
        continue
    if p.startswith('runtime/publication/release_prep_20261105_r1/') and ('/pack/' in p or '/hf_audit/' in p):
        continue
    q = p.split('/')
    pkg = q[2] if q[:2] == ['runtime', 'publication'] and len(q) > 3 else q[0] + '_' + (q[1] if len(q) > 2 else 'top')
    g[(t, pkg)].append((p, s))
small = collections.defaultdict(list)
shards = []
for (t, pkg), v in sorted(g.items()):
    tot = sum(s for _, s in v)
    if tot < 2**28:                       # bundle packages under 256 MiB so the repo stays at a few dozen objects
        small[t] += v
        continue
    cur, cs, i = [], 0, 0
    for p, s in sorted(v):
        if cur and cs + s > MAX:
            shards.append((t, f'{pkg}.{i:03d}', cur)); cur, cs, i = [], 0, i + 1
        cur.append((p, s)); cs += s
    shards.append((t, f'{pkg}.{i:03d}' if i else pkg, cur))
for t, v in small.items():
    cur, cs, i = [], 0, 0
    for p, s in sorted(v):
        if cur and cs + s > MAX:
            shards.append((t, f'small_packages.{i:03d}', cur)); cur, cs, i = [], 0, i + 1
        cur.append((p, s)); cs += s
    shards.append((t, f'small_packages.{i:03d}', cur))
os.makedirs(outdir, exist_ok=True)
summ = []
for t, name, v in shards:
    d = os.path.join(outdir, 'tier' + t); os.makedirs(d, exist_ok=True)
    safe = re.sub(r'[^A-Za-z0-9._-]', '_', name)
    with open(os.path.join(d, safe + '.list0'), 'wb') as f:
        for p, s in v:
            f.write(p.encode('utf-8', 'surrogateescape') + b'\0')
    summ.append(dict(tier=t, shard=safe, files=len(v), raw_bytes=sum(s for _, s in v)))
json.dump(summ, open(os.path.join(outdir, 'shards.json'), 'w'), indent=0)
c = collections.Counter(); n = collections.Counter(); m = collections.Counter()
for x in summ:
    c[x['tier']] += x['raw_bytes']; n[x['tier']] += x['files']; m[x['tier']] += 1
for t in sorted(c):
    print(f'tier{t}: shards {m[t]} files {n[t]} raw {c[t]/2**30:.2f} GiB')
for x in sorted(summ, key=lambda x: -x['raw_bytes'])[:12]:
    print(f"  {x['raw_bytes']/2**30:6.2f} GiB {x['files']:7d} tier{x['tier']} {x['shard']}")
