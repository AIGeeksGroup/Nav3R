"""sha256 for every HM3D and public-model file, which are not uploaded, so re-downloads can be checked after the wipe. Also lists non-text public files a real episode read."""
import gzip, hashlib, json, os, sys
from concurrent.futures import ThreadPoolExecutor
W, inv, bsl, out, trace = sys.argv[1:6]
src = open(bsl, encoding='utf-8').read().split('rows = []')[0]
src = src.replace("IN = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'inputs'", "IN = None").replace("OUT = HERE / 'outputs'\nOUT.mkdir(exist_ok=True)", "OUT = None")
ns = {'__file__': bsl}; exec(src, ns); tier = ns['tier']
rows = {}
for l in gzip.open(inv, 'rt', encoding='utf-8', errors='replace'):
    s, _, p = l.rstrip('\n').split('\t', 2); s = int(s)
    t = tier(p, s)
    if t in ('5', 'public') and os.path.basename(p) not in ('token', 'stored_tokens'):
        rows[p] = (t, s)
def sha(p):
    h = hashlib.sha256()
    try:
        with open(os.path.join(W, p), 'rb') as f:
            for b in iter(lambda: f.read(1 << 24), b''):
                h.update(b)
        return p, h.hexdigest()
    except OSError:
        return p, 'ERR'
with ThreadPoolExecutor(10) as ex:
    r = list(ex.map(sha, rows))
with gzip.open(out, 'wt', encoding='utf-8') as f:
    for p, h in sorted(r):
        f.write(f'{h}\t{rows[p][1]}\t{rows[p][0]}\t{p}\n')
print('hashed', len(r), 'errors', sum(1 for _, h in r if h == 'ERR'), 'GiB', round(sum(v[1] for v in rows.values()) / 2**30, 1))
PROJ = W.rstrip('/') + '/'
t = json.load(gzip.open(trace, 'rt'))['read']
seen = {}
for p, s in t.items():
    if p.startswith(PROJ):
        q = p[len(PROJ):]
        if rows.get(q, ('', 0))[0] == 'public':
            seen[q] = s
print('public-tier files read by the traced episode', len(seen))
for q, s in sorted(seen.items(), key=lambda kv: -kv[1])[:30]:
    print(f'{s/2**20:9.1f} MiB {q[:115]}')
