"""Summarise strace openat output: which opened files are NOT plain restored-tree files?  Runs inside sbx.sh (realpath must see the sandbox view).
usage: strace_summary.py RAW OUT_JSON"""
import collections, gzip, json, os, re, sys
raw, outj = sys.argv[1:3]
HH = os.environ['HOME']; W = os.environ['W']; ORIG = HH + '/_orig'
pat = re.compile(r'open(?:at)?\((?:AT_FDCWD|\d+<[^>]*>|\d+), "((?:[^"\\]|\\.)*)"')
exe = re.compile(r'execve\("((?:[^"\\]|\\.)*)"')
paths = collections.Counter(); execs = collections.Counter()
for l in open(raw, errors='replace'):
    m = pat.search(l)
    if m:
        paths[m.group(1)] += 1
    m = exe.search(l)
    if m:
        execs[m.group(1)] += 1
ext = {}
for l in gzip.open(ORIG + '/runtime/publication/release_prep_20261105_r1/pack/external_sha256.tsv.gz', 'rt', encoding='utf-8'):
    h, s, t, p = l.rstrip('\n').split('\t', 3)
    ext[p] = (int(s) if s.isdigit() else None, t)
cat = collections.defaultdict(dict)
for p in paths:
    if not p.startswith('/') or p.startswith(('/proc', '/sys', '/dev')):
        continue
    r = os.path.realpath(p)
    if r.startswith(ORIG + '/'):
        rel = r[len(ORIG) + 1:]
        k = 'via_orig_listed_external' if rel in ext else 'via_orig_NOT_LISTED'
        cat[k][rel] = ext.get(rel, (os.path.getsize(r) if os.path.isfile(r) else None, None))
    elif r.startswith(W + '/'):
        cat['restored_tree']['/'.join(r[len(W) + 1:].split('/')[:3])] = 1
    elif r.startswith(HH + '/miniconda3'):
        cat['home_miniconda'][r[len(HH) + 1:].split('/lib/')[0]] = 1
    elif r.startswith(HH + '/trial'):
        cat['trial_folder'][r] = 1
    elif r.startswith(HH):
        cat['home_other'][r] = 1
    elif r.startswith(('/usr/', '/lib', '/etc/', '/bin/', '/sbin/', '/var/')):
        cat['system'][('/'.join(r.split('/')[:4]))] = 1
    elif r.startswith('/tmp/'):
        cat['tmp']['/'.join(r.split('/')[:3])] = 1
    else:
        cat['OUTSIDE_OTHER'][r] = 1
res = {k: (v if k not in ('system', 'tmp') else sorted(v)) for k, v in cat.items()}
res['execs'] = sorted(execs)
json.dump(res, open(outj, 'w'), indent=1, default=str)
print({k: len(v) for k, v in res.items()})
for k in ('via_orig_NOT_LISTED', 'OUTSIDE_OTHER', 'home_other'):
    if k in res:
        print(k, list(res[k])[:40])
vo = res.get('via_orig_listed_external', {})
g = collections.Counter(); gb = collections.Counter()
for rel, (s, t) in vo.items():
    key = '/'.join(rel.split('/')[:3]); g[key] += 1; gb[key] += s or 0
print('listed externals used:', [(k, v, round(gb[k] / 2**30, 3)) for k, v in g.most_common()])
print('system groups:', res.get('system', [])[:40])
print('home_miniconda:', list(res.get('home_miniconda', {}))[:10])
