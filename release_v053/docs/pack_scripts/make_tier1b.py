"""Build shard lists for the second save pass: everything the trial runs and the reference scan showed to be needed or cheap to keep."""
import collections, gzip, json, os, re, sys
W, inv, bsl, refs, out = sys.argv[1:6]
src = open(bsl, encoding='utf-8').read().split('rows = []')[0]
src = src.replace("IN = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'inputs'", "IN = None").replace("OUT = HERE / 'outputs'\nOUT.mkdir(exist_ok=True)", "OUT = None")
ns = {'__file__': bsl}; exec(src, ns); tier = ns['tier']
P = 'runtime/publication/'
sizes = {}
for l in gzip.open(inv, 'rt', encoding='utf-8', errors='replace'):
    s, _, p = l.rstrip('\n').split('\t', 2); sizes[p] = int(s)
none = {p: s for p, s in sizes.items() if tier(p, s) == 'none' and '__pycache__' not in p and not p.endswith(('.pyc', '.mp4', '.gif')) and os.path.basename(p) not in ('token', 'stored_tokens') and not p.startswith(P + 'release_prep_20261105_r1/')}
r = json.load(open(refs))
sel = {}
def add(p, why):
    if p in none: sel.setdefault(p, why)
for p in r['files']: add(p, 'referenced_file')
dirs = [d for d in r['dirs'] if d != 'runtime/publication']
for p in none:
    if p.startswith(tuple(d + '/' for d in dirs)): add(p, 'referenced_dir')
    if p.startswith(P + 'nav3r_v030_supplement_20260911/reconstruction_dependency_overlay_r2_20260912/'): add(p, 'recon_overlay')
    if p.startswith(P + 'bare_understanding_aabb_fix_e1p1_20261009_r1/'): add(p, 'und_aabb')
    if p.endswith(('.jsonl', '.json', '.csv', '.tsv')) and none[p] > 2**24 and p.startswith(('runtime/publication/', 'runtime/ptv3/')): add(p, 'large_records')
    if re.search(r'\.(pt|pth|ckpt)$', p) and none[p] <= 2**24 and p.startswith(P): add(p, 'small_weights')
add(P + 'nav3r_v030_supplement_20260911/completion_r2_20260912/reconstruction_test_inputs.tar.gz', 'recon_test_inputs')
add(P + 'bare_s1_pointsem_finetune_20260921_r1/runs/verifier_ft_e2_purity30/verifier_mlp_hand_ptv3.pt', 'train_verifier')
add(P + 'bare_f3_input_fusion_20260919_r1/runs_strict/s_q_mlp_s42/best_head.pt', 'train_head')
c = collections.Counter(); n = collections.Counter()
for p, w in sel.items():
    c[w] += none[p]; n[w] += 1
for k, v in c.most_common():
    print(f'{v/2**30:7.2f} GiB {n[k]:6d} {k}')
print('total', round(sum(c.values()) / 2**30, 2), 'GiB', len(sel), 'files')
MAX = 4 * 2**30
os.makedirs(out, exist_ok=True)
shards = []; cur = []; cs = 0
for p in sorted(sel):
    if cur and cs + none[p] > MAX:
        shards.append(cur); cur = []; cs = 0
    cur.append(p); cs += none[p]
shards.append(cur)
meta = []
for i, v in enumerate(shards):
    n1 = f'tier1b.{i:03d}'
    with open(f'{out}/{n1}.list0', 'wb') as f:
        for p in v:
            f.write(p.encode('utf-8', 'surrogateescape') + b'\0')
    meta.append(dict(shard=n1, files=len(v), raw=sum(none[p] for p in v)))
json.dump(dict(shards=meta, reasons=sel), open(f'{out}/tier1b.json', 'w'), indent=0)
print('shards', len(meta))
