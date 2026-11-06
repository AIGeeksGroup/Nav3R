"""Confirm the reported gaps on disk, and size what is still unsaved by class."""
import collections, gzip, os, re, sys
W, inv, bsl = sys.argv[1:4]
src = open(bsl, encoding='utf-8').read().split('rows = []')[0]
src = src.replace("IN = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'inputs'", "IN = None").replace("OUT = HERE / 'outputs'\nOUT.mkdir(exist_ok=True)", "OUT = None")
ns = {'__file__': bsl}; exec(src, ns); tier = ns['tier']
P = 'runtime/publication/'
rows = []
for l in gzip.open(inv, 'rt', encoding='utf-8', errors='replace'):
    s, _, p = l.rstrip('\n').split('\t', 2); rows.append((int(s), p))
t = {p: tier(p, s) for s, p in rows}
checks = [P + 'bare_s1_pointsem_finetune_20260921_r1/runs/verifier_ft_e2_purity30/verifier_mlp_hand_ptv3.pt',
          P + 'bare_f3_input_fusion_20260919_r1/runs_strict/s_q_mlp_s42/best_head.pt',
          P + 'nav3r_v030_supplement_20260911/completion_r2_20260912/reconstruction_test_inputs.tar.gz',
          P + 'bare_understanding_aabb_fix_e1p1_20261009_r1/replay_full_r1/deployment_shard00.jsonl']
for c in checks:
    print(t.get(c, 'NOT_IN_INVENTORY'), os.path.exists(os.path.join(W, c)), c[len(P):][:90])
ov = P + 'nav3r_v030_supplement_20260911/reconstruction_dependency_overlay_r2_20260912/'
o = [(s, p) for s, p in rows if p.startswith(ov)]
c = collections.Counter(t[p] for _, p in o)
print('overlay files', len(o), round(sum(s for s, _ in o) / 2**20, 1), 'MiB by tier', dict(c))
K = re.compile(r'\.(pt|pth|ckpt|safetensors|bin)$', re.I)
none = [(s, p) for s, p in rows if t[p] == 'none' and not p.endswith(('.pyc', '.mp4', '.gif')) and '__pycache__' not in p]
for lim, name in ((2**24, '<=16MiB'), (2**26, '<=64MiB'), (2**28, '<=256MiB')):
    tot = collections.Counter(); n = collections.Counter()
    for s, p in none:
        if s <= lim:
            e = 'weights' if K.search(p) else os.path.splitext(p)[1].lower() or 'noext'
            tot[e] += s; n[e] += 1
    print(name, 'total GiB', round(sum(tot.values()) / 2**30, 2), [(k, round(v / 2**30, 2), n[k]) for k, v in tot.most_common(7)])
w = [(s, p) for s, p in none if K.search(p) and p.startswith(('runtime/publication/', 'runtime/ptv3/', 'runtime/staging/'))]
print('weights in none under publication/ptv3/staging', len(w), round(sum(s for s, _ in w) / 2**30, 2), 'GiB; <=64MiB', sum(1 for s, _ in w if s <= 2**26), round(sum(s for s, _ in w if s <= 2**26) / 2**30, 2), 'GiB')
big = collections.Counter()
for s, p in w:
    if s > 2**26:
        big['/'.join(p.split('/')[:3])] += s
print('big weights by package', [(k[len('runtime/'):][:60], round(v / 2**30, 2)) for k, v in big.most_common(8)])
jl = [(s, p) for s, p in none if p.endswith(('.jsonl', '.json', '.csv', '.tsv')) and s > 2**24]
print('large text records in none', len(jl), round(sum(s for s, _ in jl) / 2**30, 2), 'GiB raw')
