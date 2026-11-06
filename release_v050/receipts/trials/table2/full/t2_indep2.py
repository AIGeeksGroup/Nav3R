"""Independent means and gains from raw metrics.json."""
import json, re, sys
F = sys.argv[1] + '/primary'
def L(m, p):
    d = json.load(open(f'{F}/{m}/{p}/metrics.json'))
    return d['scenes'] if 'scenes' in d else d['per_scene']
H = {m: L(m, 'hm3d/HM3D') for m in ('binary', 'nav3r')}
X = {m: L(m, 'external/7scenes') + L(m, 'external/NRGBD') for m in ('binary', 'nav3r')}
print('sequences', len(H['nav3r']), len(X['nav3r']), [len(L('nav3r', 'external/' + d)) for d in ('7scenes', 'NRGBD')])
ks = [k for k in H['nav3r'][0] if re.search(r'acc|comp', k, re.I) and isinstance(H['nav3r'][0][k], float)]
print('keys', ks[:14])
kx = [k for k in X['nav3r'][0] if re.search(r'acc|comp', k, re.I) and isinstance(X['nav3r'][0][k], float)]
print('ext keys', kx[:10])
mean = lambda rows, k: sum(r[k] for r in rows) / len(rows)
for name, rows, keys in (('HM3D', H, ks), ('EXT', X, kx)):
    for k in keys:
        if 'med' in k.lower():
            continue
        b, n = mean(rows['binary'], k), mean(rows['nav3r'], k)
        win = sum(1 for u, v in zip(rows['binary'], rows['nav3r']) if v[k] < u[k])
        print(f'{name:5s} {k:26s} binary {b:.4f} nav3r {n:.4f} gain {100*(b-n)/b:.2f}% wins {win}/{len(rows["nav3r"])}')
