import glob, json, statistics as st, sys
W, F = sys.argv[1:3]; P = W + '/runtime/publication/'
B = P + 'physbench_binary5_reproduction_20260912/'; E = P + 'icra2027_v011_new_experiments_20260831/results/e4_confidence_archived_natural_references/'
def rows(*ps):
    o = {}
    for p in ps:
        d = json.load(open(p))
        for r in d.get('scenes') or d.get('per_scene'):
            o[r['scene_id']] = r
    return o
jb = rows(*sorted(glob.glob(B + 'historical_external*metrics.json'))); jn = rows(E + '7scenes_metrics.json', E + 'NRGBD_metrics.json')
nb = rows(F + '/primary/binary/external/7scenes/metrics.json', F + '/primary/binary/external/NRGBD/metrics.json')
nn = rows(F + '/primary/nav3r/external/7scenes/metrics.json', F + '/primary/nav3r/external/NRGBD/metrics.json')
d = sorted(((nn[k]['acc'] - jn[k]['acc'], k) for k in nn), reverse=True)
print('nav3r acc new-july: top', [(round(a, 3), k[:24]) for a, k in d[:6]])
print('median change', round(st.median(a for a, _ in d), 5), 'n |change|>0.01', sum(1 for a, _ in d if abs(a) > 0.01))
e = sorted(((nb[k]['acc'] - jb[k]['acc'], k) for k in nb), reverse=True)
print('binary acc new-july: top', [(round(a, 3), k[:24]) for a, k in e[:4]])
k = d[0][1]
print('top sequence', k, {x: (round(jn[k][x], 4), round(nn[k][x], 4)) for x in ('raw_acc', 'metric_acc', 'acc', 'comp') if x in nn[k]})
print('keys near acc', [x for x in nn[k] if 'icp' in x.lower() or 'align' in x.lower()][:10])
others = [a for a, _ in d[1:]]
drop = (sum(nn[q]['acc'] for q in nn if q != k) / 26, sum(nb[q]['acc'] for q in nb if q != k) / 26)
print('without top sequence: nav3r', round(drop[0], 4), 'binary', round(drop[1], 4), f'gain {100*(drop[1]-drop[0])/drop[1]:.2f}%')
