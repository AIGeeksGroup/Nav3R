"""Recompute Table II from the per-sequence records in the restored tree, and check the E4 tolerance gate on the one scene that ran."""
import json
import statistics as st

H = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju'
W = H + '/workspace/physbench_nav3r_objectnav_20260814'
T = H + '/trial/table2'
PUB = W + '/runtime/publication'
P = PUB + '/physbench_binary5_reproduction_20260912'
E = PUB + '/icra2027_v011_new_experiments_20260831/results/e4_confidence_archived_natural_references'
L = lambda p: json.load(open(p))
PAPER = {'HM3D raw_acc': (0.6485, 0.6289, 3.03), 'HM3D raw_comp': (1.0345, 1.0031, 3.03), 'HM3D metric_acc': (0.5029, 0.4964, 1.29),
         'HM3D metric_comp': (1.0682, 1.0422, 2.44), 'External raw_acc': (0.4831, 0.4658, 3.58), 'External raw_comp': (0.5215, 0.4971, 4.68)}
hm = {'bin': L(P + '/historical_metrics.json')['scenes'], 'nav': L(E + '/HM3D_metrics.json')['scenes'], 'ret': L(P + '/hm3d_eval_r1/HM3D/metrics.json')['scenes']}
ex = {'bin': L(P + '/historical_external_7scenes_metrics.json')['per_scene'] + L(P + '/historical_external_NRGBD_metrics.json')['per_scene'],
      'nav': L(E + '/7scenes_metrics.json')['per_scene'] + L(E + '/NRGBD_metrics.json')['per_scene'],
      'ret': L(P + '/external_eval_r1/7scenes/metrics.json')['per_scene'] + L(P + '/external_eval_r1/NRGBD/metrics.json')['per_scene']}
print(f"sequences HM3D {len(hm['nav'])} external {len(ex['nav'])}")
ok = True
for name, (pb, pn, pg) in PAPER.items():
    grp, k = name.split()
    rows = hm if grp == 'HM3D' else ex
    b, n, r = (st.mean(x[k] for x in rows[w]) for w in ('bin', 'nav', 'ret'))
    g = 100 * (b - n) / b
    gr = 100 * (r - n) / r
    match = round(b, 4) == pb and round(n, 4) == pn and round(g, 2) == pg
    ok &= match
    print(f'{name:18s} paper {pb:.4f} {pn:.4f} {pg:.2f}% | records {b:.6f} {n:.6f} {g:.3f}% match={match} | retrained-binary {r:.6f} rel-to-hist {100 * (r - b) / b:+.4f}% gain-if-retrained {gr:.3f}%')
print('all 12 values and 6 gains match:', ok)

tol = 0.001
run = L(T + '/nav3r_e4_natural_fullov/hm3d/HM3D/metrics.json')['scenes'][0]
ref = next(x for x in hm['nav'] if x['scene_id'] == run['scene_id'])
print('E4 gate on', run['scene_id'], 'tolerance', tol)
for k in ['raw_acc', 'raw_comp', 'metric_acc', 'metric_comp', 'raw_nc', 'metric_nc']:
    d = abs(run[k] - ref[k])
    print(f'  {k:12s} |d| {d:.6f} {"pass" if d <= tol else "FAIL"}')
# sign of the Nav3R vs Binary difference on this scene, against the Table II aggregate
for k in ['raw_acc', 'raw_comp', 'metric_acc', 'metric_comp']:
    rb = next(x for x in hm['bin'] if x['scene_id'] == run['scene_id'])[k]
    tb = L(T + '/binary_rebuilt_fullov/HM3D/metrics.json')['scenes'][0][k]
    print(f'  this scene {k:12s} frozen Binary {rb:.4f} frozen Nav3R {ref[k]:.4f} | trial Binary {tb:.4f} trial Nav3R {run[k]:.4f}')
wins = sum(a['raw_acc'] < b['raw_acc'] for a, b in zip(hm['nav'], hm['bin']))
print('Nav3R better than Binary on raw_acc in', wins, 'of', len(hm['nav']), 'HM3D scenes (frozen records)')
