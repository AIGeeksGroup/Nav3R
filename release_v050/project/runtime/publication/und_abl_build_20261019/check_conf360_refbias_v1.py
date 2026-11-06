"""Read-only: size of the cross-route reference-set artifact in the CONF360 primary (X-last ref category overlap @0.1).
Split primary pairs by whether the e1p1 route ever selected a point answer; report mean per-pair difference and the
share of the total. Also the reference-size ratio on identical last states.  Usage: check_conf360_refbias_v1.py"""
import collections, sys
import numpy as np
sys.path.insert(0, '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/active_redesign_20261012')
import analyze_active_ref_v1 as A
D = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_active_osg_conf360_20261012_r1/ref_scores_r1'
by = A.load(D)
ids = sorted({i for a, i in by if a == 'E1'} & {i for a, i in by if a == 'e1p1'})
v = lambda r, w='deployed': A.v_ref(r, w, 'category', 'overlap', '0.1')
grp = collections.defaultdict(list); ratio = []; scenes = {}
for i in ids:
    ea = [r for r in by[('E1', i)] if r['last_natural_decision'] and r['visible_ref']]
    eb = [r for r in by[('e1p1', i)] if r['last_natural_decision'] and r['visible_ref']]
    if not ea or not eb: continue
    sel = any(r['point_selected'] for r in by[('e1p1', i)])
    d = np.mean([v(r) for r in eb]) - np.mean([v(r) for r in ea])
    # same-state counterpart on the e1p1 route: native (MTU3D) vs deployed with the e1p1 reference
    ss = np.mean([v(r) for r in eb]) - np.mean([v(r, 'native') for r in eb])
    grp['sel' if sel else 'nosel'].append((d, ss)); scenes[i] = ea[0]['scene']
    a, b = ea[-1], eb[-1]
    if (a['decision'], a['step']) == (b['decision'], b['step']) and a['reference_n'] and b['reference_n']:
        ratio.append(b['reference_n'] / a['reference_n'])
n = sum(len(x) for x in grp.values())
for k, x in grp.items():
    x = np.asarray(x)
    print('%-5s n=%3d  cross-route mean %+.2f pp (sum share %+.2f pp of primary)  same-state mean %+.2f pp' % (k, len(x), 100 * x[:, 0].mean(), 100 * x[:, 0].sum() / n, 100 * x[:, 1].mean()))
allx = np.concatenate([np.asarray(x) for x in grp.values()])
print('primary recomputed: %+.2f pp over n=%d' % (100 * allx[:, 0].mean(), n))
r = np.asarray(ratio); print('reference_n ratio e1p1/E1 at identical last states: median %.3f, mean %.3f, frac>1 %.2f, n=%d' % (np.median(r), r.mean(), (r > 1).mean(), len(r)))
