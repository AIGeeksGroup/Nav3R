"""Read-only feasibility check for the understanding-ablation plan: in CONF360, do e1p1 episodes whose route never
selected a point answer give exactly the E1 X-last primary value?  Also: is 'no point selected on the route' implied by
'no insertion in the closed loop'?  Usage: check_conf360_noins_v1.py"""
import collections, json, sys
sys.path.insert(0, '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/active_redesign_20261012')
import analyze_active_ref_v1 as A

D = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_active_osg_conf360_20261012_r1/ref_scores_r1'
by = A.load(D)
r0 = next(iter(by.values()))[0]
print('row keys:', sorted(r0.keys()))
ids = sorted({i for a, i in by if a == 'E1'} & {i for a, i in by if a == 'e1p1'})
v = lambda r: A.v_ref(r, 'deployed', 'category', 'overlap', '0.1')
sel_keys = [k for k in r0 if 'select' in k or 'insert' in k or 'point' in k]
print('selection-like keys:', sel_keys)
stats = collections.Counter(); diffs = []
for i in ids:
    ea = [r for r in by[('E1', i)] if r['last_natural_decision'] and r['visible_ref']]
    eb = [r for r in by[('e1p1', i)] if r['last_natural_decision'] and r['visible_ref']]
    allb = by[('e1p1', i)]
    anysel = any(any(bool(r.get(k)) for k in sel_keys if isinstance(r.get(k), (bool, int))) for r in allb)
    if not ea or not eb: stats['not_in_primary'] += 1; continue
    fa = sum(v(r) for r in ea) / len(ea); fb = sum(v(r) for r in eb) / len(eb)
    tag = 'sel' if anysel else 'nosel'
    stats[tag] += 1; stats[tag + ('_equal' if abs(fa - fb) < 1e-9 else '_differ')] += 1
    if tag == 'nosel' and abs(fa - fb) >= 1e-9: diffs.append((i[:8], round(fa, 4), round(fb, 4), len(ea), len(eb)))
print(dict(stats))
print('nosel but differ (first 20):', diffs[:20])

# where do no-selection differences come from: same last state (decision, step)? same source points?
c = collections.Counter()
for i in ids:
    ea = [r for r in by[('E1', i)] if r['last_natural_decision']]
    eb = [r for r in by[('e1p1', i)] if r['last_natural_decision']]
    if not ea or not eb or any(r['point_selected'] for r in by[('e1p1', i)]): continue
    a, b = ea[-1], eb[-1]
    same_state = (a['decision'], a['step']) == (b['decision'], b['step'])
    same_pts = a['source_points_sha256'] == b['source_points_sha256']
    same_refn = a['reference_n'] == b['reference_n']
    c[(same_state, same_pts, same_refn)] += 1
print('nosel episodes (same_state, same_source_points, same_reference_n):', dict(c))
