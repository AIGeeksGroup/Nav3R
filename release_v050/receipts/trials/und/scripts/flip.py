"""Exactly which score leaves differ in the one state that is not identical (nav3r_repro and nogate arms).  Runs inside sbx.sh."""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from cmp_und import walk, rows
W = os.environ['W']; O = os.environ['HOME'] + '/_orig'; FX = 'runtime/publication/bare_und_fixed_abl_ext360_20261019_r1'
PK = 'runtime/publication/bare_understanding_actual_clusters_ext360_20261011_r1'
A = '818bebb375e07585f9c91325087392df88c6e8a8fd76109371a75c3728a0444b'


def st(path):
    return {r['decision']: r for r in rows(path) if r['identity'] == A}[5]


pub = st(f'{O}/{PK}/scores_actual_r2/state_scores.jsonl')
for arm, fz in (('nav3r_repro', 'nav3r_repro_r1'), ('nogate', 'nogate_r1')):
    t = st(f'{W}/{FX}/arms/smoke_{arm}_trialund/scores/state_scores.jsonl'); f = st(f'{O}/{FX}/arms/{fz}/scores/state_scores.jsonl')
    print(arm, 'trial vs frozen arm:', [(p, x, y) for p, x, y in walk(t, f) if 'point_sets' not in p])
    print(arm, 'frozen arm vs published:', [(p, x, y) for p, x, y in walk(f, pub) if 'point_sets' not in p][:6])
print('direct replay vs published:', [(p, x, y) for p, x, y in walk(st(f'{W}/{PK}/trialund_replay2_r1/scores/state_scores.jsonl'), pub) if 'point_sets' not in p])
# how often does this happen on the whole frozen set?  frozen nav3r_repro vs frozen published, all 2040 states
a = {(r['identity'], r['decision']): r for r in rows(f'{O}/{FX}/arms/nav3r_repro_r1/scores/state_scores.jsonl')}
b = {(r['identity'], r['decision']): r for r in rows(f'{O}/{PK}/scores_actual_r2/state_scores.jsonl')}
same_n = sum(a[k]['point_point_n'] == b[k]['point_point_n'] for k in b)
m = lambda r: r['metrics']['0.1']['point']['category']['overlap']
same_o = sum(m(a[k]) == m(b[k]) for k in b)
sel = [k for k in b if b[k]['point_selected'] or a[k]['point_selected']]
print('frozen repro vs published: states', len(b), 'point_n equal', same_n, 'overlap@0.1 equal', same_o, 'selected states (either run)', len(sel), 'selected equal', sum(a[k]['point_selected'] == b[k]['point_selected'] for k in b),
      'max |overlap diff|', max(abs(m(a[k]) - m(b[k])) for k in b))
