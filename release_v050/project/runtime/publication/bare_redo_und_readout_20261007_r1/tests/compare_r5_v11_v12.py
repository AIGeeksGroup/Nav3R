"""regression: every v1.1 field of the R5 v1.2 rows equals the production R5 v1.1 rows of the same states (the v1.2 additions
must not change the original-prereg arms).  Prints only equality counts.  Usage: compare_r5_v11_v12.py <r5 v1.1 rows> <r5 v1.2 rows> <out json>"""
import json, sys
from pathlib import Path

a = {r['key']: r for r in (json.loads(l) for l in open(sys.argv[1]))}
b = {r['key']: r for r in (json.loads(l) for l in open(sys.argv[2]))}
keys = sorted(set(b))
diff = []
for k in keys:
    x, y = a.get(k), b[k]
    if x is None:
        diff.append((k[:20], 'missing in v1.1')); continue
    for f in ('raw_arg', 'id_arg', 'rule_d', 'p_raw', 'positives_by_rule', 'observed_target', 'observed_target_mtu3d_input_only', 'policies'):
        if x[f] != y[f]:
            diff.append((k[:20], f))
    for rn, rx in x['rules'].items():
        ry = {kk: vv for kk, vv in y['rules'][rn].items() if not kk.startswith('rawP1e1_ok')}
        if rx != ry:
            diff.append((k[:20], 'rules:' + rn))
    for pol, ex in x['p1_exclusion'].items():
        if y['p1_exclusion'][pol] != ex:
            diff.append((k[:20], 'p1_exclusion:' + pol))
rep = dict(states_v12=len(keys), compared=sum(1 for k in keys if k in a), n_diff=len(diff), diff=diff[:20], ok=not diff and bool(keys))
Path(sys.argv[3]).write_text(json.dumps(rep, indent=1))
print(json.dumps(rep))
sys.exit(0 if rep['ok'] else 1)
