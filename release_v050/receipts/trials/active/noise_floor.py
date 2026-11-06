"""Frozen-versus-frozen noise floor: the 3 rank-0 identities that the ORIGINAL package and the EXT360 smoke each ran, on the original server, before any archive existed."""
import glob, json, os
from pathlib import Path
O = Path(os.environ['HOME']) / '_orig/runtime/publication'
def ad(root):
    out = {}
    for f in glob.glob(str(root) + '/runs/*/understanding/active_decisions.jsonl'):
        for l in open(f):
            if l.endswith('\n'):
                r = json.loads(l); out[(r['identity'], r['decision'])] = r
    return out
a = ad(O / 'bare_active_osg_ext360_20261011_r1/smoke_e1p1'); b = ad(O / 'bare_active_osg_e1p1_20261011_r1/e1p1')
ks = sorted(set(a) & set(b)); mx = 0.; md = 0.; same = 0
for k in ks:
    x, y = a[k], b[k]
    mx = max([mx] + [abs(p - q) for p, q in zip(x['native_ground'], y['native_ground']) if p is not None and q is not None])
    md = max([md] + [abs(p - q) for p, q in zip(x['native_decision'], y['native_decision'])])
    same += x['points_sha256'] == y['points_sha256']
print('frozen-vs-frozen decisions', len(ks), 'points sha same', same, 'max |native_ground diff|', mx, 'max |native_decision diff|', md)
