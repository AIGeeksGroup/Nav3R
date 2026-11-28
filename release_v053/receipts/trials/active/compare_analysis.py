"""Frozen analysis JSONs (from the ORIGINAL tree) versus the analyses recomputed from the restored score files."""
import hashlib, json, os, sys
from pathlib import Path
HOME = Path(os.environ['HOME']); O = HOME / '_orig/runtime/publication'; T = HOME / 'trial/active'
def leaves(a, b, p, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            q = p + '.' + str(k)
            if k not in a or k not in b: out.append((q, 'key only on one side')); continue
            leaves(a[k], b[k], q, out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)): leaves(x, y, p + '[%d]' % i, out)
    else:
        out.append((p, None) if a == b else (p, (a, b)))
for name, fz, rc in (('CONF360', O / 'bare_active_osg_conf360_20261012_r1/ANALYSIS_CONF360_PRIMARY.json', T / 'ANALYSIS_CONF360_RECOMPUTED.json'),
                     ('UND-ABL', O / 'bare_active_und_abl_conf360_20261019_r1/ANALYSIS_UND_ABL_CONF360.json', T / 'ANALYSIS_UND_ABL_TRIAL_RECOMPUTED.json')):
    if not rc.exists(): print(name, 'recomputed file absent'); continue
    a = json.loads(fz.read_text()); b = json.loads(rc.read_text()); L = []; leaves(a, b, '', L)
    diff = [x for x in L if x[1] is not None]
    print(name, 'leaves', len(L), 'differing', len(diff), 'file sha same', hashlib.sha256(fz.read_bytes()).hexdigest() == hashlib.sha256(rc.read_bytes()).hexdigest())
    for x in diff[:15]: print('   ', x[0], repr(x[1])[:200])
    if name == 'CONF360':
        p = b['primary']; print('   primary n', p['n'], 'diff pp', round(100 * p['difference'], 2), 'ci', [round(100 * v, 2) for v in p['ci95']], 'p', p['signflip_p'])
    else:
        print('   self_test', b['self_test']['passed'], b['self_test']['reproduced_primary'])
        for k, t in b.get('primary_table', {}).items():
            print('   ', k, 'n', t['n'], 'Nav3R-X', t['nav3r_minus_x_pp'], t['ci95_pp'], 'X-MTU3D', t['x_minus_mtu3d_pp'], t['x_minus_mtu3d_ci95_pp'])
