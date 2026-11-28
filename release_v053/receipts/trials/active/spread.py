"""Run-to-run spread of the Nav3R arm: frozen run and the repeats, per decision.  Reads the recorder rows; frozen from $HOME/_orig."""
import json, os
from pathlib import Path
HOME = Path(os.environ['HOME']); PK = 'runtime/publication/bare_active_osg_conf360_20261012_r1'
W = HOME / 'workspace/physbench_nav3r_objectnav_20260814'; O = HOME / '_orig'
sel = json.loads((O / PK / 'selection360.json').read_text())['episodes']
runs = {96: [('frozen', O / PK / 'e1p1/runs/chunk_096'), ('a', W / PK / 'e1p1/runs/trial_active_a'), ('c', W / PK / 'e1p1/runs/trial_active_c')],
        351: [('frozen', O / PK / 'e1p1/runs/chunk_351'), ('a', W / PK / 'e1p1/runs/trial_active_a'), ('b', W / PK / 'e1p1/runs/trial_active_b'), ('c', W / PK / 'e1p1/runs/trial_active_c')]}
for i, rr in runs.items():
    ident = sel[i]['identity_sha256']; print('idx', i, ident[:12])
    tab = {}
    for name, d in rr:
        for l in (d / 'understanding/active_decisions.jsonl').read_text().splitlines():
            r = json.loads(l)
            if r['identity'] == ident: tab.setdefault(r['decision'], {})[name] = (r['selected_n'], r['points_sha256'][:8])
    for k in sorted(tab): print('  decision', k, tab[k], 'distinct', len({v[1] for v in tab[k].values()}))
