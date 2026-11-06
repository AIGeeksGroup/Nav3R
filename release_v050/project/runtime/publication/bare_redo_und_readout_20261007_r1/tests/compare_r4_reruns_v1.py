"""Two R4 runs of the same inputs: map / package sha must be identical (deterministic replay); proposals may differ only
through PTv3 encoder nondeterminism (reported, not asserted).  Usage: compare_r4_reruns_v1.py <r4 dir A> <r4 dir B> <out json>"""
import json, sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import und_readout_common as U  # noqa: E402

_, sa, _, _ = U.load_r4(sys.argv[1]); _, sb, _, _ = U.load_r4(sys.argv[2])
rep = dict(keys_equal=sorted(sa) == sorted(sb), states=len(sa), map_sha_equal=0, package_sha_equal=0, same_clusters=0, same_reason=0, q_max_abs_diff=0.0,
           n_points_equal=0, details=[])
for k in sorted(set(sa) & set(sb)):
    a, b = sa[k], sb[k]
    rep['map_sha_equal'] += int(a.get('map_sha256') == b.get('map_sha256'))
    rep['package_sha_equal'] += int(a.get('package_sha256') == b.get('package_sha256'))
    ca = [(p['n'], round(p['mean_p'], 4)) for p in a['proposals']]; cb = [(p['n'], round(p['mean_p'], 4)) for p in b['proposals']]
    rep['same_clusters'] += int(ca == cb); rep['same_reason'] += int(a['reason'] == b['reason']); rep['n_points_equal'] += int(a.get('n_points') == b.get('n_points'))
    if len(ca) == len(cb) and a['proposals']:  # PTv3 nondeterminism: compare by rank (cluster sizes may differ by a few points)
        rep['q_max_abs_diff'] = max(rep['q_max_abs_diff'], max(abs(p['q'] - q['q']) for p, q in zip(a['proposals'], b['proposals'])))
        rep['n_max_abs_diff'] = max(rep.get('n_max_abs_diff', 0), max(abs(p['n'] - q['n']) for p, q in zip(a['proposals'], b['proposals'])))
    rep['details'].append(dict(key=f'{k[0][:12]}:{k[1]}:{k[2]}', clusters_a=len(ca), clusters_b=len(cb), best_q=[a.get('best_q'), b.get('best_q')], reason=[a['reason'], b['reason']]))
rep['ok'] = rep['keys_equal'] and rep['map_sha_equal'] == rep['package_sha_equal'] == rep['states']
Path(sys.argv[3]).write_text(json.dumps(rep, indent=1))
print(json.dumps({k: v for k, v in rep.items() if k != 'details'}))
sys.exit(0 if rep['ok'] else 1)
