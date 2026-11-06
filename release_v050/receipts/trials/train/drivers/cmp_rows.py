"""compare trial stream rows with the frozen rows (same identities): decision rows and cluster rows, numeric max-abs diffs."""
import json, sys
from pathlib import Path
import numpy as np
mine, frozen = Path(sys.argv[1]), Path(sys.argv[2])
out = dict(episodes={}, totals={})
EXACT_DEC = ('n_real', 'real_idx', 'best_raw_logit', 'real_logits', 'n_map', 'm5_sha', 'n_points', 'n_protected_before', 'n_protected_after', 'n_above_tau', 'n_clusters_all', 'n_clusters_kept', 'reason', 'target_pts', 'rollbacks', 'has_cloud', 'gt_available', 'goal', 'partition')
cnt = dict(dec=0, dec_all_equal=0, clusters_mine=0, clusters_frozen=0, cluster_keys_equal=0, m5_sha_equal=0, cfeat_bitexact=0)
worst = dict(mean_p=0.0, hand=0.0, center=0.0, cfeat=0.0, p_max=0.0, purity=0.0)
fields_diff = {}
for e in sorted(p.name for p in (mine / 'episodes').iterdir() if not p.name.startswith('.')):
    a, b = mine / 'episodes' / e, frozen / 'episodes' / e
    da = {json.loads(l)['key']: json.loads(l) for l in open(a / 'decisions.jsonl')}; db = {json.loads(l)['key']: json.loads(l) for l in open(b / 'decisions.jsonl')}
    assert set(da) == set(db), ('decision keys differ', e[:12], len(da), len(db))
    ca = [json.loads(l) for l in open(a / 'clusters.jsonl')]; cb = [json.loads(l) for l in open(b / 'clusters.jsonl')]
    Fa, Fb = np.load(a / 'cfeat.npy'), np.load(b / 'cfeat.npy')
    for k in sorted(da):
        x, y = da[k], db[k]; cnt['dec'] += 1; ok = True
        for f in EXACT_DEC:
            if x.get(f) != y.get(f):
                ok = False; fields_diff[f] = fields_diff.get(f, 0) + 1
        cnt['dec_all_equal'] += ok; cnt['m5_sha_equal'] += x.get('m5_sha') == y.get('m5_sha')
        if x.get('p_max') is not None and y.get('p_max') is not None: worst['p_max'] = max(worst['p_max'], abs(x['p_max'] - y['p_max']))
    ia = {(r['key'], r['rank']): r for r in ca}; ib = {(r['key'], r['rank']): r for r in cb}
    cnt['clusters_mine'] += len(ca); cnt['clusters_frozen'] += len(cb); both = sorted(set(ia) & set(ib)); cnt['cluster_keys_equal'] += len(both)
    for k in both:
        x, y = ia[k], ib[k]
        if x['n'] != y['n']: fields_diff['cluster_n'] = fields_diff.get('cluster_n', 0) + 1; continue
        worst['mean_p'] = max(worst['mean_p'], abs(x['mean_p'] - y['mean_p'])); worst['hand'] = max(worst['hand'], float(np.abs(np.array(x['hand']) - np.array(y['hand'])).max()))
        worst['center'] = max(worst['center'], float(np.abs(np.array(x['center']) - np.array(y['center'])).max())); worst['purity'] = max(worst['purity'], abs(x['purity_target'] - y['purity_target']))
        d = float(np.abs(Fa[x['cfeat_row']] - Fb[y['cfeat_row']]).max()); worst['cfeat'] = max(worst['cfeat'], d); cnt['cfeat_bitexact'] += d == 0.0
    out['episodes'][e[:12]] = dict(decisions=len(da), clusters_mine=len(ca), clusters_frozen=len(cb))
out['totals'] = cnt; out['worst_abs_diff'] = worst; out['fields_with_diffs'] = fields_diff
print(json.dumps(out, indent=1))
