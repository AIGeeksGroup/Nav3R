"""Per-sequence comparison with the September and July records, then Table II recomputed from the new runs."""
import json
import statistics as st

H = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju'
W = H + '/workspace/physbench_nav3r_objectnav_20260814'
T = H + '/trial/table2/full'
PUB = W + '/runtime/publication'
P = PUB + '/physbench_binary5_reproduction_20260912'
S = PUB + '/nav3r_v030_supplement_20260911'
E = PUB + '/icra2027_v011_new_experiments_20260831/results/e4_confidence_archived_natural_references'
KEYS = ['raw_acc', 'raw_comp', 'metric_acc', 'metric_comp', 'raw_nc', 'metric_nc', 'acc', 'comp']
TABLE = ['raw_acc', 'raw_comp', 'metric_acc', 'metric_comp']
PAPER = [('HM3D', 'raw_acc', 0.6485, 0.6289, 3.03), ('HM3D', 'raw_comp', 1.0345, 1.0031, 3.03), ('HM3D', 'metric_acc', 0.5029, 0.4964, 1.29),
         ('HM3D', 'metric_comp', 1.0682, 1.0422, 2.44), ('External', 'raw_acc', 0.4831, 0.4658, 3.58), ('External', 'raw_comp', 0.5215, 0.4971, 4.68)]
L = lambda p: json.load(open(p))


def load(hm, s7, nr):
    rows = {}
    for r in L(hm)['scenes']:
        rows[('HM3D', r['scene_id'])] = r
    for g, p in (('7scenes', s7), ('NRGBD', nr)):
        for r in L(p)['per_scene']:
            rows[(g, r['scene_id'])] = r
    return rows


def timing(k):
    return any(x in k for x in ('runtime', 'seconds', 'peak_gpu', 'per_second', 'wall_clock'))


def compare(new, old, label):
    assert new.keys() == old.keys(), (label, sorted(set(new) ^ set(old))[:5])
    out = {'label': label, 'sequences': len(new), 'identical_sequences': 0, 'numeric_fields': 0, 'fields_identical': 0, 'per_group': {}, 'not_identical': []}
    for key, r in new.items():
        q = old[key]
        nums = [k for k in r if isinstance(r[k], (int, float)) and not isinstance(r[k], bool) and isinstance(q.get(k), (int, float)) and not timing(k)]
        same = [k for k in nums if r[k] == q[k]]
        out['numeric_fields'] += len(nums)
        out['fields_identical'] += len(same)
        full = len(same) == len(nums) and r['num_views'] == q['num_views']
        out['identical_sequences'] += full
        if not full:
            out['not_identical'].append('/'.join(key))
        g = out['per_group'].setdefault(key[0], {'n': 0, 'max_abs': {k: 0.0 for k in KEYS}, 'max_rel_pct': {k: 0.0 for k in KEYS}})
        g['n'] += 1
        for k in KEYS:
            d = abs(r[k] - q[k])
            g['max_abs'][k] = max(g['max_abs'][k], d)
            g['max_rel_pct'][k] = max(g['max_rel_pct'][k], 100 * d / abs(q[k]) if q[k] else 0)
    return out


def means(rows, group):
    sel = [r for k, r in rows.items() if (k[0] == 'HM3D') == (group == 'HM3D')]
    return {k: st.mean(r[k] for r in sel) for k in KEYS}, len(sel)


new_nav = load(T + '/primary/nav3r/hm3d/HM3D/metrics.json', T + '/primary/nav3r/external/7scenes/metrics.json', T + '/primary/nav3r/external/NRGBD/metrics.json')
new_bin = load(T + '/primary/binary/hm3d/HM3D/metrics.json', T + '/primary/binary/external/7scenes/metrics.json', T + '/primary/binary/external/NRGBD/metrics.json')
sep_bin = load(P + '/hm3d_eval_r1/HM3D/metrics.json', P + '/external_eval_r1/7scenes/metrics.json', P + '/external_eval_r1/NRGBD/metrics.json')
jul_bin = load(P + '/historical_metrics.json', P + '/historical_external_7scenes_metrics.json', P + '/historical_external_NRGBD_metrics.json')
jul_nav = load(E + '/HM3D_metrics.json', E + '/7scenes_metrics.json', E + '/NRGBD_metrics.json')

res = {'comparisons': [compare(new_bin, sep_bin, 'Binary new vs September full run (same weights)'), compare(new_bin, jul_bin, 'Binary new vs July records (lost weights)'),
                       compare(new_nav, jul_nav, 'Nav3R new vs July records (same weights)')]}
r3 = L(S + '/reconstruction_single_r3_20260912/evaluation/HM3D/metrics.json')['scenes'][0]
res['nav3r_vs_sep12_single_scene_identical'] = all(new_nav[('HM3D', r3['scene_id'])][k] == r3[k] for k in KEYS)
for c in res['comparisons']:
    print(f"\n{c['label']}: {c['sequences']} sequences, identical {c['identical_sequences']}, numeric fields identical {c['fields_identical']}/{c['numeric_fields']}")
    for g, v in c['per_group'].items():
        print(f"  {g:8s} n={v['n']:2d} max|d| " + ' '.join(f"{k}={v['max_abs'][k]:.2e}" for k in TABLE) + ' | max rel% ' + ' '.join(f"{v['max_rel_pct'][k]:.2f}" for k in TABLE))
    if 0 < len(c['not_identical']) < 34 and c['identical_sequences'] > 0:
        print('  not identical:', c['not_identical'][:12])
print('\nNav3R new vs Sep 12 single-scene record, 8 metrics identical:', res['nav3r_vs_sep12_single_scene_identical'])

print('\nTable II: printed vs July records vs new runs')
rows = []
for grp, k, pb, pn, pg in PAPER:
    nb, n = means(new_bin, grp)
    nn, _ = means(new_nav, grp)
    jb, _ = means(jul_bin, grp)
    jn, _ = means(jul_nav, grp)
    g_new = 100 * (nb[k] - nn[k]) / nb[k]
    g_jul = 100 * (jb[k] - jn[k]) / jb[k]
    sel = [key for key in new_nav if (key[0] == 'HM3D') == (grp == 'HM3D')]
    win_new = sum(new_nav[s][k] < new_bin[s][k] for s in sel)
    win_jul = sum(jul_nav[s][k] < jul_bin[s][k] for s in sel)
    row = {'data': grp, 'metric': k, 'n': n, 'printed_binary': pb, 'printed_nav3r': pn, 'printed_gain': pg, 'july_binary': jb[k], 'july_nav3r': jn[k], 'july_gain': g_jul,
           'new_binary': nb[k], 'new_nav3r': nn[k], 'new_gain': g_new, 'binary_rel_change_pct': 100 * (nb[k] - jb[k]) / jb[k], 'nav3r_rel_change_pct': 100 * (nn[k] - jn[k]) / jn[k],
           'seq_nav3r_better_new': win_new, 'seq_nav3r_better_july': win_jul, 'printed_matches_new_at_4dp': round(nb[k], 4) == pb and round(nn[k], 4) == pn, 'gain_sign_same': (g_new > 0) == (pg > 0)}
    rows.append(row)
    print(f"{grp:8s} {k:11s} printed {pb:.4f} {pn:.4f} {pg:.2f}% | new {nb[k]:.6f} {nn[k]:.6f} {g_new:.3f}% | dBin {row['binary_rel_change_pct']:+.3f}% dNav {row['nav3r_rel_change_pct']:+.3f}% | Nav3R better {win_new}/{n} (July {win_jul}/{n})")
res['table2'] = rows
print('all gains positive in new runs:', all(r['new_gain'] > 0 for r in rows))
hm = [r['new_gain'] for r in rows if r['data'] == 'HM3D']
ex = [r['new_gain'] for r in rows if r['data'] == 'External']
print(f'new gain range HM3D {min(hm):.2f} to {max(hm):.2f}%, External {min(ex):.2f} to {max(ex):.2f}% (printed 1.29 to 3.03, 3.58 to 4.68)')
res['run_config'] = {}
for name, path, ref, skip in (('binary_hm3d', T + '/primary/binary/hm3d/HM3D/run_config.json', P + '/historical_eval_config.json', {'data_root', 'weights', 'output_dir', 'device', 'scene_list_file', 'mvsplat_ckpt', 'mvsplat_encoder_cfg', 'geometry_camera_mode'}),
                              ('binary_external', T + '/primary/binary/external/run_config.json', P + '/historical_external_config.json', {'weights', 'output_dir', 'device', 'external_manifest', 'root_7scenes', 'root_nrgbd', 'mvsplat_ckpt', 'mvsplat_encoder_cfg', 'weights_sha256', 'program_started_unix'})):
    a, b = L(path), L(ref)
    res['run_config'][name] = {k: [v, a.get(k)] for k, v in b.items() if k not in skip and a.get(k) != v}
print('Binary protocol mismatches vs saved configs:', res['run_config'])
json.dump(res, open(T + '/compare_full.json', 'w'), indent=1)
