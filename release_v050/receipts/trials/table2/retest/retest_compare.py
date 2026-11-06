"""Compare trial metrics with the frozen per-sequence records. Reads records from the restored tree only."""
import json
import os
import sys

H = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju'
W = H + '/workspace/physbench_nav3r_objectnav_20260814'
T = H + '/trial/table2/retest'
PUB = W + '/runtime/publication'
P = PUB + '/physbench_binary5_reproduction_20260912'
S = PUB + '/nav3r_v030_supplement_20260911'
E = PUB + '/icra2027_v011_new_experiments_20260831'
SCENE = 'hm3d-QHhQZWdMpGJ'
KEYS = ['raw_acc', 'raw_comp', 'metric_acc', 'metric_comp', 'raw_nc', 'metric_nc', 'acc', 'comp']


def row(path, scene=SCENE):
    d = json.load(open(path))
    return next(r for r in d['scenes'] if r['scene_id'] == scene), d


REF = {
    'nav3r_archived_July (Table II source)': E + '/results/e4_confidence_archived_natural_references/HM3D_metrics.json',
    'nav3r_r3_Sep12 (supplement single-scene rerun)': S + '/reconstruction_single_r3_20260912/evaluation/HM3D/metrics.json',
    'binary_historical_a8150018 (Table II source, weights lost)': P + '/historical_metrics.json',
    'binary_retrained_hm3d_eval_r1 (same weights as this trial)': P + '/hm3d_eval_r1/HM3D/metrics.json',
}
RUNS = sys.argv[1:]   # name=relative metrics path, in trial folder
PLAN = {
    'nav3r_r3_recipe': ['nav3r_r3_Sep12 (supplement single-scene rerun)', 'nav3r_archived_July (Table II source)'],
    'nav3r_e4_natural': ['nav3r_archived_July (Table II source)', 'nav3r_r3_Sep12 (supplement single-scene rerun)'],
    'binary_rebuilt': ['binary_retrained_hm3d_eval_r1 (same weights as this trial)', 'binary_historical_a8150018 (Table II source, weights lost)'],
}
result = {}
for spec in RUNS:
    name, rel = spec.split('=', 1)
    p = os.path.join(T, rel)
    r, d = row(p)
    entry = {'metrics_file': p, 'num_views': r['num_views'], 'loaded_hint_gate': d.get('loaded_hint_gate'), 'runtime_seconds': r.get('runtime_seconds'),
             'peak_gpu_memory_mb': r.get('peak_gpu_memory_mb'), 'reproduced': {k: r[k] for k in KEYS}, 'vs': {}}
    print(f"\n=== {name}  views={r['num_views']} gate={d.get('loaded_hint_gate')}")
    for ref in PLAN[name.split('@')[0]]:
        q, dq = row(REF[ref])
        cmp = {k: {'frozen': q[k], 'reproduced': r[k], 'abs_diff': abs(r[k] - q[k]), 'rel_pct': 100 * (r[k] - q[k]) / q[k]} for k in KEYS}
        allnum = [k for k in r if isinstance(r[k], (int, float)) and k in q and isinstance(q[k], (int, float)) and k not in ('runtime_seconds', 'peak_gpu_memory_mb')]
        exact = [k for k in allnum if r[k] == q[k]]
        entry['vs'][ref] = {'metrics': cmp, 'max_abs_diff_8keys': max(c['abs_diff'] for c in cmp.values()), 'identical_8keys': all(r[k] == q[k] for k in KEYS),
                            'numeric_fields_total': len(allnum), 'numeric_fields_bit_identical': len(exact), 'gate_frozen': dq.get('loaded_hint_gate')}
        print(f"  vs {ref}: identical(8)={entry['vs'][ref]['identical_8keys']} max|d|={entry['vs'][ref]['max_abs_diff_8keys']:.3e} bit-identical numeric fields {len(exact)}/{len(allnum)}")
        for k in KEYS:
            c = cmp[k]
            print(f"    {k:12s} frozen {c['frozen']:.8f}  run {c['reproduced']:.8f}  |d| {c['abs_diff']:.3e}  rel {c['rel_pct']:+.4f}%")
    result[name] = entry
json.dump(result, open(T + '/compare.json', 'w'), indent=1)
