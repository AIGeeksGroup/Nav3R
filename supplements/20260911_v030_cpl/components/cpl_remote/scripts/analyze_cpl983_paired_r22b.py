#!/usr/bin/env python3
"""Report both estimands with matched scene-cluster bootstrap; no outcome gates.

Exploratory supplementary statistics. Original preregistered analysis is unchanged.
Video integrity is reported separately and never fabricates a passed audit.
"""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from finalize_cpl983_r21 import CPL, OUT, now, write, sha
from analyze_cpl983 import METRICS, read_rows, merge_disjoint, exact_identity_set, summarize, paired_direction

def paired(treatment, control, seed):
    scenes = sorted({str(r['scene_id']) for r in treatment.values()})
    by_scene = defaultdict(list)
    episodes = []
    for identity in sorted(treatment):
        t, c = treatment[identity], control[identity]
        if t['scene_id'] != c['scene_id'] or t['episode_id'] != c['episode_id']:
            raise RuntimeError('pair mismatch')
        delta = [float(t[m]) - float(c[m]) for m in METRICS]
        by_scene[str(t['scene_id'])].append(delta)
        episodes.append({'identity_sha256': identity, 'scene_id': t['scene_id'], 'episode_id': t['episode_id'],
            'baseline': {m: c[m] for m in METRICS}, 'correct': {m: t[m] for m in METRICS}})
    totals = np.array([np.sum(by_scene[s], axis=0) for s in scenes])
    counts = np.array([len(by_scene[s]) for s in scenes])
    means = totals / counts[:, None]
    rng = np.random.default_rng(seed)
    micro, macro = [], []
    for _ in range(100):
        sample = rng.integers(0, len(scenes), (1000, len(scenes)))
        micro.append(totals[sample].sum(axis=1) / counts[sample].sum(axis=1)[:, None])
        macro.append(means[sample].mean(axis=1))
    micro_ci = np.quantile(np.concatenate(micro), [.025, .975], axis=0)
    macro_ci = np.quantile(np.concatenate(macro), [.025, .975], axis=0)
    metrics = {}
    for i, metric in enumerate(METRICS):
        metrics[metric] = {'delta_correct_minus_baseline_episode_weighted': float(totals[:, i].sum() / counts.sum()),
            'episode_weighted_scene_cluster_ci95': micro_ci[:, i].tolist(),
            'delta_correct_minus_baseline_scene_equal_weighted': float(means[:, i].mean()),
            'scene_equal_weighted_cluster_ci95': macro_ci[:, i].tolist(),
            'episode_benefit_direction': paired_direction(treatment, control, metric)}
    return {'episode_count': len(episodes), 'scene_count': len(scenes), 'bootstrap_samples': 100000,
        'bootstrap_seed': seed, 'metrics': metrics,
        'scene_deltas': [{'scene_id': s, 'count': int(counts[i]),
                         'correct_minus_baseline': dict(zip(METRICS, means[i].tolist()))} for i, s in enumerate(scenes)]}, episodes

def main():
    target = OUT / 'statistics_r22b'
    target.mkdir(exist_ok=False)
    fresh = {a: read_rows(OUT / 'fresh917' / a) for a in ('baseline', 'correct')}
    prior = {a: read_rows(OUT / 'prior66' / a) for a in ('baseline', 'correct')}
    full = {a: merge_disjoint(prior[a], fresh[a]) for a in fresh}
    expected = {x['identity_sha256'] for x in json.loads((CPL / 'selections/full_val36_all_valid.json').read_text())['episodes']}
    for arm in full:
        exact_identity_set(full[arm], expected, arm)
    result = {'schema': 'nav3r-cpl983-matched-estimand-statistics/r22', 'created_at': now(),
        'status': 'statistics_complete_video_audit_separate', 'source_manifest_sha256': sha(OUT / 'source_manifest.json'),
        'analysis_code_sha256': sha(Path(__file__)),
        'delta_convention': 'correct minus baseline; DTG/collision/path/steps lower is better',
        'interpretation': 'Full983 is descriptive union on all36 validation scenes; 917 is identity-fresh, not scene-fresh. Not a new untouched confirmatory split.',
        'metadata_erratum': 'r22b corrects only the r22 descriptive 0.10m inequality string to strict <; both computations use unchanged audited source metrics. Original r22 output retained.',
        'metric_semantics': {'success_010m': 'STOP required, DTG <0.10m', 'success_025m': 'MTU3D endpoint DTG<=0.25m; STOP not required'},
        'scopes': {}}
    for name, rows, seed in [('fresh917', fresh, 2026082401), ('full983', full, 2026082421)]:
        comparison, episodes = paired(rows['correct'], rows['baseline'], seed)
        result['scopes'][name] = {'summaries': {a: summarize(r) for a, r in rows.items()}, 'paired': comparison}
        write(target / (name + '_episode_pairs.json'), episodes)
    write(target / 'statistics.json', result)
    print(json.dumps({'status': result['status'], 'full983': result['scopes']['full983']['summaries']}))

if __name__ == '__main__':
    main()
