#!/usr/bin/env python3
"""Secondary STOP-aligned analysis of the frozen 10-condition matched66 panel."""
import json
import math
from pathlib import Path
from collections import defaultdict
import numpy as np
from finalize_cpl983_r21 import ROOT, CPL, now, sha, write

LABELS = ('baseline', 'correct', 'coordinate', 'raw_rgbd', 'ptv3_zero',
          'semantic_zero', 'semantic_shuffle', 'wrong_scene_1', 'wrong_scene_2', 'wrong_scene_3')
METRICS = ('stop_sr025', 'stop_spl025', 'soft_spl', 'final_dtg_m')

def measure(row):
    if type(row.get('stop_called')) is not bool:
        raise ValueError('STOP missing or not a JSON boolean; never impute false')
    d, initial, length = (float(row[k]) for k in ('final_dtg_m', 'initial_dtg_m', 'path_length_m'))
    if not all(math.isfinite(x) and x >= 0 for x in (d, initial, length)):
        raise ValueError('invalid distance/path')
    efficiency = initial / max(initial, length, 1e-8)
    stop_success = float(row['stop_called'] and d <= .25)
    endpoint = float(d <= .25)
    if not (row['success_025m'] == endpoint and math.isclose(float(row['spl_025m']), endpoint * efficiency, abs_tol=1e-7)):
        raise ValueError('old endpoint metric does not reproduce')
    actions = row.get('action_trace')
    if not actions or any('action' not in x for x in actions):
        raise ValueError('canonical action trace missing')
    stop_in_trace = any(str(x['action']).upper() == 'STOP' for x in actions)
    if stop_in_trace != row['stop_called']:
        raise ValueError('STOP field and action trace disagree')
    soft = float(row['soft_spl'])
    if not math.isfinite(soft):
        raise ValueError('nonfinite SoftSPL')
    return [stop_success, stop_success * efficiency, soft, d]

def comparison(treatment, control, scene_indices, choices):
    delta = treatment - control
    sums = np.array([delta[idx].sum(axis=0) for idx in scene_indices])
    counts = np.array([len(idx) for idx in scene_indices])
    scene_means = sums / counts[:, None]
    micro = sums[choices].sum(axis=1) / counts[choices].sum(axis=1)[:, None]
    macro = scene_means[choices].mean(axis=1)
    ci_micro = np.quantile(micro, [.025, .975], axis=0)
    ci_macro = np.quantile(macro, [.025, .975], axis=0)
    return {metric: {'correct_minus_control': float(delta[:, j].mean()),
        'episode_weighted_scene_cluster_ci95': ci_micro[:, j].tolist(),
        'scene_equal_weighted_correct_minus_control': float(scene_means[:, j].mean()),
        'scene_equal_weighted_cluster_ci95': ci_macro[:, j].tolist(),
        'positive_delta_episodes': int((delta[:, j] > 1e-12).sum()),
        'negative_delta_episodes': int((delta[:, j] < -1e-12).sum()),
        'ties': int((np.abs(delta[:, j]) <= 1e-12).sum())} for j, metric in enumerate(METRICS)}

def main():
    # Fixed hand checks prevent accidental endpoint-only or missing-field handling.
    fixture = dict(stop_called=True, final_dtg_m=.25, initial_dtg_m=2., path_length_m=4.,
                   success_025m=1., spl_025m=.5, soft_spl=.7, action_trace=[{'action': 'STOP'}])
    assert measure(fixture)[:2] == [1., .5]
    assert measure(dict(fixture, stop_called=False, action_trace=[{'action': 'TURN_LEFT'}]))[:2] == [0., 0.]
    try:
        measure(dict(fixture, stop_called=None))
    except ValueError:
        pass
    else:
        raise AssertionError('missing STOP accepted')
    selection = CPL / 'selections/v187_cpl_val36_balanced66.json'
    episodes = json.loads(selection.read_text())['episodes']
    order = sorted(x['identity_sha256'] for x in episodes)
    expected = {x['identity_sha256']: x for x in episodes}
    if len(order) != 66 or len(expected) != 66:
        raise ValueError('expected 66 unique identities')
    scenes = sorted({str(x['scene_id']) for x in episodes})
    if len(scenes) != 36:
        raise ValueError('expected all36 scenes')
    groups = [[i for i, identity in enumerate(order) if str(expected[identity]['scene_id']) == scene] for scene in scenes]
    matrices, summaries, checks, sources, pairs = {}, {}, {}, [], {}
    for label in LABELS:
        dirname = 'v187_cpl_val36_balanced66_r1_20260901' if label in LABELS[:3] else 'v189_cpl_val36_ablation66_r1_20260901'
        rows = {}
        for path in sorted((ROOT / 'runtime/objectnav_hm3d_v2' / dirname / label).rglob('records_*.jsonl')):
            sources.append({'path': str(path), 'sha256': sha(path)})
            with path.open() as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    identity = r['identity_sha256']
                    if r['status'] != 'complete' or identity in rows or identity not in expected:
                        raise ValueError(f'{label}: incomplete/unknown/duplicate identity')
                    e = expected[identity]
                    if str(r['scene_id']) != str(e['scene_id']) or str(r['episode_id']) != str(e['episode_id']):
                        raise ValueError('selection scene/episode mismatch')
                    measure(r)
                    rows[identity] = r
        if set(rows) != set(order):
            raise ValueError(f'{label}: missing identities')
        matrix = np.array([measure(rows[i]) for i in order])
        matrices[label] = matrix
        summaries[label] = dict(zip(METRICS, matrix.mean(axis=0).tolist()))
        summaries[label].update({'n': 66, 'success_count': int(matrix[:, 0].sum()),
            'endpoint_sr025': sum(rows[i]['success_025m'] for i in order) / 66,
            'endpoint_spl025': sum(rows[i]['spl_025m'] for i in order) / 66})
        checks[label] = {'identity_set_exact': True, 'boolean_STOP_count': 66, 'missing_STOP_count': 0,
            'STOP_trace_agreement_count': 66, 'stop_called_count': sum(rows[i]['stop_called'] for i in order),
            'within025_without_STOP_count': sum(not rows[i]['stop_called'] and rows[i]['final_dtg_m'] <= .25 for i in order),
            'exact025_boundary_count': sum(rows[i]['final_dtg_m'] == .25 for i in order)}
        pairs[label] = [{'identity_sha256': i, 'scene_id': rows[i]['scene_id'], 'stop_called': rows[i]['stop_called'],
                         **dict(zip(METRICS, matrix[j].tolist()))} for j, i in enumerate(order)]
    matrices['wrong_scene_mean'] = np.mean([matrices[f'wrong_scene_{i}'] for i in (1, 2, 3)], axis=0)
    summaries['wrong_scene_mean'] = dict(zip(METRICS, matrices['wrong_scene_mean'].mean(axis=0).tolist()))
    summaries['wrong_scene_mean'].update({'n_unique_episodes': 66, 'replicates': 3,
        'definition': 'Average three replicas within each identity first; not 198 independent episodes.'})
    seed = 2026090801
    choices = np.random.default_rng(seed).integers(0, 36, size=(100000, 36))
    comparisons = {f'correct_vs_{label}': comparison(matrices['correct'], matrix, groups, choices)
                   for label, matrix in matrices.items() if label != 'correct'}
    out = ROOT / 'runtime/objectnav_hm3d_v2/v189_cpl_stop025_reanalysis_20260908'
    out.mkdir(exist_ok=False)
    result = {'schema': 'nav3r-cpl-mechanism66-stop025/v1', 'status': 'passed_record_and_metric_audit',
        'created_at': now(), 'definition': 'stop_called AND final_dtg_m <= .25; SPL multiplies original path efficiency',
        'secondary_analysis': True, 'navigation_rerun': False, 'original_metrics_unchanged': True,
        'estimand': 'Primary episode-weighted means; matched episode-weighted scene-cluster CI; scene-equal alternative also reported',
        'delta_direction': 'correct minus control; lower DTG is better; other three metrics higher is better',
        'bootstrap': {'samples': 100000, 'seed': seed, 'clusters': 36, 'paired': True, 'multiple_comparison_adjustment': False},
        'code_sha256': sha(Path(__file__)), 'selection_sha256': sha(selection), 'sources': sources,
        'STOP_and_identity_audit': checks, 'summaries': summaries, 'comparisons': comparisons,
        'limits': 'Does not override original mechanism gate result or PTv3-zero independent-rollout limitations; same previously used validation scenes.'}
    write(out / 'analysis_stop025.json', result)
    write(out / 'episode_metrics.json', pairs)
    print(json.dumps({k: v for k, v in result.items() if k not in ('sources',)}, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
