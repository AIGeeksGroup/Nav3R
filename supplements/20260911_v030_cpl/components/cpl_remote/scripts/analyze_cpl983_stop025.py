#!/usr/bin/env python3
"""User-requested STOP-required 0.25m secondary metric, no navigation reruns."""
import json
import math
from pathlib import Path
from collections import defaultdict
import numpy as np
from finalize_cpl983_r21 import OUT, CPL, now, sha, write

def main():
    arms = {}
    expected = {x['identity_sha256'] for x in json.loads((CPL / 'selections/full_val36_all_valid.json').read_text())['episodes']}
    for arm in ('baseline', 'correct'):
        rows = {}
        for part in ('prior66', 'fresh917'):
            for path in sorted((OUT / part / arm).glob('records_*.jsonl')):
                with path.open() as f:
                    for line in f:
                        if not line.strip():
                            continue
                        r = json.loads(line)
                        identity = r['identity_sha256']
                        if r['status'] != 'complete' or identity in rows or not isinstance(r['stop_called'], bool):
                            raise RuntimeError('invalid status/identity/STOP')
                        d = float(r['final_dtg_m'])
                        stop = r['stop_called']
                        success = int(stop and d <= .25)
                        efficiency = float(r['initial_dtg_m']) / max(float(r['initial_dtg_m']), float(r['path_length_m']), 1e-8)
                        if int(d <= .25) != r['success_025m']:
                            raise RuntimeError('source endpoint SR mismatch')
                        rows[identity] = {'scene': str(r['scene_id']), 'episode': str(r['episode_id']),
                            'sr': success, 'spl': success * efficiency, 'stop': int(stop),
                            'endpoint': int(d <= .25), 'no_stop_near': int(not stop and d <= .25),
                            'exact_boundary': int(d == .25)}
        if set(rows) != expected or len(rows) != 983:
            raise RuntimeError('identity coverage mismatch')
        arms[arm] = rows
    summaries = {}
    for arm, rows in arms.items():
        summaries[arm] = {'n': len(rows), 'success_count': sum(r['sr'] for r in rows.values()),
            'sr_stop025': sum(r['sr'] for r in rows.values()) / len(rows),
            'spl_stop025': sum(r['spl'] for r in rows.values()) / len(rows),
            'stop_count': sum(r['stop'] for r in rows.values()),
            'endpoint025_count': sum(r['endpoint'] for r in rows.values()),
            'within025_without_stop_count': sum(r['no_stop_near'] for r in rows.values()),
            'exact025_boundary_count': sum(r['exact_boundary'] for r in rows.values())}
    grouped = defaultdict(list)
    rescue = harm = ties = 0
    for identity in sorted(expected):
        b, c = arms['baseline'][identity], arms['correct'][identity]
        if (b['scene'], b['episode']) != (c['scene'], c['episode']):
            raise RuntimeError('pair mismatch')
        d = c['sr'] - b['sr']
        rescue += d > 0
        harm += d < 0
        ties += d == 0
        grouped[b['scene']].append([d, c['spl'] - b['spl']])
    values = [np.array(grouped[s]) for s in sorted(grouped)]
    sums = np.array([x.sum(axis=0) for x in values])
    counts = np.array([len(x) for x in values])
    rng = np.random.default_rng(2026082421)
    estimates = []
    for _ in range(100):
        choices = rng.integers(0, len(values), size=(1000, len(values)))
        estimates.append(sums[choices].sum(axis=1) / counts[choices].sum(axis=1)[:, None])
    ci = np.quantile(np.concatenate(estimates), [.025, .975], axis=0)
    result = {'schema': 'nav3r-cpl983-stop-required025/v1', 'created_at': now(),
        'scope': 'Same frozen full983/36 scenes; user-requested secondary analysis, no retuning or navigation reruns.',
        'definition': 'stop_called AND final_dtg_m <= 0.25',
        'source_manifest_sha256': sha(OUT / 'source_manifest.json'), 'code_sha256': sha(Path(__file__)),
        'summaries': summaries, 'comparison': {'sr_delta': float(sums[:, 0].sum() / counts.sum()),
            'sr_episode_weighted_scene_cluster_ci95': ci[:, 0].tolist(),
            'spl_delta': float(sums[:, 1].sum() / counts.sum()),
            'spl_episode_weighted_scene_cluster_ci95': ci[:, 1].tolist(),
            'rescue': int(rescue), 'harm': int(harm), 'ties': int(ties)},
        'bootstrap': {'unit': 'scene, preserving all paired episodes', 'scenes': len(values), 'samples': 100000, 'seed': 2026082421}}
    target = OUT / 'statistics_stop025'
    target.mkdir(exist_ok=False)
    write(target / 'statistics.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
