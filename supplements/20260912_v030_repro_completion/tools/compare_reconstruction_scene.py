"""Report an observed single-scene difference; never choose an acceptance cutoff."""
import argparse
import hashlib
import json
import math
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    for key in ['reference', 'observed', 'output']:
        p.add_argument('--'+key, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    reference = json.loads(a.reference.read_text())
    observed = json.loads(a.observed.read_text())
    assert len(observed['scenes']) == 1
    row = observed['scenes'][0]
    matches = [x for x in reference['scenes'] if x['scene_id'] == row['scene_id']]
    assert len(matches) == 1
    old = matches[0]
    assert row['num_views'] == old['num_views'] == 8
    metrics = ['raw_acc','raw_comp','metric_acc','metric_comp','metric_nc',
               'depth_scale_consistency','hint_coverage','hint_count',
               'geometry_trajectory_ate_sim3','trajectory_ate_sim3']
    comparisons = {}
    for key in metrics:
        x, y = float(old[key]), float(row[key])
        assert math.isfinite(x) and math.isfinite(y)
        comparisons[key] = {'historical':x, 'observed':y, 'observed_minus_historical':y-x}
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    result = {'scene':row['scene_id'], 'num_views':row['num_views'],
              'scope':'one availability-selected scene, not a full benchmark',
              'reference_sha256':sha(a.reference),'observed_sha256':sha(a.observed),
              'finite_metrics_and_matching_scene':True,
              'bitwise_metric_reproduction':all(x['observed_minus_historical']==0 for x in comparisons.values()),
              'performance_acceptance_threshold':None,
              'retrospective_tolerance_not_selected':True,
              'difference_cause':'not isolated; recovered evaluator and runtime are not certified as the original byte-identical environment',
              'metrics':comparisons}
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__ == '__main__': main()
