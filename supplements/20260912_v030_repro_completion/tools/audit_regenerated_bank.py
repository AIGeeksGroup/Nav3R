"""Audit a regenerated train-only donor bank; does not tune/select by outcomes.

torch.load reads trusted self-generated research caches only. This proves the
input contract, NOT equality to historical tensors or navigation performance.
"""
import argparse
import json
from pathlib import Path
import torch


def audit(bank, maximum=None):
    rows = [json.loads(x) for x in bank.read_text().splitlines() if x.strip()]
    assert rows, 'Empty bank'
    seen = set()
    for row in rows:
        key = (row['episode_identity_sha256'], int(row['decision_index']))
        assert key not in seen, 'Duplicate identity/decision'
        seen.add(key)
        assert row['schema'] == 'nav3r-online-wrong-scene-bank-row/v30'
        assert row['split'] == 'train' and row['source_metadata_split'] == 'official_train'
        for k in ('contains_teacher_decision', 'contains_navigation_outcome', 'contains_goal_coordinates'):
            assert row[k] is False, k
        assert Path(row['training_cache_path']).is_file(), row['training_cache_path']
    sample = rows if maximum is None else rows[:maximum]
    tensor_count = 0
    for row in sample:
        v = torch.load(row['training_cache_path'], map_location='cpu', weights_only=False)
        assert v['schema'] == 'nav3r-online-candidate-local-decision-cache/v26'
        assert v['episode_identity_sha256'] == row['episode_identity_sha256']
        assert int(v['decision_index']) == int(row['decision_index'])
        assert v['goal_coordinates_in_artifact'] is False
        assert v['captured_before_policy_decision'] is True
        m = v['local_memory']
        for k in ('local_backbone_features', 'local_point_locs', 'local_point_mask', 'query_locs', 'query_valid'):
            assert k in m, k
        for t in m.values():
            if torch.is_tensor(t):
                if t.is_floating_point(): assert torch.isfinite(t).all(), 'Nonfinite local tensor'
                tensor_count += 1
    return {'status': 'passed', 'bank_rows': len(rows), 'scenes': len({r['scene_id'] for r in rows}),
            'episodes': len({r['episode_identity_sha256'] for r in rows}), 'payloads_checked': len(sample),
            'tensors_checked': tensor_count, 'all_cache_paths_exist': True,
            'historical_tensor_equality_verified': False, 'navigation_effectiveness_verified': False}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--bank', type=Path, required=True)
    p.add_argument('--maximum', type=int, help='Omit for full payload scan; partial receipt is explicitly counted')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    if a.maximum is not None and a.maximum <= 0: raise ValueError('maximum must be positive')
    result = audit(a.bank, a.maximum)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
