"""Verify real static source arrays, independent of fonts/PDF rendering."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--assets', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    fig = a.assets / 'figures'
    p = fig / 'figure_candidates/v025_reconstruction_full_outputs_003/remote_outputs/full_predictions.npz'
    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    assert actual == '2498873affe033a471d2067f532c9ced5e8c9bc496d46cd7573204061ce9847a'
    with np.load(p) as d:
        fig2_fields = {k: {'shape': list(d[k].shape), 'dtype': str(d[k].dtype)} for k in d.files}
    base = fig / 'figure_candidates/v030_fig3_densecase_20260908'
    short = json.loads((base / 'shortlist.json').read_text())
    # Keep the published choice, not a new search/selection.
    choice = next(x for x in short if x['shortlist_index'] == 12)
    source = base / 'source' / choice['case']
    row = json.loads((source / 'source_record.json').read_text())
    audit = json.loads((source / 'reconstruction_audit.json').read_text())
    decision = next(d for d in row['decision_trace'] if d['step'] == choice['step'])
    target = np.array(decision['details']['candidate_locs_habitat_world_xyz'][choice['candidate']])
    assert decision['details']['candidate_real_object_mask'][choice['candidate']]
    assert np.array_equal(target, np.asarray(choice['candidate_world']))
    assert audit['events'][42]['source_acceptance'] is True
    assert audit['events'][43]['snapshot'] == choice['snapshot'] == 'clouds/0042.npz'
    with np.load(source / choice['snapshot']) as d:
        xyz = d['points']
        assert len(xyz) == len(d['colors'])
        counts = [int((np.linalg.norm(xyz-target, axis=1) <= r).sum()) for r in (.5, 1.5, 3)]
    assert counts == choice['raw_cumulative_counts'], (counts, choice['raw_cumulative_counts'])
    for name in ('0035', '0042'):
        with np.load(source / 'observations' / (name+'.npz')) as d: assert 'rgb' in d
    t = fig / 'teaser_stream3r_20260906/scene_reselect_v09'
    select = json.loads((t / 'selection.json').read_text())
    data = t / select['data_relative']
    m = json.loads((data / 'manifest.json').read_text())
    poses = np.load(data / 'camera_poses.npz')['poses']
    counts1 = []
    for r in m['rows']:
        with np.load(t / 'calibrated_data' / r['file']) as d:
            assert len(d['points']) == len(d['colors'])
            counts1.append(len(d['points']))
    assert len(poses) == len(counts1) and len(counts1) >= 45
    result = {'status': 'passed', 'fig1': {'frames': len(counts1), 'point_counts': counts1},
              'fig2': {'sha256': actual, 'fields': fig2_fields}, 'fig3': {'shell_cumulative_counts': counts, 'choice': choice},
              'scope': 'static input hashes, identities and geometry; not GPU inference or pixel-exact PDF rendering'}
    a.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'status': 'passed', 'fig1_frames': len(counts1), 'fig3_counts': counts}))


if __name__ == '__main__': main()
