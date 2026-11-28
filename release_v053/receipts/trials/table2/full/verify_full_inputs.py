"""Check the extracted inputs against every recorded hash that exists, and say which files have none."""
import hashlib
import json
import sys

import numpy as np

H = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju'
W = H + '/workspace/physbench_nav3r_objectnav_20260814'
T = H + '/trial/table2/full'
P = W + '/runtime/publication/physbench_binary5_reproduction_20260912'
S = W + '/runtime/publication/nav3r_v030_supplement_20260911'
got = json.load(open(T + '/extract_report.json'))['extracted']
sel = [l.strip() for l in open(T + '/selected.txt') if l.strip()]
out = {}

con = json.load(open(S + '/completion_r2_20260912/external_selected_input_contract.json'))
bad = [f['path'] for f in con['files'] if got.get('data/' + f['path'], {}).get('sha256') != f['sha256'] or got['data/' + f['path']]['bytes'] != f['bytes']]
out['external_contract'] = {'checked': len(con['files']), 'bad': bad}

am = json.load(open(S + '/completion_r2_20260912/asset_manifest.json'))
rec = {'data/' + f['path'].split('reconstruction/', 1)[1]: f['sha256'] for f in am['files'] if f['archive'] == 'reconstruction_test_inputs.tar.gz' and f['path'].startswith('reconstruction/processed_hm3d/scans_test/')}
hm_sel = [f for f in sel if f.startswith('data/processed_hm3d/')]
checked = [f for f in hm_sel if f in rec]
bad = [f for f in checked if got[f]['sha256'] != rec[f]]
out['hm3d_asset_manifest'] = {'hm3d_selected_files': len(hm_sel), 'with_recorded_hash': len(checked), 'bad': bad, 'without_recorded_hash': len(hm_sel) - len(checked)}

audit = {r['scene']: r for r in json.load(open(P + '/historical_data_audit.json'))['per_scene']['scans_test']}
pre = {r['scene']: r for r in json.load(open(P + '/evaluator_data_preflight.json'))['rows'] if r['dataset'] == 'HM3D'}
rows = {}
for scene, a in audit.items():
    with np.load(f'{T}/inputs/data/processed_hm3d/scans_test/{scene}/new_scene_metadata.npz', allow_pickle=True) as d:
        names = [str(x) for x in d['images']]
    order = hashlib.sha256('\n'.join(names).encode()).hexdigest()
    idx = np.rint(np.linspace(0, len(names) - 1, 8)).astype(np.int64)
    labels = [f'{scene}/{names[int(i)]}' for i in idx]
    rows[scene] = {'frames': len(names), 'frames_match': len(names) == a['frames'], 'frame_order_sha256_match': order == a['frame_order_sha256'], 'selected_frames_match_preflight': labels == pre[scene]['labels']}
out['hm3d_scene_identity'] = rows

ok = not out['external_contract']['bad'] and not out['hm3d_asset_manifest']['bad'] and all(all(v for k, v in r.items() if k != 'frames') for r in rows.values())
out['passed'] = ok
json.dump(out, open(T + '/verify_inputs.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
sys.exit(0 if ok else 1)
