"""CPU inventory of every input the 33 Table II sequences need, inside the sandbox. Reads only; writes one JSON in the trial folder.

Frame identities come from the frozen preflight record evaluator_data_preflight.json (HM3D labels) and from
external_selected_input_contract.json (330 external files), so the check does not need the data itself.
"""
import json
import os
import sys

H = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju'
W = H + '/workspace/physbench_nav3r_objectnav_20260814'
O = H + '/_orig'
PUB = 'runtime/publication'
P = PUB + '/physbench_binary5_reproduction_20260912'
S = PUB + '/nav3r_v030_supplement_20260911'
E = PUB + '/icra2027_v011_new_experiments_20260831'
out = sys.argv[1]

pre = json.load(open(f'{W}/{P}/evaluator_data_preflight.json'))
hm = [r for r in pre['rows'] if r['dataset'] == 'HM3D']
need = {}
for r in hm:
    fs = [f"scans_test/{r['scene']}/new_scene_metadata.npz"]
    for lab in r['labels']:
        b = lab.split('/')[1]
        fs += [f"scans_test/{r['scene']}/color/{b}.jpg", f"scans_test/{r['scene']}/depth/{b}.png", f"scans_test/{r['scene']}/cam/{b}.npz"]
    need[r['scene']] = fs

hm_roots = {
    'binary5 expected: training_data/processed_hm3d': f'{P}/training_data/processed_hm3d',
    'binary5 source: original_archive_extracted/data/processed_hm3d': f'{P}/original_archive_extracted/data/processed_hm3d',
    'E4 expected: remote_assets/e4/data/processed_hm3d': f'{E}/remote_assets/e4/data/processed_hm3d',
    'supplement: completion_verified_r2': f'{S}/completion_verified_r2_20260912/reconstruction/processed_hm3d',
    'supplement: completion_hub_redownload_verified': f'{S}/completion_hub_redownload_verified_20260912/reconstruction/processed_hm3d',
}
res = {'hm3d': {}, 'external': {}, 'single_files': {}}
for name, rel in hm_roots.items():
    for tree, base in (('restored', W), ('original', O)):
        row = {}
        for scene, fs in need.items():
            have = sum(os.path.isfile(f'{base}/{rel}/{f}') for f in fs)
            row[scene] = f'{have}/{len(fs)}'
        res['hm3d'][f'{tree} | {name}'] = row

con = json.load(open(f'{W}/{S}/completion_r2_20260912/external_selected_input_contract.json'))
ext_roots = {
    'E4 expected: remote_assets/e4/data': f'{E}/remote_assets/e4/data',
    'binary5 expected: original_archive_extracted/data': f'{P}/original_archive_extracted/data',
}
for name, rel in ext_roots.items():
    for tree, base in (('restored', W), ('original', O)):
        have = sum(os.path.isfile(f"{base}/{rel}/{f['path']}") for f in con['files'])
        res['external'][f'{tree} | {name}'] = f"{have}/{len(con['files'])}"
res['external_selected_bytes'] = sum(f['bytes'] for f in con['files'])

singles = [
    'runtime/zplusm/checkpoints/model.safetensors',
    'runtime/mvsplat/checkpoints/re10k.ckpt',
    f'{P}/hub_download_verification_r1/initializer/nav3r/model_mvsplat_prior.safetensors',
    f'{P}/hub_download_verification_r1/restored_from_hub.safetensors',
    f'{P}/hf_release_payload/binary5_retrained_adapter.safetensors',
    f'{P}/hf_release_payload/adapter_manifest.json',
    f'{P}/formal_r1/model.safetensors',
    f'{P}/formal_r1/training_integrity_audit.json',
    f'{P}/formal_r1/adapter_manifest.json',
    f'{P}/downloads/model/nav3r/model_mvsplat_prior.safetensors',
    f'{P}/downloads/dataset/data.tar.gz',
    f'{P}/hm3d_eval_r1/HM3D/metrics.json',
    f'{P}/historical_metrics.json',
    f'{P}/historical_external_7scenes_metrics.json',
    f'{P}/historical_external_NRGBD_metrics.json',
    f'{P}/external_eval_r1/7scenes/metrics.json',
    f'{P}/external_eval_r1/NRGBD/metrics.json',
    f'{E}/results/e4_confidence_archived_natural_references/HM3D_metrics.json',
    f'{E}/results/e4_confidence_archived_natural_references/7scenes_metrics.json',
    f'{E}/results/e4_confidence_archived_natural_references/NRGBD_metrics.json',
    f'{E}/remote_assets/e4/data/processed_hm3d_transfer_manifest.json',
    f'{E}/remote_assets/e4/external_data_inventory_audit.json',
    f'{E}/remote_assets/e4/physbench-nav3r-reconstruction.freeze.txt',
    f'{E}/remote_assets/e4/physbench-nav3r-reconstruction.identity.json',
    f'{E}/configs/preregistration_e4_confidence_sensitivity_20260831.json',
    f'{E}/code/run_e4_confidence_sensitivity_h100.sh',
    f'{E}/code/analyze_e4_confidence_sensitivity.py',
    'runtime/staging/icra_v011_e4_formal_20260831/hm3d_phase3am_frozen/nav3r/eval/in_domain.py',
    'runtime/staging/icra_v011_e4_formal_20260831/external_phase3aq/nav3r/eval/out_of_domain_mv_recon.py',
    f'{P}/frozen_code/nav3r/eval/in_domain.py',
    f'{P}/frozen_code/nav3r/eval/out_of_domain_mv_recon.py',
    f'{S}/independent_audit_20260912/supplements/20260911_v030_cpl/components/reconstruction_frozen_release/nav3r/eval/in_domain.py',
    f'{S}/run_reconstruction_check.py',
    f'{S}/reconstruction_dependency_overlay_r2_20260912/numpy/__init__.py',
    f'{P}/training_dependency_overlay_r1/roma/__init__.py',
    f'{S}/reconstruction_single_r3_20260912/evaluation/HM3D/metrics.json',
    f'{S}/completion_r2_20260912/reconstruction_test_inputs.tar.gz',
    f'{S}/completion_r2_20260912/asset_manifest.json',
    f'{S}/completion_r2_20260912/reconstruction_input_contract.json',
    f'{S}/completion_r2_20260912/external_selected_input_contract.json',
    'runtime/physbench_envs/envs/physbench-nav3r-reconstruction/bin/python',
]
for rel in singles:
    r = {}
    for tree, base in (('restored', W), ('original', O)):
        p = f'{base}/{rel}'
        if os.path.islink(p):
            r[tree] = 'link->' + os.readlink(p).replace(H, '$H') + (' OK' if os.path.exists(p) else ' DANGLING')
        elif os.path.exists(p):
            r[tree] = os.path.getsize(p)
        else:
            r[tree] = None
    res['single_files'][rel] = r

json.dump(res, open(out, 'w'), indent=1)
print('HM3D (file counts present / needed per test scene)')
for k, v in res['hm3d'].items():
    print(' ', k, v)
print('EXTERNAL', json.dumps(res['external'], indent=1), res['external_selected_bytes'])
print('SINGLE FILES')
for k, v in res['single_files'].items():
    print(' ', v['restored'], '|', v['original'], '|', k)
