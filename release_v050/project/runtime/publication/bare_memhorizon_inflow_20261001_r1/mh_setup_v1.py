"""Create the inflow capture package files that are not copies: arms json, panel identities (the 184 S2 held-out train
episodes of the memfix held-out analysis), then run run_capture.py setup and restrict the GPU caps to 6/7."""
import json, subprocess, sys
from pathlib import Path
R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
P = R / 'publication'; K = P / 'bare_memhorizon_inflow_20261001_r1'
dec = json.load(open(P / 'bare_abl_noptv3_20260929_r1/runs/r1_ptv3_memfix_heldout/r1_proposals.json'))['decision_rows']
ids = sorted({d['identity'] for d in dec})
print('panel identities', len(ids))
(K / 'panel_identities_ta.json').write_text(json.dumps(ids))
spec = {"inflow_train": {"runs": True, "policy": "nav3r_zplusm_mtu3d", "point_control": "none", "v183": False, "write_disabled": True,
        "capture_global_cloud": True, "capture_local_memory": False, "inflow_dump": True, "recon_fix": "aspect", "memory_evict": "lru",
        "ptv3_conf_percentile": "5.0", "ptv3_overcap": "uniform",
        "description": "bare-driven trajectory with the deployed P3 memory (LRU 131,072 @0.03 m, PTv3 conf percentile 5, uniform over-cap); records every map-merge input + per-decision metadata and deployed-map sha256 (PREREG_MEMHORIZON_ZH.md)"}}
(K / 'arms_inflow.json').write_text(json.dumps(spec, indent=1))
sel = R / 'objectnav_hm3d_v2/bare_onpolicy_capture_train600_r3_20260918/selection_used.json'
subprocess.check_call([sys.executable, str(K / 'run_capture.py'), 'setup', '--arms-json', str(K / 'arms_inflow.json'), '--selection-file', str(sel), '--split', 'train',
                       '--panel-identities-json', str(K / 'panel_identities_ta.json'), '--code-root', str(R / 'staging/memory_fix_20260921/code'), '--caps', '0,5,5'], cwd=str(K))
c = json.loads((K / 'package_config.json').read_text()); c['max_point_jobs_per_gpu'] = {'4': 0, '5': 0, '6': 5, '7': 5}; c['min_free_mib'] = 16384
(K / 'package_config.json').write_text(json.dumps(c, indent=2))
print('caps', c['max_point_jobs_per_gpu'], 'code_sha keys', list(c['code_sha256']))
