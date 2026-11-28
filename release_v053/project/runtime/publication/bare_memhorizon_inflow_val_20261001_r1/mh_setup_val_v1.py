"""Create the VAL inflow capture package (E7X 144 + val-36 36 episodes; identical entry/runner to the train inflow package)."""
import json, subprocess, sys
from pathlib import Path
R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
P = R / 'publication'; K = P / 'bare_memhorizon_inflow_val_20261001_r1'
ids = []
for d in ('bare_e7x_capture_lru_20260929_r1', 'bare_memfix_capture_val36_20260921_r1'):
    ids += json.loads((P / d / 'package_config.json').read_text())['panel_identities']
ids = sorted(set(ids)); print('val panel identities', len(ids))
(K / 'panel_identities_val.json').write_text(json.dumps(ids))
spec = {"inflow_val": {"runs": True, "policy": "nav3r_zplusm_mtu3d", "point_control": "none", "v183": False, "write_disabled": True,
        "capture_global_cloud": True, "capture_local_memory": False, "inflow_dump": True, "recon_fix": "aspect", "memory_evict": "lru",
        "ptv3_conf_percentile": "5.0", "ptv3_overcap": "uniform",
        "description": "VAL (E7X 144 + val-36 36): bare-driven trajectory with the deployed P3 memory; records every map-merge input + per-decision metadata and deployed-map sha256 (PREREG_MEMHORIZON_ZH.md; single val look for the selected policy only)"}}
(K / 'arms_inflow_val.json').write_text(json.dumps(spec, indent=1))
sel = P / 'bare_e1_full983_20260918_r1/selection983.json'
subprocess.check_call([sys.executable, str(K / 'run_capture.py'), 'setup', '--arms-json', str(K / 'arms_inflow_val.json'), '--selection-file', str(sel), '--split', 'val',
                       '--panel-identities-json', str(K / 'panel_identities_val.json'), '--code-root', str(R / 'staging/memory_fix_20260921/code'), '--caps', '0,5,5'], cwd=str(K), stdout=subprocess.DEVNULL)
c = json.loads((K / 'package_config.json').read_text()); c['max_point_jobs_per_gpu'] = {'4': 0, '5': 0, '6': 2, '7': 5}
(K / 'package_config.json').write_text(json.dumps(c, indent=2)); print('caps', c['max_point_jobs_per_gpu'], c['split'], len(c['panel_identities']))
