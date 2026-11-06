"""Build the in-loop VALIDATION capture package for one memory policy (PREREG_MEMHORIZON_CLOSEDLOOP_ZH.md): bare-driven
trajectory (identical to the inflow capture), the policy active in the cumulative map via mh_policy_patch, per-decision
map sha256 recorded (mh_validate_worker_entry_v3.py).  Usage: mh_build_validate_v1.py <policy> <identity,identity>
"""
import json, shutil, subprocess, sys
from pathlib import Path
R = Path('/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime')
P = R / 'publication'; A = P / 'bare_memhorizon_20261001_r1'; K = P / 'bare_memhorizon_inflow_20261001_r1'; P3 = P / 'bare_p3_memfix_closedloop_20260921_r1'
sys.path.insert(0, str(A))
import mh_policy_patch  # noqa: E402
pol = sys.argv[1]; ids = sys.argv[2].split(',')
out = P / f'bare_memhorizon_validate_{pol}_20261001_r3'; assert not out.exists(), out
out.mkdir(); (out / 'logs').mkdir()
for f in ('run_capture.py', 'writeoff_control.py'):
    shutil.copy2(K / f, out / f)
shutil.copy2(A / 'mh_validate_worker_entry_v3.py', out / 'capture_worker_entry.py'); shutil.copy2(A / 'mh_policy_patch.py', out / 'mh_policy_patch.py'); shutil.copy2(P3 / 'p1_proposals.py', out / 'p1_proposals.py')
(out / 'p1_spec.json').write_text(json.dumps(json.loads((P3 / 'arms_p3.json').read_text())['p3_q_dec']['p1'], indent=1))
(out / 'panel_identities.json').write_text(json.dumps(ids))
spec = json.loads((K / 'arms_inflow.json').read_text())['inflow_train']
arm = dict(spec, memory_policy=dict(mh_policy_patch.POLICY_SPECS[pol], name=pol), description=f'in-loop validation of memory policy {pol} on the bare trajectory (map sha256 per decision vs offline replay)')
(out / 'arms_validate.json').write_text(json.dumps({f'validate_{pol}': arm}, indent=1))
src_cfg = json.loads((K / 'package_config.json').read_text())
subprocess.check_call([sys.executable, str(out / 'run_capture.py'), 'setup', '--arms-json', str(out / 'arms_validate.json'), '--selection-file', src_cfg['selection_file'], '--split', src_cfg['split'],
                       '--panel-identities-json', str(out / 'panel_identities.json'), '--code-root', src_cfg['code_root'], '--caps', '0,0,2'], cwd=str(out), stdout=subprocess.DEVNULL)
c = json.loads((out / 'package_config.json').read_text())
c['memhorizon_dir'] = str(out); c['p1_spec_json'] = str(out / 'p1_spec.json'); c['max_point_jobs_per_gpu'] = {'4': 0, '5': 0, '6': 0, '7': 2}
(out / 'package_config.json').write_text(json.dumps(c, indent=2))
eps = json.loads(Path(src_cfg['selection_file']).read_text())['episodes']; idx = [i for i, e in enumerate(eps) if e['identity_sha256'] in set(ids)]
print(json.dumps(dict(package=str(out), arm=f'validate_{pol}', indices=idx)))
