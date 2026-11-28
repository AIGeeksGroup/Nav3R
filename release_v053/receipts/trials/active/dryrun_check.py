"""Inside the sandbox: regenerate the patched worker text of E1 / e1p1 / abl_raw / abl_fshuf from the restored tree, exactly as setup() did
(NAV3R_ACTIVE_DRYRUN), and compare with the frozen audit.  Nothing in the pipeline is edited; the text goes to the trial folder."""
import hashlib, importlib.util, json, os, subprocess, sys
from pathlib import Path
sys.dont_write_bytecode = True
HOME = Path(os.environ['HOME']); PUB = HOME / 'workspace/physbench_nav3r_objectnav_20260814/runtime/publication'; T = HOME / 'trial/active'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(name, p):
    s = importlib.util.spec_from_file_location(name, p); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
H = PUB / 'bare_active_osg_conf360_20261012_r1'; sys.path.insert(0, str(H)); m = load('setup_and_run', H / 'setup_and_run.py')
for arm in ('E1', 'e1p1'):
    root = m.MAIN if arm == 'E1' else m.NAV
    sys.path.insert(0, str(root)); mod = m.load('_config_' + arm, root / m.runner_file(arm)); mod.P = H / arm
    out, env, text, prov, flags = mod.config(arm, 4, 'dryrun')
    dst = T / ('patched_worker_%s.py' % arm); env['NAV3R_ACTIVE_DRYRUN'] = str(dst)
    p = subprocess.run([str(m.WRK), env['NAV3R_BARE_WORKER']], env=env, capture_output=True, text=True)
    aud = json.loads((H / arm / 'instrumentation_audit.json').read_text())
    print(arm, 'rc', p.returncode, 'sha==frozen audit', sha(dst) == aud['patched_source_sha256'], 'sha==frozen patched_worker.py', sha(dst) == sha(H / arm / 'patched_worker.py'))
    if p.returncode: print(p.stderr[-800:])
    dst.unlink()
A = PUB / 'bare_active_und_abl_conf360_20261019_r1'; sys.path.insert(0, str(A)); u = load('setup_and_run_und_abl', A / 'setup_and_run_und_abl.py')
for arm in ('abl_raw', 'abl_fshuf'):
    out, env, text, prov = u.config(arm, 4, 'dryrun', arm)
    dst = T / ('patched_worker_%s.py' % arm); env['NAV3R_ACTIVE_DRYRUN'] = str(dst)
    p = subprocess.run([str(u.WRK), env['NAV3R_BARE_WORKER']], env=env, capture_output=True, text=True)
    aud = json.loads((A / arm / 'instrumentation_audit.json').read_text())
    frozen = A / arm / 'patched_worker_dryrun.txt'
    print(arm, 'rc', p.returncode, 'sha==frozen patched_worker_dryrun.txt', dst.exists() and sha(dst) == sha(frozen), 'audit keys', sorted(aud))
    if p.returncode: print(p.stderr[-800:])
    if dst.exists(): dst.unlink()
