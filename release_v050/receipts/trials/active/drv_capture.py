"""Thin driver for the trial.  Pipeline code is NOT edited: this imports the frozen setup_and_run.py / setup_and_run_und_abl.py and
calls their own launch() + validate() for a hand-picked subset of selection360.json (their controller has no way to select a subset:
chunk_jobs() always covers all 360).  The freeze / pin checks that run() does first are repeated here verbatim.
Usage (inside sbx.sh, habitat39 python): drv_capture.py ARM GPU IDX[,IDX...] TAG"""
import hashlib, importlib.util, json, os, subprocess, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
W = Path(os.environ['HOME']) / 'workspace/physbench_nav3r_objectnav_20260814'; PUB = W / 'runtime/publication'
arm, gpu, idx, tag = sys.argv[1], int(sys.argv[2]), [int(x) for x in sys.argv[3].split(',')], sys.argv[4]
GATE = {'E1': 7000, 'e1p1': 14000, 'abl_raw': 8000}.get(arm, 14000); FLOOR = 14336
assert gpu == 4 and os.environ.get('CUDA_VISIBLE_DEVICES') in (None, '', '4')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(name, p):
    s = importlib.util.spec_from_file_location(name, p); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits', '-i', str(gpu)], text=True).strip())
print('gpu', gpu, 'free MiB', free, 'gate', GATE, 'floor', FLOOR, flush=True)
assert free >= GATE + FLOOR, ('not enough free GPU memory for the 14 GiB floor', free)
if arm in ('E1', 'e1p1'):
    H = PUB / 'bare_active_osg_conf360_20261012_r1'; sys.path.insert(0, str(H)); m = load('setup_and_run', H / 'setup_and_run.py')
    f = json.loads((H / 'freeze.json').read_text())
    assert sha(m.PREREG) == f['protocol_sha256'] == m.PREREG_SHA256
    for p, h in f['source_sha256'].items(): assert sha(p) == h, p
    for p, h in f['local_code_sha256'].items(): assert sha(H / p) == h, p
    for p, h in f['local_config_sha256'].items(): assert sha(H / p) == h, p
    print('freeze verified: %d sources, %d local code, %d configs' % (len(f['source_sha256']), len(f['local_code_sha256']), len(f['local_config_sha256'])), flush=True)
else:
    H = PUB / 'bare_active_und_abl_conf360_20261019_r1'; sys.path.insert(0, str(H)); m = load('setup_and_run_und_abl', H / 'setup_and_run_und_abl.py')
    m.verify_pins(); print('und_abl pins verified', len(m.PINS), flush=True)
eps = json.loads((H / 'selection360.json').read_text())['episodes']; ids = [eps[i]['identity_sha256'] for i in idx]
t0 = time.time()
job = m.launch(arm, gpu, idx, tag, arm, eps)
print('launched', job['pid'], job['out'], flush=True)
rc = job['proc'].wait(); job['log'].close(); t1 = time.time()
got = m.complete_ids(job['out'])
res = dict(arm=arm, tag=tag, indices=idx, identities=ids, exit_code=rc, seconds=t1 - t0, complete=sorted(got), run=str(job['out']))
print('worker exit', rc, 'seconds', round(t1 - t0, 1), 'complete', len(got), flush=True)
if rc == 0 and set(ids) == got:
    res['decisions_validated'] = m.validate(job['out'], ids)
    if arm not in ('E1', 'e1p1'): res['arm_audit'] = m.arm_audit(job['out'], arm, set(ids))
    print('capture validation passed', res['decisions_validated'], res.get('arm_audit'), flush=True)
Path(os.environ['HOME'], 'trial/active/result_%s_%s.json' % (arm, tag)).write_text(json.dumps(res, indent=1))
sys.exit(0 if rc == 0 and set(ids) == got else 1)
