"""GT-alignment exclusion post (ADDENDUM_1_GT_ALIGNMENT_ZH.md).  Re-runs the ORIGINAL post chain of run_und_capture_v1_2
(label_v3_2 -> gt_cloud_v2_1 -> validate_run -> cleanup) on one formal run, with the identities listed in
GT_ALIGNMENT_EXCLUSIONS.json removed from complete_records() of the two label modules (nothing else patched).
Each habitat step runs in its own subprocess (as the scheduler does).
Usage: post_exclude_v1.py RUN GPU            (driver; writes completion_post_v1_2_<ts>.json)
       post_exclude_v1.py --step label|gt RUN OUT_LABEL OUT_GT   (internal)"""
import hashlib, importlib.util, json, os, shutil, subprocess, sys, time
from pathlib import Path

P = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(P))
EXCL = json.loads((P / 'GT_ALIGNMENT_EXCLUSIONS.json').read_text())
EXCLUDED = {e['identity_sha256'] for e in EXCL['excluded']}


def load(name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(P / f'{name}.py')); m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m; spec.loader.exec_module(m); return m


def patch_labels():
    load('und_support')
    for name in ('label_v3_1', 'label_v3_2'):
        L = load(name); orig = L.complete_records
        if getattr(orig, '_excl_patched', False):
            continue

        def patched(run, _orig=orig):
            return {k: v for k, v in _orig(run).items() if k not in EXCLUDED}
        patched._excl_patched = True
        L.complete_records = patched


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def step(kind, run, label_out, gt_out):
    patch_labels()
    if kind == 'label':
        n = sys.modules['label_v3_2'].evaluate(run, out_name=label_out); print('labelled rows', n); return 0
    M = load('run_und_capture_v1_2'); u = M.cfg()['und']
    G = load('gt_cloud_v2_1')
    G.export_run(run, range_min=u['gt_range_m'][0], range_max=u['gt_range_m'][1], stride=u['gt_stride'], dtg_tol=u['gt_dtg_tol_m'],
                 pos_tol=u['gt_pos_tol_m'], out_name=gt_out, sim_mode=u['gt_sim_mode'], label_dir=label_out)
    return 0


def driver(run, gpu):
    patch_labels()
    M = load('run_und_capture_v1_2')
    assert run.parent == P / 'runs', run
    assert int(gpu) in (4, 6, 7)
    free = M.gpu_free_mib(gpu); assert free >= M.POST_MIN_FREE_MIB, (gpu, free)
    M.verify_pins(M.cfg())
    lj = json.loads((run / 'launch.json').read_text()); eps = M.episodes()
    run_ids = {eps[i]['identity_sha256'] for i in lj['indices']}
    mine = EXCLUDED & run_ids; assert mine, 'no excluded identity belongs to this run'
    idx = [i for i in lj['indices'] if eps[i]['identity_sha256'] not in EXCLUDED]
    done = M.complete(run, lj['arm'])[lj['arm']]; assert all(eps[i]['identity_sha256'] in done for i in idx)
    u = M.cfg()['und']; label_out, gt_out = M.fresh_name(run, u['label_out']), M.fresh_name(run, u['gt_out'])
    # evidence: copy the failing frame(s) named in the exclusion list before cleanup deletes observed_frames/
    ev = P / 'gt_alignment_exclusions'; ev.mkdir(exist_ok=True)
    for e in EXCL['excluded']:
        if e['identity_sha256'] in mine:
            for f in (run / 'observed_frames').glob(f"{e['identity_sha256']}*/{e['failing_frame_sha256']}.npz"):
                dst = ev / f"{e['identity_sha256'][:16]}_{f.name}"
                if not dst.exists():
                    shutil.copy2(f, dst)
                assert sha(dst) == sha(f)
    t0 = time.time(); j = dict(post_version='v1.2', label_out=label_out, gt_out=gt_out, exclusion_post='post_exclude_v1.py', exclusion_post_sha256=sha(__file__),
                               exclusions_file_sha256=sha(P / 'GT_ALIGNMENT_EXCLUSIONS.json'), excluded_identities=sorted(mine), addendum='ADDENDUM_1_GT_ALIGNMENT_ZH.md')
    env = {k: v for k, v in os.environ.items() if not k.startswith(('OBJECTNAV_', 'NAV3R_'))}
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), MAGNUM_LOG='quiet', HABITAT_SIM_LOG='quiet', PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='4')
    for kind in ('label', 'gt'):
        with (run / f'{kind}_excl_v1.log.{int(time.time())}').open('x') as log:
            rc = subprocess.run([M.cfg()['und']['habitat_python'], str(Path(__file__).resolve()), '--step', kind, str(run), label_out, gt_out],
                                env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
        j[f'{kind}_exit'] = rc
        if rc != 0:
            break
    try:
        j['validation'] = M.validate_run(run, idx, kind='formal', require_post=(j.get('gt_exit') == 0), label_out=label_out, gt_out=gt_out)
        j['validated'] = bool(j.get('label_exit') == 0 and j.get('gt_exit') == 0)
    except Exception as e:  # noqa: BLE001
        j['validated'] = False; j['validation_error'] = repr(e)[:2000]
    if j['validated'] and M.cfg()['und']['delete_observed_frames_after_label']:
        j['cleanup'] = M.cleanup(run)
    j.update(run=str(run), indices=idx, gpu=int(gpu), gpu_free_mib_at_start=free, started=t0, finished=time.time(), scheduler='run_und_capture_v1_2.py (post chain via post_exclude_v1.py)')
    M.save(run / f'completion_post_v1_2_{int(t0)}.json', j)
    print(json.dumps({k: v for k, v in j.items() if k != 'cleanup'}, indent=1))
    return 0 if j['validated'] else 1


if __name__ == '__main__':
    if sys.argv[1] == '--step':
        sys.exit(step(sys.argv[2], Path(sys.argv[3]).resolve(), sys.argv[4], sys.argv[5]))
    sys.exit(driver(Path(sys.argv[1]).resolve(), int(sys.argv[2])))
