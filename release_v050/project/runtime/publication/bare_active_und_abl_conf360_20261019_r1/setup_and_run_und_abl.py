"""UND-ABL CONF360 active-exploration controller (2026-10-19; PREREG_UND_ABLATIONS_ZH.md section 4, experiment B).
Seven navigation-ablation arms (abl_raw, abl_ws1/2/3, abl_nogate, abl_fshuf, abl_everyobs), each on its own closed-loop route on
all 360 CONF360 episodes (2520 routes), with the CONF360 passive recorder; per route shard: capture validation -> reference-
surface re-scoring with the CONF360 scorer -> score-completeness validation -> deletion of that shard's recorder frames
(deletion manifest kept).  Baselines (E1, e1p1) are NOT re-run (bare_active_osg_conf360_20261012_r1).

Derived from bare_active_osg_conf360_20261012_r1/setup_and_run.py (sha 8b8b2041): same selection (selection360.json,
byte-identical), chunks of 3, 500-action budget, /dev/shm request root per shard, recorder hook text, capture validation
(validate / validate_partial verbatim), free-memory-gated launches on GPUs 4/6/7 with live per-GPU caps, OOM re-queue of
missing indices only, failure stop without orphaning running shards, STOP_REQUEST, resume.
Arm behaviour = bare_paper_ablations_20261012_r2 (read-only, sha-pinned): its config() (run_paper_ablations_v1.py loaded with
P = the arm dir), its package_config.json arms (copied; only selection_file / active_experiment changed), its worker wrapper
e1p1abl_worker_entry_v1.py (copied; only the final exec line replaced by the recorder hook, exactly as CONF360 did for
e1p1_worker_entry_v1.py) and byte-identical copies of p1_proposals_abl.py, mh_policy_patch.py, writeoff_control.py,
redo_runner_entry_v1.py, ablation_arms.json.  Recorder: active_capture_abl.py (CONF360 recorder bound to p1_proposals_abl).
New here: 7 arms with configurable priority / order (interleaved = chunk-major, or arm-major), per-arm memory gates (live file),
scoring jobs (own caps / gate), disk guard, per-job GPU-memory peaks (process tree), the chunk pipeline, a pilot phase (chunk 0
of every arm captured + scored + validated + frames deleted before the full launch), prereg pin required for production.
Modes: setup [--replace] | selftest | smoke [--arms a,b] [--caps 4=2,6=2,7=2] | run [--caps ..] [--order ..] [--priority ..]
       | resume [--caps ..] | pin-prereg --file F | status"""
import collections, hashlib, importlib.util, json, os, shutil, signal, subprocess, sys, time, traceback
from pathlib import Path

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent; PUB = H.parent; R = PUB.parent
if str(H) not in sys.path:
    sys.path.insert(0, str(H))
import und_abl_chunk_pipeline as CP  # noqa: E402

ABL = PUB / 'bare_paper_ablations_20261012_r2'
CONF = PUB / 'bare_active_osg_conf360_20261012_r1'
NAV = PUB / 'bare_redo_closedloop_e1p1_20261008_r1'
UND = PUB / 'bare_redo_und_route_20261007_r1'
RED = PUB / 'active_redesign_20261012'
PREREG_DRAFT = PUB / 'und_abl_prereg_20261019' / 'PREREG_UND_ABLATIONS_ZH.md'
DRV = R / 'physbench_envs/envs/physbench-objectnav-habitat39/bin/python'
WRK = R / 'physbench_envs/envs/physbench-objectnav-mtu3d/bin/python'
ARMS = ('abl_raw', 'abl_ws1', 'abl_ws2', 'abl_ws3', 'abl_nogate', 'abl_fshuf', 'abl_everyobs')
DEFAULT_PRIORITY = ('abl_raw', 'abl_ws1', 'abl_nogate', 'abl_fshuf', 'abl_everyobs', 'abl_ws2', 'abl_ws3')
ORDERS = ('interleaved', 'arm-major')
N_SCENES = 36; N_EPISODES = 360; CHUNK = 3; MAX_STEPS = 500
SMOKE_INDEX = 86   # selection360 index used by the smoke (smoke output never enters the analysis)
SHM_ROOT = '/dev/shm/nav3r_active_und_abl_conf360_20261019/'
GPUS = (4, 6, 7)
DEFAULT_CAPS = {4: 6, 6: 6, 7: 6}; DEFAULT_SCORE_CAPS = {4: 1, 6: 1, 7: 1}
DEFAULT_GATES = dict({a: 14000 for a in ARMS}, abl_raw=8000, score=6000, floor=14336)   # MiB; live file controller_gates.json
DEFAULT_DISK = dict(max_pending_frame_gib=80.0, est_chunk_frame_gib=0.75, min_fs_free_gib=300.0)
WARMUP_S = 300; SCORE_WARMUP_S = 120; MAX_RETRIES = 3; SCORE_MAX_ATTEMPTS = 3; POLL_S = 30
OOM_SIGNS = ('out of memory', 'OutOfMemoryError', 'cudaErrorMemoryAllocation', 'CUDA error: out of memory')
WORKER = 'e1p1abl_worker_entry_v1.py'; RUNNER = 'run_paper_ablations_v1.py'
WRAPPER_FILES = ('redo_runner_entry_v1.py', 'p1_proposals_abl.py', 'mh_policy_patch.py', 'writeoff_control.py', 'ablation_arms.json')
ANCHOR = 'exec(compile(text, str(source), "exec"), dict(__name__="__main__", __file__=str(source)))'
ADDITION = '''sys.path.insert(0, str(P.parent))
import active_capture_abl as active_capture
text = active_capture.add_to_text(text, point=True)
if os.environ.get("NAV3R_ACTIVE_DRYRUN"):
    Path(os.environ["NAV3R_ACTIVE_DRYRUN"]).write_text(text)
    compile(text, str(source), "exec")
    sys.exit(0)
exec(compile(text, str(source), "exec"), dict(__name__="__main__", __file__=str(source), active_capture=active_capture))'''
PINS = {   # read-only sources, verified at setup and at every controller start
    ABL / RUNNER: 'd045fa4cc112dc51a88e22ded788898024a0706100389d660b37291293ac846c',
    ABL / WORKER: '1d8e9ec145925649b804c550c3a7dd49fe21fcaa6a79e7b7e08ae38b713f6cac',
    ABL / 'p1_proposals_abl.py': 'd36c0bec44ca025638148e699d3a7e888b1cc11aaac06bc10cae6937cdbe4a04',
    ABL / 'p1_proposals.py': '0a40ed5f75aca6f155eda17b9ef6ab27b42c0dfbcb1d1b5a5524e7242ce5a146',
    ABL / 'mh_policy_patch.py': '61a0593dd54d7ad310b6af94f7aed94d61a1b4622e553543155a6c0fadd6a15c',
    ABL / 'writeoff_control.py': 'acd893145c52ff09416a0347e86362dcea742185657af8d06537e73361573564',
    ABL / 'redo_runner_entry_v1.py': '5ab0be69f676a184f9ca9910af5a0f63eeac14db7388f98f732a1e8ce884a27c',
    ABL / 'ablation_arms.json': '78904087c988e17bf956842f08f79c4961e0348f77ad9a60722b122afcc48560',
    ABL / 'components_e1p1_v1.py': '937705a32e67ebcc23ab2e9916c7f280efac3c0a93cb94f96334ee8d51117086',
    ABL / 'package_config.json': '081235824128dac2fc1ec95905ab26db88764b385eeb76a51fda4db1a29e8788',
    ABL / 'PREREG_PAPER_ABLATIONS_ZH.md': '70f90bc613dd4b810f11e009de0d185035ad78d961e7a55726e6460c30b9d843',
    NAV / 'package_config.json': 'ed3054368fda25a0a51fe8bbfc44407b56bb0ae0a07c66923f54f45401633dee',
    CONF / 'selection360.json': 'ca48c2621fb9f2017fb12fd8deb6a3c0120c05fc6337a38d7eb671bc954a7e0a',
    CONF / 'active_capture.py': 'adce4bb99cf65c7c82be5ebb372ad447083e8d48047aca49d5b55f57e1fffaf5',
    CONF / 'setup_and_run.py': '8b8b20414b40cd758e4b2f5c80d31a4fdce54a36263643fda0c1327f39f31ccc',
    UND / 'und_support.py': '08b5eaaf6a79175d55b1216028ae8552b098cee41d623d5a648f5bbe5a14daf6',
    UND / 'label_v3_2.py': '046d4124c658b7ad11d42bdf4702c333f5c2523fc5ad7cf2ad334c263cbf96ea',
    RED / 'score_active_ref_v1.py': 'b41a677193460b43a4d7503e94f5ef659e0720649b9eeddc6058d3493b37421d',
    RED / 'analyze_active_ref_v1.py': '9e5ee745c88d5e1ca67e197ea82295ecb60829a56711aadcc28b2c6d939c1536',
    RED / 'run_rescore_v1.py': '9da6b2bddb99f43d519d750a63297eca7dde60da0de3c5eaf937020aa9d33fbb',
    PUB / 'bare_understanding_point_overlap_20261011_r1/score_points.py': 'a3e79679fa7b8ed54073f431fba7c244b2da4151fddf85a7ee4cb43a31af4b22',
    PUB / 'paper_ws_bank_20261012/ws_catalog.json': 'c2eb5af64b0ed0146a05237cca86d8c21437622d2f3c499ecf6f5ec7bfa8d863'}
LOCAL_CODE = ('setup_and_run_und_abl.py', 'und_abl_chunk_pipeline.py', 'active_capture_abl.py', 'score_active_ref_v1.py', 'build_und_abl_pkg_v1.py')
LOCAL_ANALYSIS = ('analyze_und_abl_active_v1.py', 'und_abl_smoke_check.py')   # recorded in freeze.json, not asserted by the controller
MIN_FREE_FLOOR_MIB = 14336   # standing rule: never launch a GPU job (route or scoring) on a GPU with < 14 GiB effective free
MODES = {
    'production': dict(prefix='', selection='selection360.json', status='status.json', started='controller_started.json',
                       lock='controller.lock', events='controller_events.jsonl', caps_file='controller_caps.json',
                       score_caps_file='controller_score_caps.json', gates_file='controller_gates.json', order_file='controller_order.json',
                       disk_file='controller_disk.json', scores='ref_scores', delete=True, pilot=True,
                       done_stage='routes_scored_frames_deleted_ready_analysis'),
    'smoke': dict(prefix='smoke_', selection='selection_smoke.json', status='smoke_status.json', started=None,
                  lock='smoke_controller.lock', events='smoke_events.jsonl', caps_file='smoke_caps.json',
                  score_caps_file='smoke_score_caps.json', gates_file='smoke_gates.json', order_file='smoke_order.json',
                  disk_file='smoke_disk.json', scores='smoke_ref_scores', delete=False, pilot=False, done_stage='smoke_complete')}


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, v):
    p = Path(p); t = p.with_suffix(p.suffix + '.tmp'); t.write_text(json.dumps(v, indent=2, default=str)); os.replace(t, p)


def load(name, p):
    spec = importlib.util.spec_from_file_location(name, p); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m); return m


def scores_root(mode): return H / MODES[mode]['scores'] / H.name   # <scores>/<package>/<armdir>/<tag>: analyze_active_ref_v1 layout


# ----------------------------------------------------------------------------------------------------------------- setup
def verify_pins():
    for p, h in PINS.items():
        assert sha(p) == h, ('pinned read-only source changed', str(p))


def check_arm_specs():
    """each ablation arm = the e1p1 (Nav3R) arm spec of the navigation package + exactly its ablation_arms.json control"""
    abl = json.loads((ABL / 'package_config.json').read_text()); nav = json.loads((NAV / 'package_config.json').read_text())
    ablc = json.loads((ABL / 'ablation_arms.json').read_text()); base = nav['arms']['e1p1']; out = {}
    for arm in ARMS:
        s = abl['arms'][arm]; a = ablc['arms'][arm]
        assert s['ablation'] == a and s['point_control'] == a['point_control'] and s['worker_entry'] == WORKER, arm
        diff = sorted(k for k in set(s) | set(base) if s.get(k) != base.get(k))
        p1diff = sorted(k for k in set(s['p1']) | set(base['p1']) if s['p1'].get(k) != base['p1'].get(k))
        allowed = {'worker_entry', 'description', 'ablation', 'p1', 'point_control'}
        assert set(diff) <= allowed, (arm, diff)
        assert ('point_control' in diff) == (a['point_control'] != base.get('point_control', 'none')), (arm, diff)
        assert ('p1' in diff) == bool(a.get('p1_override')) and set(p1diff) == set(a.get('p1_override') or {}), (arm, p1diff)
        for k, v in (a.get('p1_override') or {}).items():
            assert s['p1'][k] == v
        out[arm] = dict(spec_keys_differing_from_e1p1=diff, p1_keys_differing=p1diff, p1_control=a['p1_control'], point_control=a['point_control'],
                        update_schedule=a.get('update_schedule'))
    for k in ('code_root', 'provenance', 'navfix_navmesh_settings', 'mh_policy_patch_sha256', 'split'):
        assert abl[k] == nav[k], ('package config differs from the e1p1 package', k)
    assert abl['components']['sha256'] == nav['components']['sha256'] and abl['redo']['confirm_rule'] == nav['redo']['confirm_rule']
    for k, v in abl['code_sha256'].items():
        if '/' in k:
            assert nav['code_sha256'][k] == v and sha(Path(abl['code_root']) / k) == v, ('code root file', k)
    return out


ARMDIR_BUILT = ('package_config.json', WORKER) + WRAPPER_FILES


def build_armdir(arm, armdir, selection_name, dest=None):
    dest = dest or H / armdir; dest.mkdir()
    cfg = json.loads((ABL / 'package_config.json').read_text())
    assert arm in cfg['arms'] and cfg['arms'][arm]['worker_entry'] == WORKER
    orig = json.loads((ABL / 'package_config.json').read_text())
    cfg['selection_file'] = str(H / selection_name); cfg['active_experiment'] = str(PREREG_DRAFT)
    strip = lambda c: {k: v for k, v in c.items() if k not in ('selection_file', 'active_experiment')}
    assert strip(cfg) == strip(orig)
    save(dest / 'package_config.json', cfg)
    for name in WRAPPER_FILES:
        shutil.copyfile(ABL / name, dest / name); assert sha(dest / name) == sha(ABL / name) == PINS[ABL / name], name
    text = (ABL / WORKER).read_text(); assert text.count(ANCHOR) == 1
    (dest / WORKER).write_text(text.replace(ANCHOR, ADDITION))
    assert (dest / WORKER).read_text().replace(ADDITION, ANCHOR) == text, 'wrapper differs from the ablation wrapper beyond the recorder hook'


def armdirs(mode): return {a: MODES[mode]['prefix'] + a for a in ARMS}


def setup(replace=False):
    keep = set()
    if (H / 'freeze.json').exists():
        # re-setup after a code change: superseded files are moved to superseded_<utc>/; an arm dir is KEPT in place (with its smoke
        # runs) only if every built file is byte-identical to a fresh build from the pinned sources
        assert replace, 'freeze.json exists: pass --replace (superseded files are moved to superseded_<utc>/)'
        assert not any((H / a / 'runs').exists() for a in ARMS), 'production runs exist: refusing to rebuild'
        assert not (H / 'prereg_pin.json').exists(), 'prereg already pinned to this freeze'
        verify_pins()
        stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()); old = H / ('superseded_' + stamp); old.mkdir()
        tmp = old / '_fresh_build'; tmp.mkdir()
        for m in MODES:
            for arm, armdir in armdirs(m).items():
                if not (H / armdir).exists(): continue
                build_armdir(arm, armdir, MODES[m]['selection'], tmp / armdir)
                if all(sha(tmp / armdir / f) == sha(H / armdir / f) for f in ARMDIR_BUILT): keep.add(armdir)
        shutil.rmtree(tmp)   # created just above by this function
        for n in ['freeze.json', 'selection_smoke.json', 'setup_tests.json', 'status.json'] + \
                 [MODES[m]['prefix'] + a for m in MODES for a in ARMS if MODES[m]['prefix'] + a not in keep]:
            if (H / n).exists(): os.replace(H / n, old / n)
        for armdir in keep:   # the dry-run outputs of kept arm dirs are regenerated below; the old ones are kept here
            for f in ('patched_worker_dryrun.txt', 'ablation_worker_dryrun.txt', 'instrumentation_audit.json'):
                if (H / armdir / f).exists():
                    (old / armdir).mkdir(exist_ok=True); os.replace(H / armdir / f, old / armdir / f)
        save(old / 'superseded.json', dict(t=time.time(), kept_armdirs_identical=sorted(keep)))
    verify_pins()
    bm = json.loads((H / 'build_manifest.json').read_text())
    for name, d in bm['derived'].items():
        assert sha(H / name) == d['sha256'], ('derived file changed since build', name)
    sel = json.loads((H / 'selection360.json').read_text()); eps = sel['episodes']
    assert sha(H / 'selection360.json') == PINS[CONF / 'selection360.json'] and len(eps) == N_EPISODES
    assert len({e['identity_sha256'] for e in eps}) == N_EPISODES and len({e['scene_id'] for e in eps}) == N_SCENES
    ep = eps[SMOKE_INDEX]; s = dict(sel)
    s.update(episodes=[ep], episode_count=1, unique_scene_count=1, requires_unique_scenes=True, maximum_episodes_per_scene=1,
             selection_mode='und_abl_smoke_single_episode_of_selection360', category_counts={ep['object_category']: 1},
             scene_episode_counts={ep['scene_id']: 1},
             und_abl_smoke=dict(selection360_index=SMOKE_INDEX, identity_sha256=ep['identity_sha256'], parent=str(H / 'selection360.json'),
                                parent_sha256=sha(H / 'selection360.json'), note='smoke output is never analysed'))
    save(H / 'selection_smoke.json', s)
    specs = check_arm_specs()
    for mode in MODES:
        for arm, armdir in armdirs(mode).items():
            if armdir not in keep: build_armdir(arm, armdir, MODES[mode]['selection'])
    local = {n: sha(H / n) for n in LOCAL_CODE}; analysis = {n: sha(H / n) for n in LOCAL_ANALYSIS}
    cfgs = {str(p.relative_to(H)): sha(p) for p in sorted(H.glob('*/package_config.json'))}
    arm_files = {a + '/' + f: sha(H / a / f) for m in MODES for a in armdirs(m).values() for f in ARMDIR_BUILT}
    freeze = dict(schema='nav3r-und-abl-conf360-freeze/v1', created=time.time(), prereg_draft=str(PREREG_DRAFT), prereg_draft_sha256=sha(PREREG_DRAFT),
                  source_sha256={str(p): h for p, h in PINS.items()}, local_code_sha256=local, local_analysis_sha256_at_setup=analysis,
                  local_config_sha256=cfgs, arm_file_sha256=arm_files,
                  selection_sha256=sha(H / 'selection360.json'), smoke_selection_sha256=sha(H / 'selection_smoke.json'),
                  build_manifest_sha256=sha(H / 'build_manifest.json'), arm_specs=specs, arms=list(ARMS), default_priority=list(DEFAULT_PRIORITY),
                  episodes_per_arm=N_EPISODES, routes=len(ARMS) * N_EPISODES, chunk=CHUNK, max_steps=MAX_STEPS, smoke_index=SMOKE_INDEX,
                  baselines_not_rerun=str(CONF), result_selection=False)
    save(H / 'freeze.json', freeze)
    tests = dict(controller_selftest=selftest(), chunk_pipeline=CP.tests())
    import active_capture_abl
    tests['recorder_tests'] = active_capture_abl.tests()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
    code = ('import active_capture_abl as A, json; print(json.dumps(dict(same_input=A.test_same_input_proposer(), '
            'blocker=A.test_original_instrument_restores_gate(%r))))' % str(ABL / 'p1_proposals.py'))
    t = subprocess.run([str(WRK), '-B', '-c', code], cwd=H, capture_output=True, text=True, env=env)
    assert t.returncode == 0, t.stdout + t.stderr
    tests['same_input_tests'] = json.loads(t.stdout.strip().splitlines()[-1])
    t = subprocess.run([str(DRV), '-B', str(H / 'score_active_ref_v1.py'), '--tests'], cwd=H, capture_output=True, text=True, env=env)
    assert t.returncode == 0, t.stdout + t.stderr
    tests['scorer_tests'] = json.loads(t.stdout.strip().splitlines()[-1])
    t = subprocess.run([str(WRK), '-B', str(H / 'und_abl_smoke_check.py'), '--worker-tests'], cwd=H, capture_output=True, text=True, env=env)
    assert t.returncode == 0, t.stdout + t.stderr
    tests['worker_control_tests'] = json.loads(t.stdout.strip().splitlines()[-1])
    save(H / 'setup_tests.json', tests)
    import active_capture_abl as AC
    for mode in MODES:
        for arm, armdir in armdirs(mode).items():
            out, env2, text, prov = config(arm, 4, 'dryrun', armdir)
            assert not out.exists()
            env2['CUDA_VISIBLE_DEVICES'] = ''
            fin = H / armdir / 'patched_worker_dryrun.txt'; base = H / armdir / 'ablation_worker_dryrun.txt'
            p1 = subprocess.run([str(WRK), '-B', env2['NAV3R_BARE_WORKER']], env=dict(env2, NAV3R_ACTIVE_DRYRUN=str(fin)), capture_output=True, text=True)
            assert p1.returncode == 0, p1.stdout + p1.stderr
            p2 = subprocess.run([str(WRK), '-B', env2['NAV3R_BARE_WORKER']], env=dict(env2, NAV3R_REDO_DRYRUN=str(base)), capture_output=True, text=True)
            assert p2.returncode == 0, p2.stdout + p2.stderr
            assert fin.read_text() == AC.add_to_text(base.read_text(), point=True), 'patched worker != ablation worker + recorder hook'
            assert not out.exists()
            save(H / armdir / 'instrumentation_audit.json', dict(compiled=True, ablation_worker_source=str(ABL / WORKER), ablation_worker_sha256=PINS[ABL / WORKER],
                 wrapper_sha256=sha(env2['NAV3R_BARE_WORKER']), ablation_worker_text_sha256=sha(base), patched_worker_text_sha256=sha(fin),
                 patched_equals_ablation_text_plus_recorder_hook=True, p1_control=env2['NAV3R_P1_CONTROL'],
                 point_control=env2['OBJECTNAV_V26_POINT_CONTROL'], update_schedule=env2['OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE']))
    save(H / 'status.json', dict(stage='ready_smoke', tests_passed=True, updated=time.time()))
    print(json.dumps(dict(setup='ok', arms=list(ARMS), tests={k: v.get('passed', True) if isinstance(v, dict) else v for k, v in tests.items()})))


def pin_prereg(path):
    path = Path(path).resolve(); assert path.is_file()
    pin = H / 'prereg_pin.json'; assert not pin.exists(), 'prereg already pinned (move the old pin away explicitly)'
    save(pin, dict(file=str(path), sha256=sha(path), pinned=time.time(), freeze_sha256=sha(H / 'freeze.json')))
    print(json.dumps(json.loads(pin.read_text())))


# ----------------------------------------------------------------------------------------------------------------- launch
_CFG_MODS = {}


def config(arm, gpu, tag, armdir):
    # the navigation-ablation config() (read-only module, sha-pinned) with P = this package's arm dir, plus the CONF360 recorder
    # output dir and this package's /dev/shm request root
    if str(ABL) not in sys.path:
        sys.path.insert(0, str(ABL))
    m = _CFG_MODS.get(armdir)
    if m is None:
        m = _CFG_MODS[armdir] = load('_und_abl_config_' + armdir, ABL / RUNNER)
    m.P = H / armdir
    out, env, text, prov, flags = m.config(arm, gpu, tag)
    assert out == H / armdir / 'runs' / tag and flags == [] and env['OBJECTNAV_V26_MAX_STEPS'] == str(MAX_STEPS)
    assert env['NAV3R_BARE_ARM'] == arm and env['NAV3R_BARE_WORKER'] == str(H / armdir / WORKER)
    assert env['NAV3R_NAVFIX_RUNNER'] == str(H / armdir / 'redo_runner_entry_v1.py') and env['OBJECTNAV_V26_EVAL_ROOT'] == str(out)
    env['NAV3R_UNDERSTANDING_OUTPUT'] = str(out / 'understanding')
    env['NAV3R_NAVFIX_REQUEST_ROOT'] = SHM_ROOT + armdir + '_' + tag
    return out, env, text, prov


def launch(arm, gpu, indices, tag, armdir, eps, attempt=0):
    out, env, shell, prov = config(arm, gpu, tag, armdir); out.mkdir(parents=True, exist_ok=False)
    cmd = ['bash', '-s', '--', 'nav3r_zplusm_mtu3d', prov['adapter_checkpoint'], str(gpu), ','.join(map(str, indices)), 'rollout']
    log = (out / 'navigation.log').open('x')
    p = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    p.stdin.write(shell.encode()); p.stdin.close()
    t = time.time()
    save(out / 'launch.json', dict(pid=p.pid, arm=arm, armdir=armdir, gpu=gpu, indices=indices, attempt=attempt, started=t, max_steps=MAX_STEPS,
         identities=[eps[i]['identity_sha256'] for i in indices], command=cmd, shm=env['NAV3R_NAVFIX_REQUEST_ROOT'],
         p1_control=env['NAV3R_P1_CONTROL'], point_control=env['OBJECTNAV_V26_POINT_CONTROL'], update_schedule=env['OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE']))
    return dict(kind='route', proc=p, pid=p.pid, log=log, out=out, indices=indices, arm=arm, armdir=armdir, gpu=gpu, tag=tag, attempt=attempt,
                started=t, warmup=WARMUP_S)


def launch_score(sj, gpu, mode):
    o = scores_root(mode) / sj['armdir'] / sj['tag']; assert not o.exists(), ('score output exists', str(o))
    o.parent.mkdir(parents=True, exist_ok=True)
    log = (o.parent / (sj['tag'] + '.a%d.log' % sj['attempt'])).open('a')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    cmd = [str(DRV), '-B', str(H / 'score_active_ref_v1.py'), '--run', str(sj['run']), '--gpu', str(gpu), '--out', str(o)]
    p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    t = time.time()
    save(o.parent / (sj['tag'] + '.launch.json'), dict(pid=p.pid, run=str(sj['run']), out=str(o), gpu=gpu, started=t, attempt=sj['attempt'], command=cmd))
    return dict(sj, kind='score', proc=p, pid=p.pid, log=log, out=o, gpu=gpu, started=t, warmup=SCORE_WARMUP_S)


# ----------------------------------------------------------------------------------------------------------------- validation
# validate / complete_ids / validate_partial: verbatim from bare_active_osg_conf360_20261012_r1/setup_and_run.py
def complete(run):
    result = []
    for f in (run / 'rollout').glob('records_*.jsonl'):
        for line in f.open():
            if line.strip():
                r = json.loads(line)
                if r.get('status') == 'complete': result.append(r)
    return result


def validate(run, ids):
    rec = complete(run)
    assert len(rec) == len(ids) and {r['identity_sha256'] for r in rec} == set(ids)
    u = run / 'understanding'; rows = [json.loads(l) for l in (u / 'active_decisions.jsonl').read_text().splitlines()]
    assert len({(r['identity'], r['decision']) for r in rows}) == len(rows)
    assert {r['identity'] for r in rows} == set(ids)
    import numpy as np
    for r in rows:
        assert not r['labels_used_by_model'] and sha(r['points_path']) == r['points_sha256']
        z = np.load(r['points_path']); assert len(z['native_world']) == r['native_n'] and len(z['selected_world']) == r['selected_n']
        if not r['point_selected']: assert np.array_equal(z['native_world'], z['selected_world'])
        assert Path(r['observed_frame_manifest']).is_file() and r['observed_frame_count'] > 0
    save(run / 'capture_validation.json', dict(passed=True, episodes=len(rec), decisions=len(rows), gt_in_policy=False))
    return len(rows)


def complete_ids(run):
    out = set()
    for f in sorted((Path(run) / 'rollout').glob('records_*.jsonl')):
        with f.open() as fh:
            for line in fh:
                if not line.endswith('\n') or not line.strip(): continue
                r = json.loads(line)
                if r.get('status') == 'complete':
                    assert r['identity_sha256'] not in out, ('identity complete twice in one shard', str(run))
                    out.add(r['identity_sha256'])
    return out


def validate_partial(run, ids, reason):
    import numpy as np
    done = complete_ids(run); assert done <= set(ids)
    p = run / 'understanding' / 'active_decisions.jsonl'
    rows = [json.loads(l) for l in p.read_text().split('\n')[:-1]] if p.exists() else []
    keep = [r for r in rows if r['identity'] in done]
    assert len({(r['identity'], r['decision']) for r in keep}) == len(keep)
    assert {r['identity'] for r in keep} == done
    for r in keep:
        assert not r['labels_used_by_model'] and sha(r['points_path']) == r['points_sha256']
        z = np.load(r['points_path']); assert len(z['native_world']) == r['native_n'] and len(z['selected_world']) == r['selected_n']
        if not r['point_selected']: assert np.array_equal(z['native_world'], z['selected_world'])
        assert Path(r['observed_frame_manifest']).is_file() and r['observed_frame_count'] > 0
    save(run / 'capture_validation.json', dict(passed=True, partial=True, reason=reason, episodes=len(done), decisions=len(keep),
         complete_identities=sorted(done), incomplete_identities=sorted(set(ids) - done), gt_in_policy=False))
    return len(keep)
# ---- end verbatim


def arm_audit(run, arm, ids):
    """UND-ABL addition: the arm control is the one configured, and recorder point_selected == (P1 winner inserted and decision >= 4)"""
    spec = json.loads((run.parent.parent / 'package_config.json').read_text())['arms'][arm]; a = spec['ablation']
    rows = {(r['identity'], r['decision']): r for r in CP.jsonl(run / 'understanding' / 'active_decisions.jsonl') if r['identity'] in ids}
    aud = {}
    for x in CP.jsonl(run / 'actual_execution_audit.jsonl'):
        if x['identity_sha256'] not in ids: continue
        k = (x['identity_sha256'], int(x['decision_index'])); assert k not in aud, ('duplicate audit row', k)
        assert x['arm'] == arm and x['p1_control'] == a['p1_control'] and x['point_control'] == a['point_control'], (arm, k)
        assert x['p1_constants']['theta_q'] == spec['p1']['theta_q'] and x['p1_constants']['persist'] == spec['p1']['persist'], (arm, k)
        aud[k] = x
    assert set(aud) == set(rows), ('audit rows != recorder rows', len(set(aud) ^ set(rows)))
    ins = sum(x['p1_proposal_inserted'] for x in aud.values()); sel = 0
    for k, r in rows.items():
        assert bool(r['point_selected']) == (bool(aud[k]['p1_proposal_inserted']) and k[1] >= 4), ('point_selected', k)
        sel += bool(r['point_selected'])
    ws = [x['ws_donor'] for x in aud.values() if x.get('ws_donor')]
    if a['p1_control'].startswith('wrong_scene'):
        assert ws, 'wrong-scene arm without donor substitutions'
    return dict(decisions=len(rows), inserted=int(ins), point_selected=int(sel), ws_substitutions=len(ws))


# ----------------------------------------------------------------------------------------------------------------- scheduling
def gpu_free():
    x = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
    return {int(a): int(b) for a, b in [l.split(',') for l in x.strip().splitlines()]}


_PROC_RE = None


def gpu_apps():
    """per-pid GPU memory incl. graphics (type G: the Habitat renderer) parsed from the nvidia-smi process table; compute apps as fallback"""
    global _PROC_RE
    import re
    _PROC_RE = _PROC_RE or re.compile(r'^\|\s+(\d+)\s+\S+\s+\S+\s+(\d+)\s+([CG+]+)\s+.*?(\d+)MiB\s*\|\s*$')
    out = collections.Counter()
    try:
        for l in subprocess.check_output(['nvidia-smi'], text=True).splitlines():
            m = _PROC_RE.match(l)
            if m: out[int(m.group(2))] += int(m.group(4))
    except Exception:
        out = collections.Counter()
    if not out:
        x = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'], text=True)
        for l in x.strip().splitlines():
            if l.strip() and ',' in l:
                p, m = l.split(',')[:2]
                try: out[int(p)] += int(m)
                except ValueError: pass
    return out


def proc_children():
    kids = collections.defaultdict(list)
    for d in os.listdir('/proc'):
        if d.isdigit():
            try:
                with open('/proc/%s/stat' % d) as f: s = f.read()
                kids[int(s[s.rindex(')') + 2:].split()[1])].append(int(d))
            except (OSError, ValueError, IndexError):
                pass
    return kids


def tree(pid, kids):
    seen, todo = set(), [int(pid)]
    while todo:
        p = todo.pop()
        if p in seen: continue
        seen.add(p); todo.extend(kids.get(p, []))
    return seen


def sample_memory(active):
    try:
        apps = gpu_apps(); kids = proc_children()
    except Exception:
        return
    for j in active:
        m = sum(apps.get(p, 0) for p in tree(j['pid'], kids))
        j['gpu_mib_last'] = m; j['gpu_mib_peak'] = max(j.get('gpu_mib_peak', 0), m)


def alive(pid):
    try:
        os.kill(int(pid), 0); return True
    except (OSError, TypeError, ValueError):
        return False


def oom_text(txt): return any(s in txt for s in OOM_SIGNS)


def is_oom(run):
    txt = ''
    for f in [run / 'navigation.log'] + sorted(run.glob('rollout/*.stderr.log')):
        try:
            txt += f.read_text(errors='replace')[-20000:]
        except FileNotFoundError:
            pass
    return oom_text(txt)


def decide(rc, missing, oom, tries, adopted_dead=False):
    if not missing and (rc == 0 or adopted_dead): return 'ok'
    if missing and (oom or adopted_dead) and all(tries.get(i, 0) < MAX_RETRIES for i in missing): return 'requeue'
    return 'fail'


def job_key(j, order, prio):
    p = prio.index(j['arm'])
    return (0 if j['attempt'] else 1,) + ((j['chunk'], p) if order == 'interleaved' else (p, j['chunk']))


def chunk_jobs(n, arms, order, prio, chunk=CHUNK):
    jobs = [dict(arm=a, indices=list(range(i, min(i + chunk, n))), chunk=i, attempt=0) for i in range(0, n, chunk) for a in arms]
    return sorted(jobs, key=lambda j: job_key(j, order, prio))


def parse_caps(text, base=None):
    caps = dict(base or DEFAULT_CAPS)
    items = text.items() if isinstance(text, dict) else [x.split('=') for x in text.split(',') if x.strip()]
    for g, c in items:
        g, c = int(g), int(c)
        assert g in GPUS and 0 <= c <= 8, ('Habitat only on GPUs 4/6/7, cap 0..8', g, c)
        caps[g] = c
    return caps


def parse_gates(d, base=None):
    gates = dict(base or DEFAULT_GATES)
    for k, v in d.items():
        assert k in gates and 4000 <= int(v) <= 80000, ('gate', k, v)
        gates[k] = int(v)
    return gates


def floor_of(gates): return max(MIN_FREE_FLOOR_MIB, int(gates.get('floor', MIN_FREE_FLOOR_MIB)))


def parse_order(d, arms):
    order = d.get('order', 'interleaved'); prio = [a for a in d.get('priority', DEFAULT_PRIORITY) if a in arms]
    assert order in ORDERS and set(prio) == set(arms) and len(prio) == len(arms), ('order / priority', order, prio)
    return order, prio


def effective_free(free, active, gates, now):
    # jobs younger than their warm-up still count with their full gate (their memory may not be allocated yet)
    return {g: free.get(g, 0) - sum(gates['score' if j['kind'] == 'score' else j['arm']] for j in active
                                    if j['gpu'] == g and now - j['started'] < j.get('warmup', WARMUP_S)) for g in GPUS}


def plan_launches(pending, running_same_kind, eff, caps, gate_of, pilot_only=None, floor=MIN_FREE_FLOOR_MIB):
    # greedy in pending order; each job goes to the allowed GPU with the most effective free memory under its cap (eff is updated).
    # A launch needs effective free >= max(job gate, floor); the job then reserves its gate.
    count = {g: sum(j['gpu'] == g for j in running_same_kind) for g in GPUS}; plan = []
    floor = max(MIN_FREE_FLOOR_MIB, floor)
    for job in pending:
        if pilot_only is not None and job['chunk'] not in pilot_only: continue
        mib = gate_of(job)
        cand = [g for g in GPUS if count[g] < caps.get(g, 0) and eff[g] >= max(mib, floor)]
        if not cand: continue
        g = max(cand, key=lambda x: (eff[x], -x)); plan.append((job, g)); eff[g] -= mib; count[g] += 1
    return plan


def disk_blocked(pending_bytes, active_routes, disk, fs_free):
    gib = 1024 ** 3
    pend = pending_bytes / gib + len(active_routes) * disk['est_chunk_frame_gib']
    if pend > disk['max_pending_frame_gib']: return 'pending frames %.1f GiB > %.1f' % (pend, disk['max_pending_frame_gib'])
    if fs_free / gib < disk['min_fs_free_gib']: return 'filesystem free %.0f GiB < %.0f' % (fs_free / gib, disk['min_fs_free_gib'])
    return None


def selftest():
    prio = list(DEFAULT_PRIORITY); checks = 0
    jobs = chunk_jobs(N_EPISODES, ARMS, 'interleaved', prio)
    assert len(jobs) == len(ARMS) * N_EPISODES // CHUNK and [j['arm'] for j in jobs[:7]] == prio and all(j['chunk'] == 0 for j in jobs[:7]); checks += 1
    for a in ARMS:
        assert [i for j in jobs if j['arm'] == a for i in j['indices']] == list(range(N_EPISODES)); checks += 1
    jm = chunk_jobs(N_EPISODES, ARMS, 'arm-major', prio)
    assert [j['arm'] for j in jm[:120]] == ['abl_raw'] * 120 and jm[120]['arm'] == 'abl_ws1' and jm[-1]['arm'] == 'abl_ws3'; checks += 1
    rq = dict(arm='abl_ws3', indices=[7], chunk=6, attempt=1)
    assert sorted(jobs + [rq], key=lambda j: job_key(j, 'interleaved', prio))[0] is rq; checks += 1
    assert decide(0, [], False, {}) == 'ok' and decide(1, [5], True, {}) == 'requeue' and decide(1, [5], True, {5: 2}) == 'requeue'; checks += 1
    assert decide(1, [5], True, {5: 3}) == 'fail' and decide(1, [5, 6], True, {6: 3}) == 'fail' and decide(1, [5], False, {}) == 'fail'; checks += 1
    assert decide(0, [5], False, {}) == 'fail' and decide(1, [], False, {}) == 'fail' and decide(None, [5], False, {}, True) == 'requeue'; checks += 1
    assert oom_text('RuntimeError: CUDA error: out of memory') and not oom_text('ValueError: x'); checks += 1
    assert parse_caps('') == {4: 6, 6: 6, 7: 6} and parse_caps('4=2,7=0') == {4: 2, 6: 6, 7: 0} and parse_caps({'6': 1}) == {4: 6, 6: 1, 7: 6}; checks += 1
    for bad in ('5=1', '0=1', '3=1', '4=9', '6=-1'):
        try:
            parse_caps(bad)
        except AssertionError:
            checks += 1; continue
        raise RuntimeError('cap accepted: ' + bad)
    assert parse_gates({'abl_raw': 9000})['abl_raw'] == 9000 and parse_gates({})['abl_ws1'] == 14000; checks += 1
    for bad in ({'abl_coord': 9000}, {'abl_raw': 100}):
        try:
            parse_gates(bad)
        except AssertionError:
            checks += 1; continue
        raise RuntimeError('gate accepted')
    assert parse_order({}, ARMS) == ('interleaved', prio) and parse_order({'order': 'arm-major', 'priority': list(ARMS)}, ARMS)[0] == 'arm-major'; checks += 1
    assert parse_order({}, ('abl_ws2', 'abl_raw')) == ('interleaved', ['abl_raw', 'abl_ws2']); checks += 1
    gates = dict(DEFAULT_GATES); now = 1000.0; gate_of = lambda j: gates[j['arm']]
    pend = [dict(arm='abl_raw', indices=[0], chunk=0, attempt=0), dict(arm='abl_ws1', indices=[0], chunk=0, attempt=0), dict(arm='abl_ws1', indices=[3], chunk=3, attempt=0)]
    eff = effective_free({4: 20000, 6: 15000, 7: 0}, [], gates, now)
    assert [(j['arm'], j['chunk'], g) for j, g in plan_launches(pend, [], eff, DEFAULT_CAPS, gate_of)] == [('abl_raw', 0, 4), ('abl_ws1', 0, 6)]; checks += 1
    act = [dict(kind='route', arm='abl_ws1', gpu=4, started=now - 10, warmup=WARMUP_S), dict(kind='score', arm='abl_ws1', gpu=4, started=now - 10, warmup=SCORE_WARMUP_S)]
    eff = effective_free({4: 40000, 6: 0, 7: 0}, act, gates, now); assert eff[4] == 40000 - 14000 - 6000; checks += 1
    assert [(j['arm'], g) for j, g in plan_launches(pend, act[:1], eff, DEFAULT_CAPS, gate_of)] == [('abl_raw', 4)]; checks += 1
    eff = effective_free({4: 30000, 6: 0, 7: 0}, act, gates, now)   # 10000 effective < 14 GiB floor: nothing, not even abl_raw (8000)
    assert plan_launches(pend, act[:1], eff, DEFAULT_CAPS, gate_of) == []; checks += 1
    act2 = [dict(kind='route', arm='abl_ws1', gpu=4, started=now - WARMUP_S - 1, warmup=WARMUP_S)]
    eff = effective_free({4: 30000, 6: 0, 7: 0}, act2, gates, now)
    assert [(j['arm'], g) for j, g in plan_launches(pend, act2, eff, DEFAULT_CAPS, gate_of)] == [('abl_raw', 4), ('abl_ws1', 4)]; checks += 1
    eff = effective_free({4: 81000, 6: 81000, 7: 81000}, [], gates, now)
    assert len(plan_launches(pend, [], eff, {4: 1, 6: 0, 7: 0}, gate_of)) == 1; checks += 1
    eff = effective_free({4: 81000, 6: 81000, 7: 81000}, [], gates, now)
    assert [(j['chunk'], g) for j, g in plan_launches(pend, [], eff, DEFAULT_CAPS, gate_of, pilot_only={0})] == [(0, 4), (0, 6)]; checks += 1
    eff = effective_free({g: 81000 for g in range(8)}, [], gates, now)
    assert all(g in GPUS for j, g in plan_launches(pend * 9, [], eff, DEFAULT_CAPS, gate_of)); checks += 1
    sj = [dict(arm='abl_raw', chunk=0, attempt=0)]
    eff = effective_free({4: 10000, 6: 15000, 7: 0}, [], gates, now)
    assert [g for _, g in plan_launches(sj, [], eff, DEFAULT_SCORE_CAPS, lambda j: gates['score'])] == [6] and eff[6] == 9000; checks += 1
    assert floor_of({'floor': 1000}) == MIN_FREE_FLOOR_MIB and floor_of({'floor': 20000}) == 20000; checks += 1
    d = dict(DEFAULT_DISK); gib = 1024 ** 3
    assert disk_blocked(0, [], d, 1000 * gib) is None and disk_blocked(79 * gib, [1, 2], d, 1000 * gib) is not None; checks += 1
    assert disk_blocked(0, [], d, 100 * gib) is not None; checks += 1
    kids = {1: [2, 3], 3: [4], 4: [1]}; assert tree(1, kids) == {1, 2, 3, 4}; checks += 1
    return dict(passed=True, checks=checks, jobs=len(jobs))


# ----------------------------------------------------------------------------------------------------------------- controller
def run(mode='production', caps=None, resume=False, arms=None, order=None, priority=None):
    M = MODES[mode]
    f = json.loads((H / 'freeze.json').read_text())
    for p, h in f['source_sha256'].items(): assert sha(p) == h, ('source changed', p)
    for p, h in f['local_code_sha256'].items(): assert sha(H / p) == h, ('local code changed since setup', p)
    for p, h in f['local_config_sha256'].items(): assert sha(H / p) == h, p
    for p, h in f['arm_file_sha256'].items(): assert sha(H / p) == h, p
    assert sha(H / 'selection360.json') == f['selection_sha256'] and sha(H / 'selection_smoke.json') == f['smoke_selection_sha256']
    if mode == 'production':
        pin = json.loads((H / 'prereg_pin.json').read_text())   # written by `pin-prereg` after the final prereg appendix
        assert sha(pin['file']) == pin['sha256'] and pin['freeze_sha256'] == sha(H / 'freeze.json'), 'prereg pin / freeze changed'
        assert arms is None, 'production runs all 7 arms'
        started_file = H / M['started']
        assert started_file.exists() == bool(resume), ('a fresh run needs no start marker; resume needs one', str(started_file))
    else:
        assert not resume, 'smoke has no resume'
        started_file = None
    arms = tuple(arms or ARMS); assert set(arms) <= set(ARMS) and arms
    lock = H / M['lock']
    if lock.exists():
        holder = lock.read_text().strip()
        assert resume and not alive(holder), ('another controller holds the lock', holder)
        lock.unlink()
    fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd)
    try:
        return control(mode, M, dict(caps or DEFAULT_CAPS), resume, started_file, arms, order, priority)
    finally:
        lock.unlink()


def control(mode, M, caps, resume, started_file, arms, order0, prio0):
    eps = json.loads((H / M['selection']).read_text())['episodes']; n = len(eps)
    assert n == (N_EPISODES if mode == 'production' else 1)
    AD = {a: M['prefix'] + a for a in arms}
    ident = [e['identity_sha256'] for e in eps]; pos = {x: i for i, x in enumerate(ident)}
    status_file = H / M['status']; events = H / M['events']; sroot = scores_root(mode)
    scorer_sha = sha(H / 'score_active_ref_v1.py')

    def event(kind, **kw):
        with events.open('a') as fh: fh.write(json.dumps(dict(t=time.time(), kind=kind, **kw), default=str) + '\n')
    order, prio = parse_order(dict(order=order0 or 'interleaved', priority=prio0 or list(DEFAULT_PRIORITY)), arms)
    st = dict(stop=False, reason=None, phase='pilot' if M['pilot'] else 'full', free={}, caps=dict(caps), score_caps=dict(DEFAULT_SCORE_CAPS),
              gates=dict(DEFAULT_GATES), disk=dict(DEFAULT_DISK), order=order, prio=prio, disk_block=None, fs_free=None)

    def on_signal(signum, frame):
        st['stop'] = True; st['reason'] = st['reason'] or 'signal %d' % signum
    for sg in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP): signal.signal(sg, on_signal)
    retries = {a: {} for a in arms}; failures = []; active = []; done = {a: set() for a in arms}
    score_pending = []; score_active = []; pipe_done = set(); frames_pending = {}; pilot_runs = set(); peaks = []
    totals = dict(deleted_bytes=0, deleted_files=0, scored_states=0, scored_runs=0)

    def runs_of(a):
        d = H / AD[a] / 'runs'
        return sorted(p for p in d.iterdir() if p.is_dir()) if d.exists() else []

    def queue_score(a, out, tag, chunk, attempt=0):
        score_pending.append(dict(arm=a, armdir=AD[a], tag=tag, run=out, chunk=chunk, attempt=attempt))
    if not resume:
        if started_file is not None:
            save(started_file, dict(pid=os.getpid(), started=time.time(), mode=mode, caps={str(g): c for g, c in caps.items()}, order=order, priority=prio))
        pending = chunk_jobs(n, arms, order, prio); event('start', mode=mode, caps=caps, jobs=len(pending), arms=list(arms), order=order, priority=prio)
    else:
        prev = json.loads(status_file.read_text()) if status_file.exists() else {}
        for a, d in (prev.get('retries') or {}).items(): retries[a] = {int(k): int(v) for k, v in d.items()}
        totals.update(prev.get('pipeline_totals') or {})
        if prev.get('phase') == 'full': st['phase'] = 'full'
        for a in arms:
            for d in runs_of(a):
                if not (d / 'launch.json').exists(): continue
                L = json.loads((d / 'launch.json').read_text()); chunk = L['indices'][0] // CHUNK * CHUNK
                if (d / 'completion.json').exists():
                    if (d / 'capture_validation.json').exists():
                        got = complete_ids(d); done[a] |= {pos[x] for x in got}
                        if got and chunk == 0: pilot_runs.add((a, d.name))
                        if got and (d / 'chunk_pipeline.json').exists():
                            pipe_done.add((a, d.name))
                        elif got:
                            frames_pending[(a, d.name)] = CP.frame_bytes(d)
                            o = sroot / AD[a] / d.name; lj = sroot / AD[a] / (d.name + '.launch.json')
                            sl = json.loads(lj.read_text()) if lj.exists() else None
                            if sl is not None and alive(sl['pid']):
                                score_active.append(dict(kind='score', proc=None, pid=sl['pid'], log=None, out=o, gpu=sl['gpu'], started=sl['started'],
                                                         warmup=SCORE_WARMUP_S, arm=a, armdir=AD[a], tag=d.name, run=d, chunk=chunk, attempt=sl['attempt']))
                            elif (o / 'complete.json').exists():
                                queue_score(a, d, d.name, chunk, (sl or {}).get('attempt', 0)); score_pending[-1]['validate_only'] = True
                            else:
                                att = 0
                                if o.exists():
                                    att = (sl or {}).get('attempt', 0) + 1; os.replace(o, o.with_name(o.name + '.failed_a%d' % (att - 1)))
                                queue_score(a, d, d.name, chunk, att)
                    continue
                active.append(dict(kind='route', proc=None, pid=L['pid'], log=None, out=d, indices=L['indices'], arm=a, armdir=AD[a], gpu=L['gpu'], tag=d.name,
                                   attempt=L.get('attempt', 0), started=L['started'], warmup=WARMUP_S, chunk=chunk, dead_on_resume=not alive(L['pid'])))
        busy = {(j['arm'], i) for j in active for i in j['indices']}; pending = []
        for a in arms:
            groups = collections.defaultdict(list)
            for i in range(n):
                if i not in done[a] and (a, i) not in busy: groups[i // CHUNK * CHUNK].append(i)
            for c, inds in groups.items():
                pending.append(dict(arm=a, indices=inds, chunk=c, attempt=1 + max(retries[a].get(i, 0) for i in inds)))
        pending.sort(key=lambda j: job_key(j, order, prio))
        event('resume', adopted=[j['tag'] for j in active], adopted_scores=[j['tag'] for j in score_active], pending=len(pending),
              pending_scores=len(score_pending), done={a: len(v) for a, v in done.items()})

    def unique_tag(job):
        base = 'chunk_%03d' % job['chunk'] + ('_r%d' % job['attempt'] if job['attempt'] else ''); tag, k = base, 0
        while (H / AD[job['arm']] / 'runs' / tag).exists():
            k += 1; tag = '%s_x%d' % (base, k)
        return tag

    def finish(job, rc, adopted_dead):
        a = job['arm']; out = job['out']; ids = [ident[i] for i in job['indices']]
        got = complete_ids(out); missing = [i for i in job['indices'] if ident[i] not in got]
        oom = is_oom(out); dec = decide(rc, missing, oom, retries[a], adopted_dead)
        info = dict(exit_code=rc, adopted_dead=adopted_dead, finished=time.time(), indices=job['indices'], missing_indices=missing, oom=oom,
                    decision=dec, attempt=job['attempt'], gpu=job['gpu'], gpu_mib_peak=job.get('gpu_mib_peak'))
        try:
            info['decisions'] = validate(out, ids) if dec == 'ok' else validate_partial(out, ids, dec)
            info['arm_audit'] = arm_audit(out, a, got)
            done[a] |= {i for i in job['indices'] if ident[i] in got}
            if got:
                frames_pending[(a, job['tag'])] = CP.frame_bytes(out); queue_score(a, out, job['tag'], job['chunk'])
                if job['chunk'] == 0: pilot_runs.add((a, job['tag']))   # pilot passes when every chunk-0 run with routes is scored
        except Exception as e:
            info['validation_error'] = repr(e); dec = info['decision'] = 'fail'
        if dec == 'requeue':
            for i in missing: retries[a][i] = retries[a].get(i, 0) + 1
            pending.insert(0, dict(arm=a, indices=missing, chunk=job['chunk'], attempt=job['attempt'] + 1))
        elif dec == 'fail':
            failures.append(dict(kind='shard_failed', arm=a, tag=job['tag'], out=str(out), exit_code=rc, missing_indices=missing, oom=oom,
                                 error=info.get('validation_error'), t=time.time()))
            st['stop'] = True; st['reason'] = st['reason'] or 'shard failure (no new launches; running shards and scoring are supervised to the end)'
        shutil.rmtree(SHM_ROOT + AD[a] + '_' + job['tag'], ignore_errors=True)   # this shard's own request dir
        save(out / 'completion.json', info); event('finish', arm=a, tag=job['tag'], **info)
        peaks.append(dict(arm=a, tag=job['tag'], gpu=job['gpu'], peak_mib=job.get('gpu_mib_peak'), routes=len(got), minutes=round((time.time() - job['started']) / 60, 2)))

    def finish_score(sj, rc):
        a = sj['arm']; o = scores_root(mode) / sj['armdir'] / sj['tag']; run_dir = Path(sj['run'])
        info = dict(exit_code=rc, attempt=sj['attempt'], gpu=sj.get('gpu'), finished=time.time(), gpu_mib_peak=sj.get('gpu_mib_peak'))
        try:
            assert (rc == 0 or rc is None) and (o / 'complete.json').exists(), ('scorer failed', rc)
            res = CP.process(run_dir, o, delete=M['delete'], scorer_sha=scorer_sha)
            info.update(states=res['validation']['states'], deleted_bytes=0 if res['deletion']['dry_run'] else res['deletion']['bytes'],
                        deletion_files=res['deletion']['files'], dry_run=res['deletion']['dry_run'])
            pipe_done.add((a, sj['tag'])); frames_pending.pop((a, sj['tag']), None)
            totals['scored_runs'] += 1; totals['scored_states'] += res['validation']['states']
            if not res['deletion']['dry_run']:
                totals['deleted_bytes'] += res['deletion']['bytes']; totals['deleted_files'] += res['deletion']['files']
                frames_pending.pop((a, sj['tag']), None)
            event('scored', arm=a, tag=sj['tag'], **info)
        except Exception as e:
            info['error'] = repr(e); event('score_failed', arm=a, tag=sj['tag'], **info)
            if (run_dir / 'chunk_pipeline.json').exists() or any(run_dir.glob('frame_deletion_manifest*.jsonl')):
                failures.append(dict(kind='pipeline_failed_after_validation', arm=a, tag=sj['tag'], error=repr(e), t=time.time()))
                st['stop'] = True; st['reason'] = st['reason'] or 'chunk pipeline failure (frames kept where not yet deleted)'
            elif sj['attempt'] + 1 < SCORE_MAX_ATTEMPTS:
                if o.exists(): os.replace(o, o.with_name(o.name + '.failed_a%d' % sj['attempt']))
                queue_score(a, run_dir, sj['tag'], sj['chunk'], sj['attempt'] + 1)
            else:
                failures.append(dict(kind='scoring_failed', arm=a, tag=sj['tag'], error=repr(e), t=time.time()))
                st['stop'] = True; st['reason'] = st['reason'] or 'scoring failure (frames of that shard kept)'

    def live_files():
        for key, fn, parser in (('caps', 'caps_file', lambda d: parse_caps(d, caps)), ('score_caps', 'score_caps_file', lambda d: parse_caps(d, DEFAULT_SCORE_CAPS)),
                                ('gates', 'gates_file', lambda d: parse_gates(d)), ('disk', 'disk_file', lambda d: dict(DEFAULT_DISK, **{k: float(v) for k, v in d.items() if k in DEFAULT_DISK}))):
            cf = H / M[fn]
            if cf.exists():
                try: st[key] = parser(json.loads(cf.read_text()))
                except Exception as e: event('live_file_rejected', file=cf.name, error=repr(e))
        cf = H / M['order_file']
        if cf.exists():
            try:
                o2, p2 = parse_order(json.loads(cf.read_text()), arms)
                if (o2, p2) != (st['order'], st['prio']):
                    st['order'], st['prio'] = o2, p2; pending.sort(key=lambda j: job_key(j, o2, p2)); event('order_changed', order=o2, priority=p2)
            except Exception as e:
                event('live_file_rejected', file=cf.name, error=repr(e))

    def write_status(stage):
        gib = 1024 ** 3
        save(status_file, dict(stage=stage, mode=mode, phase=st['phase'], arms=list(arms), expected_routes=len(arms) * n,
             completed_routes=sum(len(v) for v in done.values()), completed_by_arm={a: len(v) for a, v in done.items()},
             active=[dict(pid=j['pid'], arm=j['arm'], gpu=j['gpu'], indices=j['indices'], tag=j['tag'], attempt=j['attempt'], age_s=round(time.time() - j['started']),
                          gpu_mib_peak=j.get('gpu_mib_peak')) for j in active],
             scoring_active=[dict(pid=j['pid'], arm=j['arm'], gpu=j['gpu'], tag=j['tag'], attempt=j['attempt'], age_s=round(time.time() - j['started'])) for j in score_active],
             pending_jobs=len(pending), pending_episodes=sum(len(j['indices']) for j in pending), scoring_pending=len(score_pending),
             pipeline_done_runs=len(pipe_done), pipeline_totals=totals, pending_frame_gib=round(sum(frames_pending.values()) / gib, 2),
             fs_free_gib=None if st['fs_free'] is None else round(st['fs_free'] / gib, 1), disk_block=st['disk_block'],
             retries={a: {str(i): c for i, c in d.items()} for a, d in retries.items() if d}, failures=failures,
             stop_requested=st['stop'], stop_reason=st['reason'], caps={str(g): c for g, c in st['caps'].items()},
             score_caps={str(g): c for g, c in st['score_caps'].items()}, gates=st['gates'], disk=st['disk'], order=st['order'], priority=st['prio'],
             gpu_free_mib={str(g): v for g, v in st['free'].items() if g in GPUS}, recent_job_peaks=peaks[-50:], controller_pid=os.getpid(), updated=time.time()))
    errors = 0
    while True:
        try:
            sample_memory(active + score_active)
            for job in list(active):
                if job['proc'] is not None:
                    rc = job['proc'].poll()
                    if rc is None: continue
                    adopted_dead = False
                else:
                    if not job.get('dead_on_resume') and alive(job['pid']): continue
                    rc = None; adopted_dead = True
                if job['log'] is not None: job['log'].close()
                active.remove(job); finish(job, rc, adopted_dead)
            for sj in list(score_active):
                if sj['proc'] is not None:
                    rc = sj['proc'].poll()
                    if rc is None: continue
                else:
                    if alive(sj['pid']): continue
                    rc = None
                if sj['log'] is not None: sj['log'].close()
                score_active.remove(sj); finish_score(sj, rc)
            for sj in [x for x in score_pending if x.get('validate_only')]:
                score_pending.remove(sj); finish_score(sj, 0)
            if (H / 'STOP_REQUEST').exists() and not st['stop']:
                st['stop'] = True; st['reason'] = 'STOP_REQUEST file'; event('stop_requested')
            if st['phase'] == 'pilot' and not failures and not any(j['chunk'] == 0 for j in active + pending) and pilot_runs and pilot_runs <= pipe_done:
                st['phase'] = 'full'; event('pilot_passed', runs=sorted(pilot_runs))
            live_files()
            try:
                st['fs_free'] = shutil.disk_usage(str(H)).free
            except OSError:
                st['fs_free'] = None
            if pending or score_pending:
                try:
                    st['free'] = gpu_free()
                except Exception as e:
                    st['free'] = {}; event('gpu_query_failed', error=repr(e))
                now = time.time(); eff = effective_free(st['free'], active + score_active, st['gates'], now)
                for sj, g in plan_launches(score_pending, score_active, eff, st['score_caps'], lambda j: st['gates']['score'], None, floor_of(st['gates'])):
                    try:
                        j = launch_score(sj, g, mode)
                    except Exception as e:
                        failures.append(dict(kind='score_launch_failed', tag=sj['tag'], error=repr(e), t=time.time()))
                        st['stop'] = True; st['reason'] = st['reason'] or 'score launch failure'; event('score_launch_failed', tag=sj['tag'], error=repr(e)); break
                    score_active.append(j); score_pending.remove(sj)
                    event('score_launch', arm=sj['arm'], tag=sj['tag'], gpu=g, attempt=sj['attempt'], pid=j['pid'])
                st['disk_block'] = disk_blocked(sum(frames_pending.values()), active, st['disk'], st['fs_free'] if st['fs_free'] is not None else 0)
                if not st['stop'] and pending and st['disk_block'] is None:
                    for job, g in plan_launches(pending, active, eff, st['caps'], lambda j: st['gates'][j['arm']], {0} if st['phase'] == 'pilot' else None,
                                                floor_of(st['gates'])):
                        tag = unique_tag(job)
                        try:
                            j = launch(job['arm'], g, job['indices'], tag, AD[job['arm']], eps, job['attempt'])
                        except Exception as e:
                            failures.append(dict(kind='launch_failed', arm=job['arm'], tag=tag, error=repr(e), t=time.time()))
                            st['stop'] = True; st['reason'] = st['reason'] or 'launch failure'; event('launch_failed', tag=tag, error=repr(e)); break
                        j['chunk'] = job['chunk']; active.append(j); pending.remove(job)
                        event('launch', arm=job['arm'], tag=tag, gpu=g, indices=job['indices'], attempt=job['attempt'], pid=j['pid'], free_mib=st['free'].get(g))
            errors = 0
        except Exception as e:
            errors += 1; event('controller_error', error=repr(e), traceback=traceback.format_exc())
            failures.append(dict(kind='controller_error', error=repr(e), t=time.time()))
            st['stop'] = True; st['reason'] = st['reason'] or 'controller error'
            if errors > 20:
                write_status('blocked'); raise
        running = 'smoke_running' if mode == 'smoke' else ('pilot_running' if st['phase'] == 'pilot' else 'full_routes_running')
        write_status(running if not st['stop'] else 'stopping_waiting_for_active')
        if not active and not score_active and not score_pending and (not pending or st['stop']): break
        time.sleep(POLL_S if mode == 'production' else 15)
    if all(len(done[a]) == n for a in arms) and not failures:
        for a in arms:
            seen = collections.Counter(); runs_ok = []
            for d in runs_of(a):
                if (d / 'capture_validation.json').exists():
                    got = complete_ids(d); seen.update(got)
                    if got: runs_ok.append(d)
            assert set(seen) == set(ident) and max(seen.values()) == 1, ('validated shards do not cover each identity exactly once', a)
            for d in runs_ok:
                cp = json.loads((d / 'chunk_pipeline.json').read_text()); assert cp['passed'] and cp['deletion']['dry_run'] == (not M['delete'])
        write_status(M['done_stage']); event('complete'); return True
    write_status('blocked' if failures else 'stopped'); event('end', failures=len(failures), stop_reason=st['reason'])
    return False


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['setup', 'selftest', 'smoke', 'run', 'resume', 'pin-prereg', 'status'])
    ap.add_argument('--replace', action='store_true')
    ap.add_argument('--caps', default='', help='per-GPU route-job caps, e.g. 4=6,6=6,7=6 (GPUs 4/6/7 only); live file controller_caps.json')
    ap.add_argument('--arms', default='', help='smoke only: comma-separated subset of arms')
    ap.add_argument('--order', default='', choices=['', 'interleaved', 'arm-major'])
    ap.add_argument('--priority', default='', help='comma-separated arm priority (default %s)' % ','.join(DEFAULT_PRIORITY))
    ap.add_argument('--file', default='')
    a = ap.parse_args()
    try:
        if a.mode == 'setup': setup(a.replace)
        elif a.mode == 'selftest': print(json.dumps(selftest()))
        elif a.mode == 'pin-prereg': pin_prereg(a.file)
        elif a.mode == 'status': print((H / 'status.json').read_text())
        else:
            smoke = a.mode == 'smoke'
            ok = run('smoke' if smoke else 'production', parse_caps(a.caps, {4: 2, 6: 2, 7: 2} if smoke else None), resume=a.mode == 'resume',
                     arms=[x for x in a.arms.split(',') if x] or None, order=a.order or None, priority=[x for x in a.priority.split(',') if x] or None)
            sys.exit(0 if ok else 3)
    except Exception as e:
        save(H / ('setup_error.json' if a.mode == 'setup' else ('smoke_' if a.mode == 'smoke' else '') + 'controller_last_error.json'),
             dict(mode=a.mode, error=repr(e), traceback=traceback.format_exc(), updated=time.time()))
        raise
