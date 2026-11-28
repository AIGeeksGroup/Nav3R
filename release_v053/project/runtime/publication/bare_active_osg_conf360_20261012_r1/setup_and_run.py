"""Isolated active-understanding controller; frozen original navigation plus passive exports."""
import collections, hashlib, importlib.util, json, os, shutil, subprocess, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent; PUB = H.parent; R = PUB.parent
NAV = PUB / 'bare_redo_closedloop_e1p1_20261008_r1'
MAIN = PUB / 'bare_redo_closedloop_20261007_r1'
UND = PUB / 'bare_redo_und_route_20261007_r1'
DRV = R / 'physbench_envs/envs/physbench-objectnav-habitat39/bin/python'
WRK = R / 'physbench_envs/envs/physbench-objectnav-mtu3d/bin/python'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p, v):
    t = p.with_suffix('.tmp'); t.write_text(json.dumps(v, indent=2)); os.replace(t, p)
def load(name, p):
    spec = importlib.util.spec_from_file_location(name, p); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m); return m
# ===================== CONF360 (2026-10-12): copy of the EXT360 setup_and_run.py with ranks 11..20 (build_conf360_v1.py) =====================
# ===================== EXT360 patched copy of bare_active_osg_e1p1_20261011_r1/setup_and_run.py =====================
# The original package is read-only provenance.  Per-run behaviour is unchanged: the production config() of each arm,
# the passive recorder (active_capture.py, byte-identical), the wrapper construction and the launch command are the
# original ones (wrapper files and the dry-run patched worker text are asserted byte-identical to the original package).
# Changed: selection (ranks 1..10 of the same per-scene hash order = 360 episodes, rank 0 = the original 36 excluded),
# new /dev/shm root, a scheduler for 720 routes (configurable per-GPU caps, per-arm free-memory gate, OOM re-queue of
# missing indices only, failure stop without orphaning running jobs, resume), freeze counts, and a smoke mode that re-runs
# rank-0 identities already run in the original package (arm dirs smoke_E1 / smoke_e1p1).
ORIG = PUB / 'bare_active_osg_e1p1_20261011_r1'
PREREG = H / 'PROTOCOL_ACTIVE_CONF360_CAPTURE_ZH.md'
PREREG_SHA256 = '42d2a32873e33c49b0963c86754245d01830db309f1cb9f6e16a9f6cf441f061'
HASH_PREFIX = 'active-osg-20261011-v1|'
RANKS = tuple(range(11, 21)); N_SCENES = 36; N_EPISODES = 360; CHUNK = 3
SMOKE_ORIG_INDICES = (12, 24, 27)   # rank-0 identities (ORIG/selection36.json) already complete in ORIG and in production
SHM_ROOT = '/dev/shm/nav3r_active_osg_conf360_20261012/'
GPUS = (4, 6, 7); DEFAULT_CAPS = {4: 4, 6: 4, 7: 4}; ARM_MIB = {'E1': 7000, 'e1p1': 14000}
WARMUP_S = 300; MAX_RETRIES = 3; POLL_S = 30
OOM_SIGNS = ('out of memory', 'OutOfMemoryError', 'cudaErrorMemoryAllocation', 'CUDA error: out of memory')
MODES = {
    'production': dict(arms={'E1': 'E1', 'e1p1': 'e1p1'}, selection='selection360.json', status='status.json',
                       started='controller_started.json', lock='controller.lock', events='controller_events.jsonl',
                       caps_file='controller_caps.json', pilot=True, done_stage='routes_complete_ready_semantic_scoring'),
    'smoke': dict(arms={'E1': 'smoke_E1', 'e1p1': 'smoke_e1p1'}, selection='selection_smoke_r0.json', status='smoke_status.json',
                  started='smoke_controller_started.json', lock='smoke_controller.lock', events='smoke_events.jsonl',
                  caps_file='smoke_caps.json', pilot=False, done_stage='smoke_routes_complete')}
WRAPPER_FILES = ('redo_runner_entry_v1.py', 'p1_proposals.py', 'mh_policy_patch.py', 'writeoff_control.py')


def rank_key(e): return hashlib.sha256((HASH_PREFIX + e['identity_sha256']).encode()).hexdigest()


def runner_file(arm): return 'run_redo_closedloop_v1_1.py' if arm == 'E1' else 'run_redo_closedloop_e1p1_v1.py'


def build_wrappers(arm, armdir, selection_name, sources):
    # the original setup() wrapper construction, into H/armdir; every file must equal the original package's file
    root = MAIN if arm == 'E1' else NAV; worker = cfg_worker(arm)
    dest = H / armdir; dest.mkdir()
    cfg = json.loads((root / 'package_config.json').read_text()); cfg['selection_file'] = str(H / selection_name)
    cfg['active_experiment'] = str(PREREG)
    orig_cfg = json.loads((ORIG / arm / 'package_config.json').read_text())
    strip = lambda c: {k: v for k, v in c.items() if k not in ('selection_file', 'active_experiment')}
    assert strip(cfg) == strip(orig_cfg), ('package_config differs from the original package beyond selection/protocol', armdir)
    save(dest / 'package_config.json', cfg)
    for name in [worker] + list(WRAPPER_FILES):
        src = root / name
        if not src.exists(): src = NAV / name
        sources[str(src)] = sha(src)
        if name != worker:
            shutil.copyfile(src, dest / name)
        else:
            text = src.read_text(); anchor = 'exec(compile(text, str(source), "exec"), dict(__name__="__main__", __file__=str(source)))'
            assert text.count(anchor) == 1
            addition = f'''sys.path.insert(0, str(P.parent))
import active_capture
text = active_capture.add_to_text(text, point={arm == 'e1p1'})
if os.environ.get("NAV3R_ACTIVE_DRYRUN"):
    Path(os.environ["NAV3R_ACTIVE_DRYRUN"]).write_text(text)
    compile(text, str(source), "exec")
    sys.exit(0)
exec(compile(text, str(source), "exec"), dict(__name__="__main__", __file__=str(source), active_capture=active_capture))'''
            (dest / name).write_text(text.replace(anchor, addition))
        assert sha(dest / name) == sha(ORIG / arm / name), ('wrapper file differs from the original package', armdir, name)


def setup():
    assert not (H / 'freeze.json').exists(), 'do not replace an existing protocol'
    assert sha(PREREG) == PREREG_SHA256, 'frozen preregistration copy differs'
    parent = NAV / 'selection1000.json'
    selection = json.loads(parent.read_text()); groups = collections.defaultdict(list)
    for e in selection['episodes']: groups[e['scene_id']].append(e)
    assert len(groups) == N_SCENES
    scenes = sorted(groups); order = {s: sorted(groups[s], key=rank_key) for s in scenes}
    orig36 = json.loads((ORIG / 'selection36.json').read_text())['episodes']
    assert [e['identity_sha256'] for e in orig36] == [order[s][0]['identity_sha256'] for s in scenes], 'rank 0 must reproduce the original 36'
    assert min(len(v) for v in order.values()) > max(RANKS)
    eps = [order[s][k] for k in RANKS for s in scenes]; ranks = [k for k in RANKS for s in scenes]
    ids = [e['identity_sha256'] for e in eps]; old = {e['identity_sha256'] for e in orig36}
    assert len(eps) == N_EPISODES and len(set(ids)) == N_EPISODES and not (set(ids) & old), 'no original identity may be re-selected'
    ext = {e['identity_sha256'] for e in json.loads((PUB / 'bare_active_osg_ext360_20261011_r1' / 'selection360.json').read_text())['episodes']}
    assert len(ext) == 360 and not (set(ids) & ext), 'CONF360: no EXT360 (dev) identity may be re-selected'
    per_scene = collections.Counter(e['scene_id'] for e in eps); per_cat = collections.Counter(e['object_category'] for e in eps)
    assert len(per_scene) == N_SCENES and set(per_scene.values()) == {len(RANKS)}
    s = dict(selection)
    s.update(episodes=eps, episode_count=N_EPISODES, unique_scene_count=N_SCENES, requires_unique_scenes=False,
             selection_mode='scene_balanced_identity_hash_ranks_11_to_20_no_outcome', maximum_episodes_per_scene=len(RANKS),
             category_counts=dict(sorted(per_cat.items())), scene_episode_counts=dict(sorted(per_scene.items())),
             ext360=dict(rule="within each scene of the parent selection: ascending sha256('active-osg-20261011-v1|' + identity_sha256); rank 0 = the original 36",
                         ranks=list(RANKS), episode_ranks=ranks, order='rank-major: rank 1 of the 36 sorted scenes, then rank 2, ...',
                         excluded_rank0_selection=str(ORIG / 'selection36.json'), excluded_rank0_selection_sha256=sha(ORIG / 'selection36.json'),
                         excluded_rank0_identities=len(old), overlap_with_rank0=0, parent_selection=str(parent), parent_selection_file_sha256=sha(parent),
                         selection_sha256_field='inherited from the parent selection exactly as in the original package (the runner only records it)'))
    save(H / 'selection360.json', s)
    smoke = [orig36[i] for i in SMOKE_ORIG_INDICES]; sid = {e['identity_sha256'] for e in smoke}
    assert sid <= old and not (sid & set(ids))
    for arm in ('E1', 'e1p1'):
        ran = set().union(*[complete_ids(d) for d in (ORIG / arm / 'runs').iterdir() if d.is_dir()])
        assert sid <= ran, ('smoke identities must already be complete in the original package', arm)
    s2 = dict(selection)
    s2.update(episodes=smoke, episode_count=len(smoke), unique_scene_count=len({e['scene_id'] for e in smoke}), requires_unique_scenes=True,
              selection_mode='smoke_reuse_of_rank0_identities_already_run_in_original', maximum_episodes_per_scene=1,
              category_counts=dict(sorted(collections.Counter(e['object_category'] for e in smoke).items())),
              scene_episode_counts=dict(sorted(collections.Counter(e['scene_id'] for e in smoke).items())),
              ext360_smoke=dict(original_selection36_indices=list(SMOKE_ORIG_INDICES), note='rank-0 identities only; no rank 1..10 identity'))
    save(H / 'selection_smoke_r0.json', s2)
    sources = {}
    for mode in ('production', 'smoke'):
        for arm, armdir in MODES[mode]['arms'].items():
            build_wrappers(arm, armdir, MODES[mode]['selection'], sources)
    sources[str(UND / 'und_support.py')] = sha(UND / 'und_support.py')
    sources[str(UND / 'label_v3_2.py')] = sha(UND / 'label_v3_2.py')
    for root in [NAV, MAIN]:
        sources[str(root / 'package_config.json')] = sha(root / 'package_config.json')
        cfg = json.loads((root / 'package_config.json').read_text())
        for name, val in cfg['code_sha256'].items():
            if '/' in name: assert sha(Path(cfg['code_root']) / name) == val
    assert sources == json.loads((ORIG / 'freeze.json').read_text())['source_sha256'], 'production sources drifted since the original package'
    assert sha(H / 'active_capture.py') == sha(ORIG / 'active_capture.py')
    configs = {str(p.relative_to(H)): sha(p) for p in sorted(H.glob('*/package_config.json'))}
    configs.update({n: sha(H / n) for n in ('selection360.json', 'selection_smoke_r0.json')})
    freeze = dict(protocol_file=str(PREREG), protocol_sha256=sha(PREREG), selection_sha256=sha(H / 'selection360.json'),
                  smoke_selection_sha256=sha(H / 'selection_smoke_r0.json'), source_sha256=sources,
                  local_code_sha256={str(p.relative_to(H)): sha(p) for p in sorted(H.rglob('*.py'))}, local_config_sha256=configs,
                  original_package=str(ORIG), original_freeze_sha256=sha(ORIG / 'freeze.json'),
                  scene_count=N_SCENES, episode_count_per_arm=N_EPISODES, ranks=list(RANKS), routes=2 * N_EPISODES, chunk=CHUNK,
                  smoke_episode_count_per_arm=len(smoke), max_steps=500, created=time.time(), result_selection=False)
    save(H / 'freeze.json', freeze)
    import active_capture
    save(H / 'cpu_tests.json', active_capture.tests())
    save(H / 'controller_selftest.json', selftest())
    test = subprocess.run([str(WRK), '-c', 'import active_capture,json; print(json.dumps(active_capture.test_same_input_proposer()))'],
                          cwd=H, capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1'))
    assert test.returncode == 0, test.stdout+test.stderr
    save(H / 'same_input_tests.json', json.loads(test.stdout.strip().splitlines()[-1]))
    for mode in ('production', 'smoke'):
        for arm, armdir in MODES[mode]['arms'].items():
            root = MAIN if arm == 'E1' else NAV
            sys.path.insert(0, str(root)); mod = load('_config_' + armdir, root / runner_file(arm)); mod.P = H / armdir
            out, env, text, prov, flags = mod.config(arm, 4, 'dryrun')
            env['NAV3R_ACTIVE_DRYRUN'] = str(H / armdir / 'patched_worker.py')
            proc = subprocess.run([str(WRK), env['NAV3R_BARE_WORKER']], env=env, capture_output=True, text=True)
            assert proc.returncode == 0, proc.stdout + proc.stderr
            assert sha(H / armdir / 'patched_worker.py') == sha(ORIG / arm / 'patched_worker.py'), ('patched worker differs from the original package', armdir)
            save(H / armdir / 'instrumentation_audit.json', dict(compiled=True, original_worker_sha256=sources[str(root / cfg_worker(arm))],
                 passive_wrapper_sha256=sha(env['NAV3R_BARE_WORKER']), patched_source_sha256=sha(env['NAV3R_ACTIVE_DRYRUN']),
                 patched_source_identical_to_original_package=True))
    save(H / 'status.json', dict(stage='ready_paired_smoke', tests_passed=True))
def cfg_worker(arm): return 'e1_worker_entry_redo_v1.py' if arm == 'E1' else 'e1p1_worker_entry_v1.py'
def config(arm, gpu, tag, armdir=None):
    # original config() plus the arm directory (production E1/e1p1 or smoke_E1/smoke_e1p1) and the EXT360 /dev/shm root
    armdir = armdir or arm
    root = MAIN if arm == 'E1' else NAV
    sys.path.insert(0, str(root))
    m = load('_schedule_' + arm, root / runner_file(arm))
    m.P = H / armdir; out, env, text, prov, flags = m.config(arm, gpu, tag)
    assert flags == [] and env['OBJECTNAV_V26_MAX_STEPS'] == '500'
    env['NAV3R_UNDERSTANDING_OUTPUT'] = str(out / 'understanding')
    env['NAV3R_NAVFIX_REQUEST_ROOT'] = SHM_ROOT + armdir + '_' + tag
    return out, env, text, prov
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
    # robust form of complete() for shards that may have been killed: an unterminated final line is ignored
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
    # shard that did not finish all its indices: validate the recorder output of the identities that did complete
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
def launch(arm, gpu, indices, tag, armdir, eps, attempt=0):
    # original launch(): same config(), policy, adapter argument, bash -s command and patched shell text
    out, env, shell, prov = config(arm, gpu, tag, armdir); out.mkdir(parents=True, exist_ok=False)
    policy = 'mtu3d_baseline' if arm == 'E1' else 'nav3r_zplusm_mtu3d'
    cmd = ['bash', '-s', '--', policy, prov['adapter_checkpoint'], str(gpu), ','.join(map(str, indices)), 'rollout']
    log = (out / 'navigation.log').open('x')
    p = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    p.stdin.write(shell.encode()); p.stdin.close()
    t = time.time()
    save(out / 'launch.json', dict(pid=p.pid, arm=arm, armdir=armdir, gpu=gpu, indices=indices, attempt=attempt, started=t, max_steps=500,
         identities=[eps[i]['identity_sha256'] for i in indices], command=cmd))
    return dict(proc=p, pid=p.pid, log=log, out=out, indices=indices, arm=arm, armdir=armdir, gpu=gpu, tag=tag, attempt=attempt, started=t)
def gpu_free():
    x = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
    return {int(a): int(b) for a,b in [l.split(',') for l in x.strip().splitlines()]}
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
    # 'ok' | 'requeue' | 'fail'.  OOM: re-queue only the missing indices while each has < MAX_RETRIES retries.
    # adopted_dead: a shard of a previous controller found dead on `resume` (exit code unknown) is treated like an OOM.
    if not missing and (rc == 0 or adopted_dead): return 'ok'
    if missing and (oom or adopted_dead) and all(tries.get(i, 0) < MAX_RETRIES for i in missing): return 'requeue'
    return 'fail'
def chunk_jobs(n, chunk=CHUNK):
    return [dict(arm=a, indices=list(range(i, min(i + chunk, n))), chunk=i, attempt=0) for i in range(0, n, chunk) for a in ('E1', 'e1p1')]
def parse_caps(text, base=None):
    caps = dict(base or DEFAULT_CAPS)
    items = text.items() if isinstance(text, dict) else [x.split('=') for x in text.split(',') if x.strip()]
    for g, c in items:
        g, c = int(g), int(c)
        assert g in GPUS and 0 <= c <= 8, ('Habitat only on GPUs 4/6/7, cap 0..8', g, c)
        caps[g] = c
    return caps
def plan_launches(pending, active, free, caps, now, pilot_only=None):
    # greedy in pending order; each job goes to the allowed GPU with the most effective free memory that is under its cap.
    # Jobs younger than WARMUP_S still count with their full gate (their memory may not be allocated yet).
    eff = {g: free.get(g, 0) - sum(ARM_MIB[j['arm']] for j in active if j['gpu'] == g and now - j['started'] < WARMUP_S) for g in GPUS}
    count = {g: sum(j['gpu'] == g for j in active) for g in GPUS}
    plan = []
    for job in pending:
        if pilot_only is not None and job['chunk'] not in pilot_only: continue
        mib = ARM_MIB[job['arm']]
        cand = [g for g in GPUS if count[g] < caps.get(g, 0) and eff[g] >= mib]
        if not cand: continue
        g = max(cand, key=lambda x: (eff[x], -x)); plan.append((job, g)); eff[g] -= mib; count[g] += 1
    return plan
def selftest():
    jobs = chunk_jobs(N_EPISODES); checks = 0
    assert len(jobs) == 2 * N_EPISODES // CHUNK and [j['arm'] for j in jobs[:4]] == ['E1', 'e1p1', 'E1', 'e1p1']; checks += 1
    for a in ('E1', 'e1p1'):
        assert [i for j in jobs if j['arm'] == a for i in j['indices']] == list(range(N_EPISODES)); checks += 1
    assert all(len(j['indices']) == CHUNK for j in jobs) and jobs[0]['chunk'] == jobs[1]['chunk'] == 0; checks += 1
    assert decide(0, [], False, {}) == 'ok' and decide(1, [5], True, {}) == 'requeue' and decide(1, [5], True, {5: 2}) == 'requeue'; checks += 1
    assert decide(1, [5], True, {5: 3}) == 'fail' and decide(1, [5, 6], True, {6: 3}) == 'fail' and decide(1, [5], False, {}) == 'fail'; checks += 1
    assert decide(0, [5], False, {}) == 'fail' and decide(1, [], False, {}) == 'fail' and decide(1, [], True, {}) == 'fail'; checks += 1
    assert decide(None, [5], False, {}, True) == 'requeue' and decide(None, [], False, {}, True) == 'ok'; checks += 1
    assert oom_text('RuntimeError: CUDA error: out of memory') and oom_text('torch.cuda.OutOfMemoryError: CUDA') and not oom_text('ValueError: x'); checks += 1
    assert parse_caps('') == {4: 4, 6: 4, 7: 4} and parse_caps('4=2,7=0') == {4: 2, 6: 4, 7: 0} and parse_caps({'6': 1}) == {4: 4, 6: 1, 7: 4}; checks += 1
    for bad in ('5=1', '0=1', '3=1', '4=9', '6=-1'):
        try:
            parse_caps(bad)
        except AssertionError:
            checks += 1; continue
        raise RuntimeError('cap accepted: ' + bad)
    now = 1000.0
    pend = [dict(arm='E1', indices=[0], chunk=0, attempt=0), dict(arm='e1p1', indices=[0], chunk=0, attempt=0), dict(arm='e1p1', indices=[3], chunk=3, attempt=0)]
    plan = plan_launches(pend, [], {4: 20000, 6: 15000, 7: 0}, {4: 4, 6: 4, 7: 4}, now)
    assert [(j['arm'], j['chunk'], g) for j, g in plan] == [('E1', 0, 4), ('e1p1', 0, 6)]; checks += 1
    plan = plan_launches(pend, [dict(arm='e1p1', gpu=4, started=now - 10)], {4: 30000, 5: 81000, 6: 0, 7: 0}, {4: 4, 6: 4, 7: 4}, now)
    assert [(j['arm'], g) for j, g in plan] == [('E1', 4)]; checks += 1
    plan = plan_launches(pend, [dict(arm='e1p1', gpu=4, started=now - WARMUP_S - 1)], {4: 30000, 6: 0, 7: 0}, {4: 4, 6: 4, 7: 4}, now)
    assert [(j['arm'], g) for j, g in plan] == [('E1', 4), ('e1p1', 4)]; checks += 1
    assert len(plan_launches(pend, [], {4: 81000, 6: 81000, 7: 81000}, {4: 1, 6: 0, 7: 0}, now)) == 1; checks += 1
    plan = plan_launches(pend, [], {4: 81000, 6: 81000, 7: 81000}, {4: 4, 6: 4, 7: 4}, now, pilot_only={0})
    assert [(j['chunk'], g) for j, g in plan] == [(0, 4), (0, 6)]; checks += 1
    assert all(g in GPUS for j, g in plan_launches(pend * 9, [], {g: 81000 for g in range(8)}, DEFAULT_CAPS, now)); checks += 1
    return dict(passed=True, checks=checks, jobs=len(jobs))
def run(mode='production', caps=None, resume=False):
    M = MODES[mode]
    f = json.loads((H / 'freeze.json').read_text())
    assert sha(PREREG) == f['protocol_sha256'] == PREREG_SHA256
    for p, h in f['source_sha256'].items(): assert sha(p) == h, p
    for p, h in f['local_code_sha256'].items(): assert sha(H / p) == h, p
    for p, h in f['local_config_sha256'].items(): assert sha(H / p) == h, p
    started_file = H / M['started']
    assert started_file.exists() == bool(resume), ('a fresh run needs no start marker; resume needs one', str(started_file))
    lock = H / M['lock']
    if lock.exists():
        holder = lock.read_text().strip()
        assert resume and not alive(holder), ('another controller holds the lock', holder)
        lock.unlink()
    fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd)
    try:
        return control(mode, M, dict(caps or DEFAULT_CAPS), resume, started_file)
    finally:
        lock.unlink()
def control(mode, M, caps, resume, started_file):
    import signal, traceback
    eps = json.loads((H / M['selection']).read_text())['episodes']; n = len(eps)
    assert n == (N_EPISODES if mode == 'production' else len(SMOKE_ORIG_INDICES))
    ident = {a: [e['identity_sha256'] for e in eps] for a in M['arms']}
    status_file = H / M['status']; events = H / M['events']
    def event(kind, **kw):
        with events.open('a') as fh: fh.write(json.dumps(dict(t=time.time(), kind=kind, **kw), default=str) + '\n')
    st = dict(stop=False, reason=None, phase='pilot' if M['pilot'] else 'full', free={}, caps=dict(caps))
    def on_signal(signum, frame):
        st['stop'] = True; st['reason'] = st['reason'] or 'signal %d' % signum
    for sg in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP): signal.signal(sg, on_signal)
    retries = {a: {} for a in M['arms']}; failures = []; active = []; done = {a: set() for a in M['arms']}
    if not resume:
        save(started_file, dict(pid=os.getpid(), started=time.time(), mode=mode, caps={str(g): c for g, c in caps.items()}))
        pending = chunk_jobs(n); event('start', mode=mode, caps=caps, jobs=len(pending))
    else:
        prev = json.loads(status_file.read_text()) if status_file.exists() else {}
        for a, d in (prev.get('retries') or {}).items(): retries[a] = {int(k): int(v) for k, v in d.items()}
        for a, armdir in M['arms'].items():
            pos = {x: i for i, x in enumerate(ident[a])}
            for d in sorted((H / armdir / 'runs').iterdir()) if (H / armdir / 'runs').exists() else []:
                if not (d / 'launch.json').exists(): continue
                L = json.loads((d / 'launch.json').read_text())
                if (d / 'completion.json').exists():
                    if (d / 'capture_validation.json').exists(): done[a] |= {pos[x] for x in complete_ids(d)}
                    continue
                chunk = L['indices'][0] // CHUNK * CHUNK
                active.append(dict(proc=None, pid=L['pid'], log=None, out=d, indices=L['indices'], arm=a, armdir=armdir, gpu=L['gpu'], tag=d.name,
                                   attempt=L.get('attempt', 0), started=L['started'], chunk=chunk, dead_on_resume=not alive(L['pid'])))
        busy = {(j['arm'], i) for j in active for i in j['indices']}; pending = []
        for a in M['arms']:
            groups = collections.defaultdict(list)
            for i in range(n):
                if i not in done[a] and (a, i) not in busy: groups[i // CHUNK * CHUNK].append(i)
            for c, inds in groups.items():
                pending.append(dict(arm=a, indices=inds, chunk=c, attempt=1 + max(retries[a].get(i, 0) for i in inds)))
        pending.sort(key=lambda j: (j['chunk'], j['arm'])); st['phase'] = 'full'
        event('resume', adopted=[j['tag'] for j in active], pending=len(pending), done={a: len(v) for a, v in done.items()})
    def unique_tag(job):
        base = 'chunk_%03d' % job['chunk'] + ('_r%d' % job['attempt'] if job['attempt'] else ''); tag, k = base, 0
        while (H / M['arms'][job['arm']] / 'runs' / tag).exists():
            k += 1; tag = '%s_x%d' % (base, k)
        return tag
    def finish(job, rc, adopted_dead):
        a = job['arm']; out = job['out']; ids = [ident[a][i] for i in job['indices']]
        got = complete_ids(out); missing = [i for i in job['indices'] if ident[a][i] not in got]
        oom = is_oom(out); dec = decide(rc, missing, oom, retries[a], adopted_dead)
        info = dict(exit_code=rc, adopted_dead=adopted_dead, finished=time.time(), indices=job['indices'], missing_indices=missing, oom=oom,
                    decision=dec, attempt=job['attempt'], gpu=job['gpu'])
        try:
            info['decisions'] = validate(out, ids) if dec == 'ok' else validate_partial(out, ids, dec)
            done[a] |= {i for i in job['indices'] if ident[a][i] in got}
        except Exception as e:
            info['validation_error'] = repr(e); dec = info['decision'] = 'fail'
        if dec == 'requeue':
            for i in missing: retries[a][i] = retries[a].get(i, 0) + 1
            pending.insert(0, dict(arm=a, indices=missing, chunk=job['chunk'], attempt=job['attempt'] + 1))
        elif dec == 'fail':
            failures.append(dict(kind='shard_failed', arm=a, tag=job['tag'], out=str(out), exit_code=rc, missing_indices=missing, oom=oom,
                                 error=info.get('validation_error'), t=time.time()))
            st['stop'] = True; st['reason'] = st['reason'] or 'shard failure (no new launches; running shards are supervised to the end)'
        save(out / 'completion.json', info); event('finish', arm=a, tag=job['tag'], **info)
    def write_status(stage):
        save(status_file, dict(stage=stage, mode=mode, phase=st['phase'], expected_episodes=2 * n,
             completed_episodes=sum(len(v) for v in done.values()), completed_by_arm={a: len(v) for a, v in done.items()},
             active=[dict(pid=j['pid'], arm=j['arm'], gpu=j['gpu'], indices=j['indices'], tag=j['tag'], attempt=j['attempt'],
                          age_s=round(time.time() - j['started'])) for j in active],
             pending_jobs=len(pending), pending_episodes=sum(len(j['indices']) for j in pending),
             retries={a: {str(i): c for i, c in d.items()} for a, d in retries.items() if d}, failures=failures,
             stop_requested=st['stop'], stop_reason=st['reason'], caps={str(g): c for g, c in st['caps'].items()},
             gpu_free_mib={str(g): v for g, v in st['free'].items() if g in GPUS}, arm_gate_mib=ARM_MIB, controller_pid=os.getpid(), updated=time.time()))
    errors = 0
    while True:
        try:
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
            if (H / 'STOP_REQUEST').exists() and not st['stop']:
                st['stop'] = True; st['reason'] = 'STOP_REQUEST file'; event('stop_requested')
            if st['phase'] == 'pilot' and not failures and not any(j['chunk'] == 0 for j in active + pending):
                st['phase'] = 'full'; event('pilot_passed')
            cf = H / M['caps_file']
            if cf.exists():
                try:
                    st['caps'] = parse_caps(json.loads(cf.read_text()), caps)
                except Exception as e:
                    event('caps_file_rejected', error=repr(e))
            if not st['stop'] and pending:
                try:
                    st['free'] = gpu_free()
                except Exception as e:   # transient nvidia-smi failure: no launches this round
                    st['free'] = {}; event('gpu_query_failed', error=repr(e))
                now = time.time()
                for job, g in plan_launches(pending, active, st['free'], st['caps'], now, {0} if st['phase'] == 'pilot' else None):
                    tag = unique_tag(job)
                    try:
                        j = launch(job['arm'], g, job['indices'], tag, M['arms'][job['arm']], eps, job['attempt'])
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
                write_status('blocked'); raise   # shards are detached sessions; `resume` adopts them
        running = 'smoke_running' if mode == 'smoke' else ('paired_smoke_running' if st['phase'] == 'pilot' else 'full_routes_running')
        write_status(running if not st['stop'] else 'stopping_waiting_for_active')
        if not active and (not pending or st['stop']): break
        time.sleep(POLL_S)
    if all(len(done[a]) == n for a in M['arms']) and not failures:
        for a, armdir in M['arms'].items():
            seen = collections.Counter()
            for d in (H / armdir / 'runs').iterdir():
                if (d / 'capture_validation.json').exists(): seen.update(complete_ids(d))
            assert set(seen) == set(ident[a]) and max(seen.values()) == 1, ('validated shards do not cover each identity exactly once', a)
        write_status(M['done_stage']); event('complete'); return True
    write_status('blocked' if failures else 'stopped'); event('end', failures=len(failures), stop_reason=st['reason'])
    return False
if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['setup', 'run', 'resume', 'selftest'])
    ap.add_argument('--smoke', action='store_true', help='rank-0 smoke: arm dirs smoke_E1/smoke_e1p1 and selection_smoke_r0.json')
    ap.add_argument('--caps', default='', help='per-GPU job caps, e.g. 4=4,6=4,7=4 (default 4 each; GPUs 4/6/7 only); live override file: controller_caps.json')
    a = ap.parse_args()
    try:
        if a.mode == 'setup': setup()
        elif a.mode == 'selftest': print(json.dumps(selftest()))
        else: sys.exit(0 if run('smoke' if a.smoke else 'production', parse_caps(a.caps), resume=a.mode == 'resume') else 3)
    except Exception as e:
        save(H / ('setup_error.json' if a.mode == 'setup' else ('smoke_' if a.smoke else '') + 'controller_last_error.json'),
             dict(mode=a.mode, error=repr(e), updated=time.time()))
        raise
