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
def setup():
    assert not (H / 'freeze.json').exists(), 'do not replace an existing protocol'
    selection = json.loads((NAV / 'selection1000.json').read_text()); groups = collections.defaultdict(list)
    for e in selection['episodes']: groups[e['scene_id']].append(e)
    assert len(groups) == 36
    eps = [min(groups[s], key=lambda e: hashlib.sha256(('active-osg-20261011-v1|' + e['identity_sha256']).encode()).hexdigest()) for s in sorted(groups)]
    s = dict(selection); s.update(episodes=eps, episode_count=36, unique_scene_count=36,
        requires_unique_scenes=True, selection_mode='scene_balanced_identity_hash_no_outcome', maximum_episodes_per_scene=1)
    save(H / 'selection36.json', s)
    sources = {}
    for arm, root, worker in [('E1', MAIN, 'e1_worker_entry_redo_v1.py'), ('e1p1', NAV, 'e1p1_worker_entry_v1.py')]:
        dest = H / arm; dest.mkdir()
        cfg = json.loads((root / 'package_config.json').read_text()); cfg['selection_file'] = str(H / 'selection36.json')
        cfg['active_experiment'] = str(H / 'EXPERIMENT_PLAN_ZH.md')
        save(dest / 'package_config.json', cfg)
        for name in [worker, 'redo_runner_entry_v1.py', 'p1_proposals.py', 'mh_policy_patch.py', 'writeoff_control.py']:
            src = root / name
            if not src.exists(): src = NAV / name
            sources[str(src)] = sha(src)
            if name != worker: shutil.copyfile(src, dest / name); continue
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
    sources[str(UND / 'und_support.py')] = sha(UND / 'und_support.py')
    sources[str(UND / 'label_v3_2.py')] = sha(UND / 'label_v3_2.py')
    for root in [NAV, MAIN]:
        sources[str(root / 'package_config.json')] = sha(root / 'package_config.json')
        cfg = json.loads((root / 'package_config.json').read_text())
        for name, val in cfg['code_sha256'].items():
            if '/' in name: assert sha(Path(cfg['code_root']) / name) == val
    freeze = dict(protocol_sha256=sha(H / 'EXPERIMENT_PLAN_ZH.md'), selection_sha256=sha(H / 'selection36.json'),
        source_sha256=sources, local_code_sha256={str(p.relative_to(H)): sha(p) for p in H.rglob('*.py')},
        scene_count=36, episode_count_per_arm=36, max_steps=500, created=time.time(), result_selection=False)
    save(H / 'freeze.json', freeze)
    import active_capture
    save(H / 'cpu_tests.json', active_capture.tests())
    test = subprocess.run([str(WRK), '-c', 'import active_capture,json; print(json.dumps(active_capture.test_same_input_proposer()))'],
                          cwd=H, capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1'))
    assert test.returncode == 0, test.stdout+test.stderr
    save(H / 'same_input_tests.json', json.loads(test.stdout.strip().splitlines()[-1]))
    for arm, root, file in [('E1', MAIN, 'run_redo_closedloop_v1_1.py'), ('e1p1', NAV, 'run_redo_closedloop_e1p1_v1.py')]:
        sys.path.insert(0, str(root)); mod = load('_config_' + arm, root / file); mod.P = H / arm
        out, env, text, prov, flags = mod.config(arm, 4, 'dryrun')
        env['NAV3R_ACTIVE_DRYRUN'] = str(H / arm / 'patched_worker.py')
        proc = subprocess.run([str(WRK), env['NAV3R_BARE_WORKER']], env=env, capture_output=True, text=True)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        save(H / arm / 'instrumentation_audit.json', dict(compiled=True, original_worker_sha256=sources[str(root / cfg_worker(arm))],
            passive_wrapper_sha256=sha(env['NAV3R_BARE_WORKER']), patched_source_sha256=sha(env['NAV3R_ACTIVE_DRYRUN'])))
    save(H / 'status.json', dict(stage='ready_paired_smoke', tests_passed=True))
def cfg_worker(arm): return 'e1_worker_entry_redo_v1.py' if arm == 'E1' else 'e1p1_worker_entry_v1.py'
def config(arm, gpu, tag):
    root = MAIN if arm == 'E1' else NAV
    sys.path.insert(0, str(root))
    m = load('_schedule_' + arm, root / ('run_redo_closedloop_v1_1.py' if arm == 'E1' else 'run_redo_closedloop_e1p1_v1.py'))
    m.P = H / arm; out, env, text, prov, flags = m.config(arm, gpu, tag)
    assert flags == [] and env['OBJECTNAV_V26_MAX_STEPS'] == '500'
    env['NAV3R_UNDERSTANDING_OUTPUT'] = str(out / 'understanding')
    env['NAV3R_NAVFIX_REQUEST_ROOT'] = '/dev/shm/nav3r_active_osg_20261011/' + arm + '_' + tag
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
def launch(arm, gpu, indices, tag):
    out, env, shell, prov = config(arm, gpu, tag); out.mkdir(parents=True, exist_ok=False)
    policy = 'mtu3d_baseline' if arm == 'E1' else 'nav3r_zplusm_mtu3d'
    cmd = ['bash', '-s', '--', policy, prov['adapter_checkpoint'], str(gpu), ','.join(map(str, indices)), 'rollout']
    log = (out / 'navigation.log').open('x')
    p = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    p.stdin.write(shell.encode()); p.stdin.close()
    save(out / 'launch.json', dict(pid=p.pid, arm=arm, gpu=gpu, indices=indices, started=time.time(), max_steps=500))
    return dict(proc=p, log=log, out=out, indices=indices, arm=arm, gpu=gpu)
def gpu_free():
    x = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
    return {int(a): int(b) for a,b in [l.split(',') for l in x.strip().splitlines()]}
def run():
    assert (H / 'freeze.json').exists() and not (H / 'controller_started.json').exists()
    f = json.loads((H / 'freeze.json').read_text())
    assert sha(H / 'EXPERIMENT_PLAN_ZH.md') == f['protocol_sha256']
    assert sha(H / 'selection36.json') == f['selection_sha256']
    for p,h in f['source_sha256'].items(): assert sha(p)==h, p
    for p,h in f['local_code_sha256'].items(): assert sha(H/p)==h, p
    save(H / 'controller_started.json', dict(pid=os.getpid(), started=time.time()))
    eps = json.loads((H / 'selection36.json').read_text())['episodes']
    for gpu in (4,6): assert gpu_free()[gpu] >= 17000
    active = [launch('E1',4,[0],'pilot'), launch('e1p1',6,[0],'pilot')]
    pending = []; done = []; phase = 'paired_smoke_running'
    while True:
        for job in list(active):
            rc = job['proc'].poll()
            if rc is None: continue
            job['log'].close(); active.remove(job)
            assert rc == 0, f'job failed: {job["out"]}, return={rc}'
            validate(job['out'], [eps[i]['identity_sha256'] for i in job['indices']]); done.append(job)
        if phase == 'paired_smoke_running' and not active:
            phase = 'full_routes_running'
            pending = [(a, list(range(i,min(i+3,36)))) for i in range(1,36,3) for a in ('E1','e1p1')]
        if phase == 'full_routes_running':
            free = gpu_free()
            for g in (4,6,7):
                while pending and sum(j['gpu']==g for j in active) < 3 and free[g] >= 17000:
                    a, inds = pending.pop(0); tag = 'chunk_' + str(inds[0]).zfill(3)
                    active.append(launch(a,g,inds,tag)); free[g] -= 14000
        save(H / 'status.json', dict(stage=phase, completed_episodes=sum(len(j['indices']) for j in done),
            expected_episodes=72, active=[dict(pid=j['proc'].pid,arm=j['arm'],gpu=j['gpu'],indices=j['indices'],out=str(j['out'])) for j in active],
            pending_jobs=len(pending), updated=time.time()))
        if phase == 'full_routes_running' and not pending and not active: break
        time.sleep(30)
    save(H / 'status.json', dict(stage='routes_complete_ready_semantic_scoring', completed_episodes=72, updated=time.time()))
if __name__ == '__main__':
    try:
        {'setup':setup, 'run':run}[sys.argv[1]]()
    except Exception as e:
        save(H / 'status.json', dict(stage='blocked', error=repr(e), updated=time.time()))
        raise
