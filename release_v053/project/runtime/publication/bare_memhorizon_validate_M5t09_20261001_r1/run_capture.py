"""Global point-cloud CAPTURE runs (R1/R2 data). Derived from run_f3_closedloop.py: selection/split from package_config, worker = capture_worker_entry.py, paper-protocol stop rule (no flags), per-decision cloud dumps under runs/<tag>/clouds.

Original doc: F3' closed-loop panel: Nav3R point pipeline (write-disabled v182b plumbing) + F3' head fusion + M1/M2 stop rules on
the confirmation half (scene half 1 of the seed-20260919 split, 498 episodes).  Baselines: E1 bare records and the
bare m12 arm (bare_stoprules_closedloop_20260919_r1).  Everything experiment-specific comes from package_config.json.

Modes: setup (write package_config.json), smoke --arm A --gpu G --indices i,j, schedule --arms a,b, shard (internal), panel.
"""
import argparse, collections, hashlib, json, os, random, subprocess, sys, time
from pathlib import Path

P = Path(__file__).resolve().parent; R = P.parents[1]
E1 = R / 'publication/bare_e1_full983_20260918_r1'
PARAMS = R / 'publication/bare_analysis4_stop_rules_offline_20260919_r1/params_half0.json'
E5X_CFG = R / 'publication/bare_e5x_panel66_20260919_r1/package_config.json'
C_NEW = R / 'staging/f3_closedloop_20260919/code'
F3 = R / 'publication/bare_f3_input_fusion_20260919_r1'
N = 983; CHUNK = 4; ORDER_SEED = 20260919
STOP_FLAGS = ['--object-stop-rule', 'geometric', '--object-stop-radius-m', '1.25', '--object-stop-min-logit', '-1.2908495664596558', '--object-confirmation-min-logit', '-3.1944684982299805']
AUDIT_INVARIANTS = ['task_adapter_absent', 'baseline_ground_exact_native', 'baseline_decision_exact_native', 'write_disabled_verified', 'final_decision_exact_native', 'frozen_versions_unchanged', 'no_gradient_graph']


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, j):
    t = p.with_suffix(p.suffix + '.tmp'); t.write_text(json.dumps(j, indent=2)); os.replace(t, p)


def cfg():
    global C_NEW
    c = json.loads((P / 'package_config.json').read_text()); C_NEW = Path(c['code_root']); return c


def setup(arms_spec, caps='3,3,3', selection_file=None, split='train', panel_identities=None, code_root=None):
    global C_NEW
    if code_root: C_NEW = Path(code_root)
    e5 = json.loads(E5X_CFG.read_text())
    params = json.loads(PARAMS.read_text())
    files = {k: sha(C_NEW / k) for k in ('scripts/mtu3d_objectnav_worker.py', 'scripts/run_mtu3d_objectnav_ab.py', 'scripts/run_objectnav_v26_eval_h100.sh', 'nav3r/integration/mtu3d_ptv3_bare_frame_v182b.py', 'nav3r/integration/mtu3d_ptv3_layer34_quality_gate_v182.py')}
    for f in ('capture_worker_entry.py', 'writeoff_control.py', Path(__file__).name):
        files[f] = sha(P / f)
    c5, c6, c7 = [int(x) for x in caps.split(',')]
    j = dict(schema='nav3r-f3-closedloop-package-config/v1', created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), runtime_root=str(R), code_root=str(C_NEW),
             provenance=e5['provenance'], point_pipeline_note='v182b seed-777 provenance is used only to instantiate the point pipeline; its layer3->4 write is disabled (WriteControl), so the point branch output equals the frozen baseline before the F3 head',
             stop_flags=[], selection_file=str(selection_file), split=split, panel_identities=panel_identities, panel=dict(order_seed=ORDER_SEED, chunk=CHUNK),
             arms=arms_spec, allowed_gpus=[4, 5, 6, 7], max_point_jobs_per_gpu={'4': 2, '5': c5, '6': c6, '7': c7}, min_free_mib=16384, code_sha256=files)
    save(P / 'package_config.json', j); print(json.dumps({k: v for k, v in j.items() if k not in ('code_sha256', 'panel')}, indent=1)[:3000])


def episodes():
    return json.loads(Path(cfg()['selection_file']).read_text())['episodes']


def panel_indices():
    c = cfg(); eps = episodes()
    if c.get('panel_identities'):
        want = set(c['panel_identities']); return [i for i, e in enumerate(eps) if e['identity_sha256'] in want]
    return list(range(len(eps)))


def config(arm, gpu, tag):
    c = cfg(); spec = c['arms'][arm]; prov = c['provenance']; out = P / 'runs' / tag
    env = {k: v for k, v in os.environ.items() if not k.startswith(('OBJECTNAV_', 'NAV3R_MATCHED_', 'NAV3R_CPL_', 'NAV3R_BARE_', 'NAV3R_UNDERSTANDING_', 'NAV3R_LONG_HISTORY_', 'NAV3R_ACTIVE_SEMANTIC_', 'NAV3R_NO_TASK_'))}
    bare = spec['policy'] == 'mtu3d_baseline'
    env.update(OBJECTNAV_V26_CODE_ROOT=str(C_NEW), OBJECTNAV_V26_EVAL_SELECTION=str(c['selection_file']), OBJECTNAV_V26_EVAL_SPLIT=c['split'],
               OBJECTNAV_V26_EVAL_ROOT=str(out), OBJECTNAV_V26_POINT_CONTROL=spec.get('point_control', 'none'), OBJECTNAV_V26_TASK_ADAPTER='',
               OBJECTNAV_V26_ADAPTER_REPORT='' if bare else prov['adapter_report'], OBJECTNAV_V182_AGGREGATE_REPORT='' if bare else prov['aggregate_report'],
               OBJECTNAV_V182B_BARE_ADAPTER='0' if bare else '1', OBJECTNAV_V182B_EXPLORATORY='0' if bare else '1', OBJECTNAV_V183_ACTIVE_CLASS_SAFE='0', OBJECTNAV_V183_MECHANISM_REPORT='',
               OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152='0', OBJECTNAV_V26_MAX_STEPS='500', OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE='defer_commit_until_translation',
               OBJECTNAV_V26_CUDA_VISIBLE_DEVICES=str(gpu), OBJECTNAV_V26_HABITAT_GPU_INDEX='0', NAV3R_CPL_ALLOW_NO_POINT_BASELINE_ABSTENTION='0' if bare else '1',
               NAV3R_BARE_ARM=arm, NAV3R_BARE_ARM_SPEC=json.dumps(spec, sort_keys=True), NAV3R_BARE_WORKER=str(P / 'capture_worker_entry.py'), NAV3R_CAPTURE_ROOT=str(out / 'clouds'), NAV3R_RECON_FIX=spec.get('recon_fix', 'none'),
               NAV3R_BARE_AUDIT_PATH=str(out / 'actual_execution_audit.jsonl'), OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='4',
               NAV3R_MEMORY_EVICT=spec.get('memory_evict', 'confidence'), NAV3R_PTV3_CONF_PERCENTILE=str(spec.get('ptv3_conf_percentile', '25.0')), NAV3R_PTV3_OVERCAP=spec.get('ptv3_overcap', 'confidence'))  # memory fix env
    if bare:
        for k in ('OBJECTNAV_V182B_BARE_ADAPTER', 'OBJECTNAV_V182B_EXPLORATORY', 'OBJECTNAV_V26_ADAPTER_REPORT', 'OBJECTNAV_V182_AGGREGATE_REPORT'):
            env.pop(k, None)
    text = (C_NEW / 'scripts/run_objectnav_v26_eval_h100.sh').read_text()
    old = '--worker-script "$code/scripts/mtu3d_objectnav_worker.py"'; assert text.count(old) == 1
    text = text.replace(old, '--worker-script "$NAV3R_BARE_WORKER"')
    old2 = '  --video-fps 6 \\\n'; assert text.count(old2) == 1
    text = text.replace(old2, '  --video-fps 6 ' + ' '.join(c['stop_flags']) + ' \\\n')
    return out, env, text, prov


def complete():
    out = {a: {} for a in cfg()['arms']}
    for f in P.glob('runs/*/rollout/records_*.jsonl'):
        arm = f.parts[-3].split('_chunk')[0]
        if arm not in out: continue
        for l in f.open():
            if not l.endswith('\n') or not l.strip(): continue
            r = json.loads(l)
            if r.get('status') == 'complete': out[arm].setdefault(r['identity_sha256'], r)
    return out


def shard(arm, gpu, tag, indices):
    c = cfg()
    for k, h in c['code_sha256'].items():
        if '/' in k: assert sha(C_NEW / k) == h, k
        else: assert sha(P / k) == h, k
    eps = episodes(); assert indices and len(indices) == len(set(indices)) and all(0 <= i < N for i in indices)
    out, env, text, prov = config(arm, gpu, tag); out.mkdir(parents=True, exist_ok=False)
    policy = c['arms'][arm]['policy']
    # the generic launcher needs an existing adapter path for either policy; the bare policy never loads it (E1 pattern)
    adapter = prov['adapter_checkpoint'] if policy == 'nav3r_zplusm_mtu3d' else str(R / 'ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823/best_adapter_v182.pt')
    command = ['bash', '-s', '--', policy, adapter, str(gpu), ','.join(map(str, indices)), 'rollout']
    j = dict(arm=arm, spec=c['arms'][arm], gpu=gpu, indices=indices, started=time.time(), command=command, policy=policy, stop_flags=c['stop_flags'], code_root=str(C_NEW))
    save(out / 'launch.json', j)
    with (out / 'navigation.log').open('x') as log:
        proc = subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
        j['pid'] = proc.pid; save(out / 'launch.json', j); proc.communicate(text.encode())
    done = complete()[arm]
    j.update(exit_code=proc.returncode, finished=time.time(), missing_indices=[i for i in indices if eps[i]['identity_sha256'] not in done])
    save(out / 'completion.json', j)
    return int(proc.returncode != 0 or bool(j['missing_indices']))


def audit_ok():
    n = 0
    for f in P.glob('runs/*/actual_execution_audit.jsonl'):
        for l in f.open():
            if not l.endswith('\n'): continue
            x = json.loads(l); n += 1
            assert x['schema'] == 'nav3r-global-cloud-capture-audit/v1' and x['arbitration_enabled'] is False, x
            for k in AUDIT_INVARIANTS:
                if k == 'final_decision_exact_native' and x.get('decision_overridden'): continue  # rule D commits to the identity head's object
                assert x[k] is True, (k, x)
            if x['f3_applied']: assert x['final_ground_exact_f3'] is True, x
    return n


def gpu_cards():
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    return [dict(zip(('gpu', 'free', 'used', 'util'), map(int, l.split(',')))) for l in raw.splitlines()]


def schedule(arms):
    c = cfg(); caps = {int(k): int(v) for k, v in c['max_point_jobs_per_gpu'].items()}; min_free = int(c['min_free_mib'])
    with (P / 'scheduler.lock').open('x') as f: f.write(str(os.getpid()))
    eps = episodes(); done = complete(); ix = panel_indices(); random.Random(ORDER_SEED).shuffle(ix)
    chunks = [ix[i:i + CHUNK] for i in range(0, len(ix), CHUNK)]
    target = {a: min(len(ix), int(c['arms'][a].get('limit') or len(ix))) for a in arms}
    # chunks whose run dir exists without completion.json are in flight under a previous scheduler instance: skip them
    inflight = set(); inflight_gpu = collections.Counter()
    for d in P.glob('runs/*_chunk*'):
        if d.is_dir() and not (d / 'completion.json').exists():
            arm_name, rest = d.name.split('_chunk'); inflight.add((arm_name, int(rest.split('_')[0])))
            try: inflight_gpu[int(json.loads((d / 'launch.json').read_text())['gpu'])] += 1
            except Exception: pass
    pending = [(a, ch) for k, ch in enumerate(chunks) for a in arms if k * CHUNK < target[a] and (a, ch[0]) not in inflight and any(eps[i]['identity_sha256'] not in done[a] for i in ch)]
    if (P / 'STOP_REQUEST').exists(): pending = []
    state = dict(status='running', pid=os.getpid(), started=time.time(), arms=arms, panel_size=len(ix), panel_target=target, jobs=[], pending=len(pending), caps=caps, min_free_mib=min_free, gpu_samples=[])
    active = []; failed = False
    while pending or active:
        for item in list(active):
            proc, j, log = item; rc = proc.poll()
            if rc is None: continue
            log.close(); j.update(exit_code=rc, finished=time.time()); active.remove(item)
            if rc: failed = True
        try:
            audited = audit_ok() > 0
        except AssertionError as e:
            state['audit_failure'] = str(e)[:800]; failed = True; audited = False
        state['audit_rows_ok'] = audited
        if (P / 'STOP_REQUEST').exists() and pending: state['stop_requested'] = time.time(); pending = []
        if failed:
            state['status'] = 'failure_draining_inflight'
            if not active: break
        elif pending and (not state['jobs'] or audited):
            cards = gpu_cards(); act = [j['gpu'] for _, j, _ in active] + [g for g, n in inflight_gpu.items() for _ in range(n)]  # in-flight shards from earlier scheduler instances count toward the caps
            choices = [x for x in sorted(cards, key=lambda x: (act.count(x['gpu']), -x['free'])) if x['gpu'] in caps and x['free'] >= min_free and act.count(x['gpu']) < caps[x['gpu']]]
            if not audited: choices = choices[:1]
            for card in choices:
                if not pending: break
                gpu = card['gpu']; arm, ch = pending.pop(0); tag = f'{arm}_chunk{ch[0]:03d}_g{gpu}'
                if (P / 'runs' / tag).exists(): tag += f'_{int(time.time())}'
                log = (P / 'controller_logs' / (tag + '.log')); log.parent.mkdir(exist_ok=True); log = log.open('a')  # 'a': a resumed scheduler may reuse a tag whose log exists
                proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'shard', '--gpu', str(gpu), '--tag', tag, '--arm', arm, '--indices', ','.join(map(str, ch))], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
                j = dict(tag=tag, arm=arm, gpu=gpu, indices=ch, pid=proc.pid, started=time.time()); state['jobs'].append(j); active.append((proc, j, log))
                time.sleep(20)
        inflight_gpu = collections.Counter()
        for d in P.glob('runs/*_chunk*'):
            if d.is_dir() and not (d / 'completion.json').exists() and d.name not in {j['tag'] for j in state['jobs']}:
                try: inflight_gpu[int(json.loads((d / 'launch.json').read_text())['gpu'])] += 1
                except Exception: pass
        done = complete(); cards = gpu_cards()
        state['gpu_samples'] = (state['gpu_samples'] + [dict(t=time.time(), cards=[x for x in cards if x['gpu'] in caps])])[-240:]
        state.update(updated=time.time(), pending=len(pending), active=len(active), completed={a: len(done[a]) for a in arms}); save(P / 'scheduler_status.json', state)
        if pending or active: time.sleep(30)
    done = complete()
    state.update(status='complete' if all(len(done[a]) >= target[a] for a in arms) and not failed else ('stopped' if (P / 'STOP_REQUEST').exists() else 'needs_diagnosis'), completed={a: len(done[a]) for a in arms}, finished=time.time())
    save(P / 'scheduler_status.json', state); (P / 'scheduler.lock').unlink(missing_ok=True)
    return int(state['status'] != 'complete')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['setup', 'schedule', 'shard', 'smoke', 'panel'])
    p.add_argument('--gpu', type=int); p.add_argument('--tag'); p.add_argument('--arm'); p.add_argument('--arms', default=''); p.add_argument('--indices'); p.add_argument('--arms-json'); p.add_argument('--caps', default='3,3,3')
    p.add_argument('--selection-file'); p.add_argument('--split', default='train'); p.add_argument('--panel-identities-json'); p.add_argument('--code-root')
    a = p.parse_args()
    if a.mode == 'setup': setup(json.loads(Path(a.arms_json).read_text()), a.caps, a.selection_file, a.split, json.loads(Path(a.panel_identities_json).read_text()) if a.panel_identities_json else None, a.code_root); sys.exit(0)
    if a.mode == 'panel': ix = panel_indices(); print(len(ix), ix[:12]); sys.exit(0)
    if a.mode == 'smoke': sys.exit(shard(a.arm, a.gpu, a.tag or f'smoke_{a.arm}_g{a.gpu}_{int(time.time())}', [int(i) for i in a.indices.split(',')]))
    sys.exit(schedule(a.arms.split(',')) if a.mode == 'schedule' else shard(a.arm, a.gpu, a.tag, [int(i) for i in a.indices.split(',')]))
