"""Depth + per-decision-spin re-run scheduler (user 2026-10-06: "先修深度、恢复每次决策前的扫描，然后所有 arm 重跑"; "只允许用GPU4-7，
显存要利用充分").  PREREG_DEPTHSPIN_RERUN_ZH.md.  Derived from bare_navfix_rerun_20261005_r1/run_navfix_v4.py (same scheduling
semantics: in-flight aware, size-keyed record/audit caches, fills free slots per loop) with:
  * runner entry depthspin_runner_entry_v1.py (navfix v2 patches + depth clip-plane fix + per-decision 12x30 spin);
  * extra audit file per run: depthspin_depth_audit.jsonl (instantiated depth sensor near/far + depth statistics);
  * GPUs 4-7 only; launches are gated by LIVE free memory (other users share these cards): a card receives a new shard only
    if free >= min_free_mib + job_mib, at most caps[g] of our shards per card; caps/min_free/job_mib are in package_config and
    can be updated between loops (re-read every loop).
Modes: setup --arms-json A [--caps c4,c5,c6,c7], smoke --arm A --gpu G --indices i,j, schedule --arms a,b,c, shard (internal), audit."""
import argparse, collections, hashlib, json, os, random, re, shutil, subprocess, sys, time
from pathlib import Path

P = Path(__file__).resolve().parent; R = P.parents[1]
E5X_CFG = R / 'publication/bare_e5x_panel66_20260919_r1/package_config.json'
CODE = R / 'staging/memory_fix_20260921/code'
STOP_FLAGS = ['--object-stop-rule', 'geometric', '--object-stop-radius-m', '1.25', '--object-stop-min-logit', '-1.2908495664596558', '--object-confirmation-min-logit', '-3.1944684982299805']
NAVFIX = {"agent_height": 1.41, "agent_radius": 0.17, "agent_max_climb": 0.1, "cell_height": 0.05}
CHUNK = 4; ORDER_SEED = 20261006
SHM = Path('/dev/shm/nav3r_depthspin_20261006')
PKG_FILES = ('p1_worker_entry.py', 'f3_worker_entry_bare.py', 'e1_worker_entry_navfix.py', 'p1_proposals.py', 'f3_head_infer.py', 'writeoff_control.py',
             'mh_policy_patch.py', 'depthspin_runner_entry_v1.py', 'selection1000.json', 'navfix_expected_fp.json')
AUDIT_INVARIANTS = ['task_adapter_absent', 'baseline_ground_exact_native', 'baseline_decision_exact_native', 'write_disabled_verified', 'final_decision_exact_native', 'frozen_versions_unchanged', 'no_gradient_graph']
EXEC_OLD = 'exec "$driver" "$code/scripts/run_mtu3d_objectnav_ab.py" \\\n'
EXEC_NEW = 'exec "$driver" "$NAV3R_NAVFIX_RUNNER" \\\n'


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, j):
    t = p.with_suffix(p.suffix + '.tmp'); t.write_text(json.dumps(j, indent=2)); os.replace(t, p)


def cfg():
    return json.loads((P / 'package_config.json').read_text())


def setup(arms_spec, caps):
    e5 = json.loads(E5X_CFG.read_text())
    files = {k: sha(CODE / k) for k in ('scripts/mtu3d_objectnav_worker.py', 'scripts/run_mtu3d_objectnav_ab.py', 'scripts/run_objectnav_v26_eval_h100.sh',
                                         'nav3r/integration/mtu3d_ptv3_bare_frame_v182b.py', 'nav3r/integration/mtu3d_ptv3_layer34_quality_gate_v182.py')}
    for f in PKG_FILES + (Path(__file__).name,):
        files[f] = sha(P / f)
    for a_, s in arms_spec.items():
        assert (P / s['worker_entry']).is_file(), s['worker_entry']
        if s.get('head_checkpoint'): files[f'head:{a_}'] = sha(s['head_checkpoint'])
        for k in ('pointsem_checkpoint', 'verifier_checkpoint', 'calibration_json', 'backbone_state'):
            if s.get('p1') and s['p1'].get(k): files[f'p1:{a_}:{k}'] = sha(s['p1'][k])
    c4, c5, c6, c7 = [int(x) for x in caps.split(',')]
    j = dict(schema='nav3r-depthspin-rerun-package-config/v1', created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), runtime_root=str(R), code_root=str(CODE),
             provenance=e5['provenance'], point_pipeline_note='v182b seed-777 provenance is used only to instantiate the point pipeline; its layer3->4 write is disabled (WriteControl), so the point branch output equals the frozen baseline before the F3 head',
             stop_flags=STOP_FLAGS, selection_file=str(P / 'selection1000.json'), split='val', navfix_navmesh_settings=NAVFIX,
             navfix_expected_fp=json.loads((P / 'navfix_expected_fp.json').read_text()), mh_policy_patch_sha256=sha(P / 'mh_policy_patch.py'),
             arms=arms_spec, allowed_gpus=[4, 5, 6, 7], max_point_jobs_per_gpu={'4': c4, '5': c5, '6': c6, '7': c7}, min_free_mib=8192, job_mib={'E1': 4500, 'head_q_dec': 6000, 'p3mh_M5t09': 13000},
             depthspin=dict(depth_clip_planes='habitat_sim_default', mapper_depth='>5m -> 5.0', per_decision_spin=12), code_sha256=files)
    save(P / 'package_config.json', j); print(json.dumps({k: v for k, v in j.items() if k not in ('code_sha256', 'navfix_expected_fp', 'provenance')}, indent=1)[:4000])


def episodes():
    return json.loads(Path(cfg()['selection_file']).read_text())['episodes']


def panel_indices():
    return list(range(len(episodes())))


def config(arm, gpu, tag):
    c = cfg(); spec = c['arms'][arm]; prov = c['provenance']; out = P / 'runs' / tag
    env = {k: v for k, v in os.environ.items() if not k.startswith(('OBJECTNAV_', 'NAV3R_MATCHED_', 'NAV3R_CPL_', 'NAV3R_BARE_', 'NAV3R_UNDERSTANDING_', 'NAV3R_LONG_HISTORY_', 'NAV3R_ACTIVE_SEMANTIC_', 'NAV3R_NO_TASK_', 'NAV3R_NAVFIX_', 'NAV3R_DEPTHSPIN_'))}
    bare = spec['policy'] == 'mtu3d_baseline'
    env.update(OBJECTNAV_V26_CODE_ROOT=str(CODE), OBJECTNAV_V26_EVAL_SELECTION=str(c['selection_file']), OBJECTNAV_V26_EVAL_SPLIT=c['split'],
               OBJECTNAV_V26_EVAL_ROOT=str(out), OBJECTNAV_V26_POINT_CONTROL=spec.get('point_control', 'none'), OBJECTNAV_V26_TASK_ADAPTER='',
               OBJECTNAV_V26_ADAPTER_REPORT='' if bare else prov['adapter_report'], OBJECTNAV_V182_AGGREGATE_REPORT='' if bare else prov['aggregate_report'],
               OBJECTNAV_V182B_BARE_ADAPTER='0' if bare else '1', OBJECTNAV_V182B_EXPLORATORY='0' if bare else '1', OBJECTNAV_V183_ACTIVE_CLASS_SAFE='0', OBJECTNAV_V183_MECHANISM_REPORT='',
               OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152='0', OBJECTNAV_V26_MAX_STEPS='500', OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE='defer_commit_until_translation',
               OBJECTNAV_V26_CUDA_VISIBLE_DEVICES=str(gpu), OBJECTNAV_V26_HABITAT_GPU_INDEX='0', NAV3R_CPL_ALLOW_NO_POINT_BASELINE_ABSTENTION='0' if bare else '1',
               NAV3R_BARE_ARM=arm, NAV3R_BARE_ARM_SPEC=json.dumps(spec, sort_keys=True), NAV3R_BARE_WORKER=str(P / spec['worker_entry']), NAV3R_RECON_FIX=spec.get('recon_fix', 'none'),
               NAV3R_BARE_AUDIT_PATH=str(out / 'actual_execution_audit.jsonl'), OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='4',
               NAV3R_MEMORY_EVICT=spec.get('memory_evict', 'confidence'), NAV3R_PTV3_CONF_PERCENTILE=str(spec.get('ptv3_conf_percentile', '25.0')), NAV3R_PTV3_OVERCAP=spec.get('ptv3_overcap', 'confidence'),
               NAV3R_NAVFIX_RUNNER=str(P / 'depthspin_runner_entry_v1.py'), NAV3R_NAVFIX_AUDIT_PATH=str(out / 'navfix_navmesh_audit.jsonl'),
               NAV3R_DEPTHSPIN_AUDIT_PATH=str(out / 'depthspin_depth_audit.jsonl'),
               NAV3R_NAVFIX_REQUEST_ROOT=str(SHM / tag))
    if bare:
        for k in ('OBJECTNAV_V182B_BARE_ADAPTER', 'OBJECTNAV_V182B_EXPLORATORY', 'OBJECTNAV_V26_ADAPTER_REPORT', 'OBJECTNAV_V182_AGGREGATE_REPORT'):
            env.pop(k, None)
    text = (CODE / 'scripts/run_objectnav_v26_eval_h100.sh').read_text()
    old = '--worker-script "$code/scripts/mtu3d_objectnav_worker.py"'; assert text.count(old) == 1
    text = text.replace(old, '--worker-script "$NAV3R_BARE_WORKER"')
    old2 = '  --video-fps 6 \\\n'; assert text.count(old2) == 1
    flags = spec['stop_flags'] if 'stop_flags' in spec else c['stop_flags']
    text = text.replace(old2, '  --video-fps 6 ' + ' '.join(flags) + ' \\\n')
    assert text.count(EXEC_OLD) == 1; text = text.replace(EXEC_OLD, EXEC_NEW)
    return out, env, text, prov, flags


_REC_CACHE = {}
_STATUS_RE = re.compile(r'"status": "([a-z_]+)"'); _ID_RE = re.compile(r'"identity_sha256": "([0-9a-f]{64})"')


def _complete_ids(f):
    st = f.stat().st_size; ent = _REC_CACHE.get(f)
    if ent is not None and ent[0] == st:
        return ent[1]
    ids = set()
    for l in f.open():
        if not l.endswith('\n') or not l.strip(): continue
        head = l[:600]; ms = _STATUS_RE.search(head); mi = _ID_RE.search(head)
        if ms and mi:
            if ms.group(1) == 'complete': ids.add(mi.group(1))
        else:
            r = json.loads(l)
            if r.get('status') == 'complete': ids.add(r['identity_sha256'])
    _REC_CACHE[f] = (st, ids)
    return ids


def complete(run_dir=None):
    # run_dir given: only that shard's records (used by shard() at its end)
    out = {a: {} for a in cfg()['arms']}
    files = run_dir.glob('rollout/records_*.jsonl') if run_dir is not None else P.glob('runs/*/rollout/records_*.jsonl')
    for f in files:
        arm = f.parts[-3].split('_chunk')[0]
        if arm not in out: continue
        for i in _complete_ids(f):
            out[arm].setdefault(i, True)
    return out


def shard(arm, gpu, tag, indices):
    c = cfg()
    for k, h in c['code_sha256'].items():
        if k.startswith('head:'): assert sha(c['arms'][k[5:]]['head_checkpoint']) == h, k
        elif k.startswith('p1:'): _, a_, kk = k.split(':'); assert sha(c['arms'][a_]['p1'][kk]) == h, k
        elif '/' in k: assert sha(CODE / k) == h, k
        else: assert sha(P / k) == h, k
    eps = episodes(); assert indices and len(indices) == len(set(indices)) and all(0 <= i < len(eps) for i in indices)
    out, env, text, prov, flags = config(arm, gpu, tag); out.mkdir(parents=True, exist_ok=False)
    policy = c['arms'][arm]['policy']
    adapter = prov['adapter_checkpoint'] if policy == 'nav3r_zplusm_mtu3d' else str(R / 'ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823/best_adapter_v182.pt')
    command = ['bash', '-s', '--', policy, adapter, str(gpu), ','.join(map(str, indices)), 'rollout']
    j = dict(arm=arm, spec=c['arms'][arm], gpu=gpu, indices=indices, started=time.time(), command=command, policy=policy, stop_flags=flags, code_root=str(CODE),
             navfix=c['navfix_navmesh_settings'], depthspin=c['depthspin'], scheduler=Path(__file__).name)
    save(out / 'launch.json', j)
    with (out / 'navigation.log').open('x') as log:
        proc = subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
        j['pid'] = proc.pid; save(out / 'launch.json', j); proc.communicate(text.encode())
    shutil.rmtree(SHM / tag, ignore_errors=True)
    done = complete(out)[arm]
    j.update(exit_code=proc.returncode, finished=time.time(), missing_indices=[i for i in indices if eps[i]['identity_sha256'] not in done])
    save(out / 'completion.json', j)
    return int(proc.returncode != 0 or bool(j['missing_indices']))


_AUDIT_CACHE = {}


def audit_ok():
    # per-file cache keyed by size: only files that grew are re-validated
    c = cfg(); n = 0; exp = c['navfix_expected_fp']
    for f in list(P.glob('runs/*/navfix_navmesh_audit.jsonl')) + list(P.glob('runs/*/actual_execution_audit.jsonl')) + list(P.glob('runs/*/depthspin_depth_audit.jsonl')):
        st = f.stat().st_size; ent = _AUDIT_CACHE.get(f)
        if ent is not None and ent[0] == st:
            n += ent[1]; continue
        k = _audit_file(f, c, exp); _AUDIT_CACHE[f] = (st, k); n += k
    return n


def _audit_file(f, c, exp):
    n = 0
    if f.name == 'depthspin_depth_audit.jsonl':
        for l in f.open():
            if not l.endswith('\n'): continue
            x = json.loads(l); n += 1
            assert x['schema'] == 'nav3r-depthspin-depth-audit/v1', x
            assert x['depth_near'] is not None and x['depth_near'] <= 0.0101 and x['depth_far'] >= 999.0, x  # habitat-sim defaults, not 0.5/5.0
            assert x['frames'] > 0 and (x['min_pos_depth'] is None or x['min_pos_depth'] >= 0.0), x
        return n
    if f.name == 'navfix_navmesh_audit.jsonl':
        for l in f.open():
            if not l.endswith('\n'): continue
            x = json.loads(l); n += 1
            assert x['schema'] == 'nav3r-navfix-navmesh-audit/v1' and x['settings'] == c['navfix_navmesh_settings'], x
            e = exp[x['scene']]; assert x['sha'] == e['sha'] and x['n_vert'] == e['n_vert'], (x, e)
        return n
    if True:
        for l in f.open():
            if not l.endswith('\n'): continue
            x = json.loads(l); n += 1
            if x['schema'] == 'nav3r-bare-mtu3d-navfix-actual-output/v1':  # E1
                for k in ('ground_exact_native', 'decision_exact_native', 'og3d_exact_native', 'task_adapter_absent', 'point_system_absent', 'point_encoder_absent', 'frozen_versions_unchanged'):
                    assert x[k] is True, (k, x)
                assert x['arbitration_enabled'] is False, x
                continue
            if x['schema'] == 'nav3r-f3-head-fusion-nav-audit/v1':  # head_q_dec
                assert x['arbitration_enabled'] is False, x
                for k in AUDIT_INVARIANTS:
                    if k == 'final_decision_exact_native' and x.get('decision_overridden'): continue
                    assert x[k] is True, (k, x)
                if x['f3_applied']: assert x['final_ground_exact_f3'] is True, x
                continue
            assert x['schema'] == 'nav3r-p1-point-proposal-nav-audit/v1' and x['arbitration_enabled'] is False and x['uses_goal_coordinates'] is False and x['uses_semantic_labels'] is False, x
            for k in AUDIT_INVARIANTS:
                if k == 'final_decision_exact_native' and (x.get('decision_overridden') or x.get('p1_proposal_inserted')): continue
                assert x[k] is True, (k, x)
            assert x['f3_applied'] is True and x['mtu3d_candidate_logits_exact_f3'] is True, x
            if not x['p1_proposal_inserted']: assert x['final_ground_exact_f3'] is True, x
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
            c = cfg(); caps = {int(k): int(v) for k, v in c['max_point_jobs_per_gpu'].items()}; min_free = int(c['min_free_mib'])
            job_mib = {a_: int(v) for a_, v in c['job_mib'].items()}  # per-arm peak GPU memory of one shard (measured in smoke)
            state.update(caps=caps, min_free_mib=min_free, job_mib=job_mib)
            cards = gpu_cards(); act = [j['gpu'] for _, j, _ in active] + [g for g, n in inflight_gpu.items() for _ in range(n)]
            # a freshly launched shard needs ~3 min to reach its peak: shards younger than 180 s count with their full job_mib
            young = collections.Counter()
            for _, j, _ in active:
                if time.time() - j['started'] < 180: young[j['gpu']] += job_mib[j['arm']]
            for x in cards: x['free_eff'] = x['free'] - young[x['gpu']]
            choices = [x for x in sorted(cards, key=lambda x: (act.count(x['gpu']), -x['free_eff'])) if x['gpu'] in caps and act.count(x['gpu']) < caps[x['gpu']]]
            if not audited: choices = choices[:1]
            for card in choices:
                budget = card['free_eff'] - min_free; n_card = act.count(card['gpu'])
                while pending and n_card < caps[card['gpu']] and budget > 0:
                    # first pending chunk (queue order) whose arm fits the remaining memory budget of this card
                    k = next((k for k, (a_, _) in enumerate(pending) if job_mib[a_] <= budget), None)
                    if k is None: break
                    gpu = card['gpu']; arm, ch = pending.pop(k); budget -= job_mib[arm]; n_card += 1; act.append(gpu); tag = f'{arm}_chunk{ch[0]:04d}_g{gpu}'
                    if (P / 'runs' / tag).exists(): tag += f'_{int(time.time())}'
                    log = (P / 'controller_logs' / (tag + '.log')); log.parent.mkdir(exist_ok=True); log = log.open('a')
                    proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'shard', '--gpu', str(gpu), '--tag', tag, '--arm', arm, '--indices', ','.join(map(str, ch))], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
                    j = dict(tag=tag, arm=arm, gpu=gpu, indices=ch, pid=proc.pid, started=time.time()); state['jobs'].append(j); active.append((proc, j, log))
                    time.sleep(5)
                    if not audited: break
                if not audited: break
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
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['setup', 'schedule', 'shard', 'smoke', 'audit'])
    p.add_argument('--gpu', type=int); p.add_argument('--tag'); p.add_argument('--arm'); p.add_argument('--arms', default=''); p.add_argument('--indices'); p.add_argument('--arms-json'); p.add_argument('--caps', default='7,7,7,7')
    a = p.parse_args()
    if a.mode == 'setup': setup(json.loads(Path(a.arms_json).read_text()), a.caps); sys.exit(0)
    if a.mode == 'audit': print('audit rows ok', audit_ok()); sys.exit(0)
    if a.mode == 'smoke': sys.exit(shard(a.arm, a.gpu, a.tag or f'smoke_{a.arm}_g{a.gpu}_{int(time.time())}', [int(i) for i in a.indices.split(',')]))
    sys.exit(schedule(a.arms.split(',')) if a.mode == 'schedule' else shard(a.arm, a.gpu, a.tag, [int(i) for i in a.indices.split(',')]))
