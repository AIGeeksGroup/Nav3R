"""PTS2 train capture scheduler v1_1 (far-band sensor-consistency filter ON; config package_config_v1_1.json, worker
pts2_capture_worker_entry_v1_1.py, prereg PREREG_PTS2_CAPTURE_V1_1_ZH.md, env NAV3R_PTS2_FAR_FILTER) = run_pts2_capture_v1.py
(sha a85a2995...) otherwise.  --- v1 docstring ---
PTS2 train capture scheduler (2026-10-08, scope build-pts2; user-approved "改采集端"; PREREG_PTS2_CAPTURE_ZH.md).
= run_redo_capture_v1.py of bare_redo_train_capture_20261007_r1 (sha b705237f...; v2 budget scheduler, OOM re-queue of
missing indices only, GPUs 4/6/7, our shards identified by package path) with: runner pts2_runner_entry_v1.py, worker
pts2_capture_worker_entry_v1.py (+ pts2_support.py), OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE = package_config pts2.schedule
(every_observation; redo capture: defer_commit_until_translation), NAV3R_PTS2_MERGE_MAX_DEPTH_M = pts2.merge_max_depth_m,
the per-decision capture audit row must carry the PTS2 provenance, /dev/shm/nav3r_pts2_capture_20261008.  Same 600 train600
episodes, same chunking (CHUNK 4, ORDER_SEED 20261007) and protocol (depthspin + BFIX a+b + C0 + TEACH + REC).
Modes: setup --arms-json A [--caps c4,c5,c6,c7], smoke --arm A --gpu G --indices i,j, schedule --arms a, shard (internal),
audit."""
import argparse, collections, hashlib, json, os, random, re, shutil, subprocess, sys, time
from pathlib import Path

P = Path(__file__).resolve().parent; R = P.parents[1]
E5X_CFG = R / 'publication/bare_e5x_panel66_20260919_r1/package_config.json'
CODE = R / 'staging/memory_fix_20260921/code'
STOP_FLAGS = ['--object-stop-rule', 'geometric', '--object-stop-radius-m', '1.25', '--object-stop-min-logit', '-1.2908495664596558', '--object-confirmation-min-logit', '-3.1944684982299805']
NAVFIX = {"agent_height": 1.41, "agent_radius": 0.17, "agent_max_climb": 0.1, "cell_height": 0.05}
CHUNK = 4; ORDER_SEED = 20261007
SHM = Path('/dev/shm/nav3r_pts2_capture_20261008')
PTS2 = {'schedule': 'every_observation', 'merge_max_depth_m': 10.0, 'far_filter': 'abs0.10_rel0.05'}
PTS2_AUDIT = {'merge_max_depth_m': 10.0, 'tx_sidecar': True, 'inflow_scan_index': True, 'far_filter': 'abs0.10_rel0.05'}
PKG_FILES = ('pts2_runner_entry_v1.py', 'pts2_capture_worker_entry_v1_1.py', 'pts2_support.py', 'writeoff_control.py', 'selection_train600.json', 'expected_fp_train600.json', 'PREREG_PTS2_CAPTURE_V1_1_ZH.md')
AUDIT_INVARIANTS = ['task_adapter_absent', 'baseline_ground_exact_native', 'baseline_decision_exact_native', 'write_disabled_verified', 'final_decision_exact_native', 'frozen_versions_unchanged', 'no_gradient_graph']
EXEC_OLD = 'exec "$driver" "$code/scripts/run_mtu3d_objectnav_ab.py" \\\n'
EXEC_NEW = 'exec "$driver" "$NAV3R_NAVFIX_RUNNER" \\\n'


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, j):
    t = p.with_suffix(p.suffix + '.tmp'); t.write_text(json.dumps(j, indent=2)); os.replace(t, p)


def cfg():
    return json.loads((P / 'package_config_v1_1.json').read_text())


def setup(arms_spec, caps):
    e5 = json.loads(E5X_CFG.read_text())
    files = {k: sha(CODE / k) for k in ('scripts/mtu3d_objectnav_worker.py', 'scripts/run_mtu3d_objectnav_ab.py', 'scripts/run_objectnav_v26_eval_h100.sh',
                                         'nav3r/integration/mtu3d_ptv3_bare_frame_v182b.py', 'nav3r/integration/mtu3d_ptv3_layer34_quality_gate_v182.py',
                                         'nav3r/navigation/mtu3d_objectnav.py', 'third_party/MTU3D/hm3d-online/data_utils.py')}
    for f in PKG_FILES + (Path(__file__).name,):
        files[f] = sha(P / f)
    for a_, s in arms_spec.items():
        assert (P / s['worker_entry']).is_file(), s['worker_entry']
        assert s.get('pts2') == PTS2, (a_, s.get('pts2'))
        if s.get('head_checkpoint'): files[f'head:{a_}'] = sha(s['head_checkpoint'])
        for k in ('pointsem_checkpoint', 'verifier_checkpoint', 'calibration_json', 'backbone_state'):
            if s.get('p1') and s['p1'].get(k): files[f'p1:{a_}:{k}'] = sha(s['p1'][k])
    c4, c5, c6, c7 = [int(x) for x in caps.split(',')]
    j = dict(schema='nav3r-pts2-train-capture-package-config/v1_1', pts2=PTS2, created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), runtime_root=str(R), code_root=str(CODE),
             provenance=e5['provenance'], point_pipeline_note='v182b seed-777 provenance is used only to instantiate the point pipeline; its layer3->4 write is disabled (WriteControl), so the point branch output equals the frozen baseline before the F3 head',
             stop_flags=[], selection_file=str(P / 'selection_train600.json'), split='train', navfix_navmesh_settings=NAVFIX,
             navfix_expected_fp=json.loads((P / 'expected_fp_train600.json').read_text()),
             arms=arms_spec, allowed_gpus=[4, 5, 6, 7], max_point_jobs_per_gpu={'4': c4, '5': c5, '6': c6, '7': c7}, min_free_mib=8192, job_mib={a_: 12500 for a_ in arms_spec},
             margin_mib=2560, other_window_s=7200, other_floor_mib={'4': 0, '5': 0, '6': 0, '7': 0}, max_retries=3,
             depthspin=dict(depth_clip_planes='habitat_sim_default', mapper_depth='>5m -> 5.0', per_decision_spin=12),
             redo=dict(confirm_rule={'name': 'C0'}, bfix='a+b', teacher='object<=1.0m geodesic to any viewpoint (snap<=1.0m) else nearest reachable frontier', head_cache='qfeat fp16 + logits + query_locs + mask', inflow=True),
             pts2_notes=dict(commit='every_observation: decision-spin + in-place-turn frames committed (redo capture: defer_commit_until_translation)',
                             merge_depth='ZPlusM merge window (0.05, 10.0) m; calibration / gate window (0.05, 5.0) m unchanged; occupancy mapper > 5 m -> 5.0 unchanged; PTv3 max_range 12 m unchanged',
                             far_filter='far pixels (sensor depth 5..10 m) merged only if |calibrated - sensor| <= max(0.10 m, 5% d)',
                             memory='LRU 131072 @ 0.03 m, write-disabled (unchanged); M5 re-selected downstream', inflow='committed merges only + inflowtx sidecar + update_scan_index'),
             code_sha256=files)
    save(P / 'package_config_v1_1.json', j); print(json.dumps({k: v for k, v in j.items() if k not in ('code_sha256', 'navfix_expected_fp', 'provenance')}, indent=1)[:4000])


def episodes():
    return json.loads(Path(cfg()['selection_file']).read_text())['episodes']


def panel_indices():
    return list(range(len(episodes())))


def config(arm, gpu, tag):
    c = cfg(); spec = c['arms'][arm]; prov = c['provenance']; out = P / 'runs' / tag
    env = {k: v for k, v in os.environ.items() if not k.startswith(('OBJECTNAV_', 'NAV3R_MATCHED_', 'NAV3R_CPL_', 'NAV3R_BARE_', 'NAV3R_UNDERSTANDING_', 'NAV3R_LONG_HISTORY_', 'NAV3R_ACTIVE_SEMANTIC_', 'NAV3R_NO_TASK_', 'NAV3R_NAVFIX_', 'NAV3R_DEPTHSPIN_', 'NAV3R_CONFIRM_', 'NAV3R_BFIX', 'NAV3R_TEACHER_', 'NAV3R_CAPTURE_', 'NAV3R_COMPONENT_', 'NAV3R_PTS2_'))}
    bare = spec['policy'] == 'mtu3d_baseline'
    env.update(OBJECTNAV_V26_CODE_ROOT=str(CODE), OBJECTNAV_V26_EVAL_SELECTION=str(c['selection_file']), OBJECTNAV_V26_EVAL_SPLIT=c['split'],
               OBJECTNAV_V26_EVAL_ROOT=str(out), OBJECTNAV_V26_POINT_CONTROL=spec.get('point_control', 'none'), OBJECTNAV_V26_TASK_ADAPTER='',
               OBJECTNAV_V26_ADAPTER_REPORT='' if bare else prov['adapter_report'], OBJECTNAV_V182_AGGREGATE_REPORT='' if bare else prov['aggregate_report'],
               OBJECTNAV_V182B_BARE_ADAPTER='0' if bare else '1', OBJECTNAV_V182B_EXPLORATORY='0' if bare else '1', OBJECTNAV_V183_ACTIVE_CLASS_SAFE='0', OBJECTNAV_V183_MECHANISM_REPORT='',
               OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152='0', OBJECTNAV_V26_MAX_STEPS='500', OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE=c['pts2']['schedule'],
               OBJECTNAV_V26_CUDA_VISIBLE_DEVICES=str(gpu), OBJECTNAV_V26_HABITAT_GPU_INDEX='0', NAV3R_CPL_ALLOW_NO_POINT_BASELINE_ABSTENTION='0' if bare else '1',
               NAV3R_BARE_ARM=arm, NAV3R_BARE_ARM_SPEC=json.dumps(spec, sort_keys=True), NAV3R_BARE_WORKER=str(P / spec['worker_entry']), NAV3R_RECON_FIX=spec.get('recon_fix', 'none'),
               NAV3R_BARE_AUDIT_PATH=str(out / 'actual_execution_audit.jsonl'), OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='4',
               NAV3R_MEMORY_EVICT=spec.get('memory_evict', 'confidence'), NAV3R_PTV3_CONF_PERCENTILE=str(spec.get('ptv3_conf_percentile', '25.0')), NAV3R_PTV3_OVERCAP=spec.get('ptv3_overcap', 'confidence'),
               NAV3R_PTS2_SCHEDULE=c['pts2']['schedule'], NAV3R_PTS2_MERGE_MAX_DEPTH_M=str(float(c['pts2']['merge_max_depth_m'])), NAV3R_PTS2_FAR_FILTER=c['pts2']['far_filter'],
               NAV3R_NAVFIX_RUNNER=str(P / 'pts2_runner_entry_v1.py'), NAV3R_NAVFIX_AUDIT_PATH=str(out / 'navfix_navmesh_audit.jsonl'),
               NAV3R_DEPTHSPIN_AUDIT_PATH=str(out / 'depthspin_depth_audit.jsonl'),
               NAV3R_CONFIRM_RULE=json.dumps(c['redo']['confirm_rule']), NAV3R_BFIX=c['redo']['bfix'], NAV3R_TEACHER_PATH=str(out / 'teacher_labels.jsonl'),
               NAV3R_CAPTURE_ROOT=str(out / 'clouds'), NAV3R_COMPONENT_SHAS=json.dumps({k: v for k, v in c['code_sha256'].items()}, sort_keys=True),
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


def complete(run_dir=None, arm_override=None):
    # run_dir given: only that shard's records (used by shard() at its end, with the arm passed explicitly)
    out = {a: {} for a in cfg()['arms']}
    files = run_dir.glob('rollout/records_*.jsonl') if run_dir is not None else P.glob('runs/*_chunk*/rollout/records_*.jsonl')
    for f in files:
        arm = arm_override if arm_override is not None else f.parts[-3].split('_chunk')[0]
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
    assert c['pts2'] == PTS2 and c['arms'][arm].get('pts2') == PTS2, (c.get('pts2'), c['arms'][arm].get('pts2'))
    out, env, text, prov, flags = config(arm, gpu, tag); out.mkdir(parents=True, exist_ok=False)
    policy = c['arms'][arm]['policy']
    adapter = prov['adapter_checkpoint'] if policy == 'nav3r_zplusm_mtu3d' else str(R / 'ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823/best_adapter_v182.pt')
    command = ['bash', '-s', '--', policy, adapter, str(gpu), ','.join(map(str, indices)), 'rollout']
    j = dict(arm=arm, spec=c['arms'][arm], gpu=gpu, indices=indices, started=time.time(), command=command, policy=policy, stop_flags=flags, code_root=str(CODE),
             navfix=c['navfix_navmesh_settings'], depthspin=c['depthspin'], redo=c['redo'], pts2=c['pts2'], scheduler=Path(__file__).name)
    save(out / 'launch.json', j)
    with (out / 'navigation.log').open('x') as log:
        proc = subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
        j['pid'] = proc.pid; save(out / 'launch.json', j); proc.communicate(text.encode())
    shutil.rmtree(SHM / tag, ignore_errors=True)
    done = complete(out, arm)[arm]
    j.update(exit_code=proc.returncode, finished=time.time(), missing_indices=[i for i in indices if eps[i]['identity_sha256'] not in done])
    save(out / 'completion.json', j)
    return int(proc.returncode != 0 or bool(j['missing_indices']))


_AUDIT_CACHE = {}


_LAUNCHER = {}


def _launched_by_me(run_dir):
    """v1_1: True iff the run dir's launch.json names this scheduler file (v1 smoke dirs are skipped)."""
    if run_dir not in _LAUNCHER:
        try:
            _LAUNCHER[run_dir] = json.loads((run_dir / 'launch.json').read_text()).get('scheduler') == Path(__file__).name
        except Exception:
            return False  # launch.json not written yet: re-checked on the next pass
    return _LAUNCHER[run_dir]


def audit_ok():
    # per-file cache keyed by size: only files that grew are re-validated
    c = cfg(); n = 0; exp = c['navfix_expected_fp']
    for f in list(P.glob('runs/*/navfix_navmesh_audit.jsonl')) + list(P.glob('runs/*/actual_execution_audit.jsonl')) + list(P.glob('runs/*/depthspin_depth_audit.jsonl')):
        if not _launched_by_me(f.parent):
            continue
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
            if x['schema'] == 'nav3r-global-cloud-capture-audit/v1':  # redo capture (bare-driven, write disabled, head cache)
                for k in ('task_adapter_absent', 'baseline_ground_exact_native', 'baseline_decision_exact_native', 'write_disabled_verified', 'final_decision_exact_native',
                          'final_ground_exact_native', 'frozen_versions_unchanged', 'no_gradient_graph'):
                    assert x[k] is True, (k, x)
                assert x['arbitration_enabled'] is False and x['f3_applied'] is False and x.get('head_cache_path'), x
                assert x.get('pts2') == PTS2_AUDIT, x  # PTS2 worker provenance (merge depth, tx sidecar, scan index)
                continue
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
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free,memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    return [dict(zip(('gpu', 'free', 'used', 'total', 'util'), map(int, l.split(',')))) for l in raw.splitlines()]


def our_gpu_mib():
    """GPU memory of processes owned by this user, per GPU index (all our processes, including smoke / audits)."""
    uu = {l.split(',')[1].strip(): int(l.split(',')[0]) for l in subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], text=True).splitlines()}
    me = os.environ.get('USER') or subprocess.check_output(['id', '-un'], text=True).strip()
    out = collections.Counter()
    for l in subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'], text=True).splitlines():
        if not l.strip():
            continue
        g, p, m = [x.strip() for x in l.split(',')]
        try:
            u = subprocess.check_output(['ps', '-o', 'user=', '-p', p], text=True).strip()
        except subprocess.CalledProcessError:
            continue
        try:
            args_ = subprocess.check_output(['ps', '-o', 'args=', '-p', p], text=True)
        except subprocess.CalledProcessError:
            continue
        # only THIS package's shard processes are "ours"; other same-user jobs are budgeted like any other user's
        if u == me and str(P) in args_:
            out[uu[g]] += int(m)
    return out


OOM_SIGNS = ('out of memory', 'OutOfMemoryError', 'cudaErrorMemoryAllocation', 'CUDA error: out of memory')


def _is_oom(run_dir):
    txt = ''
    for f in [run_dir / 'navigation.log'] + list(run_dir.glob('rollout/*.stderr.log')):
        try:
            txt += f.read_text(errors='replace')[-20000:]
        except FileNotFoundError:
            pass
    return any(s in txt for s in OOM_SIGNS)


def schedule(arms):
    """v2 (operational, 2026-10-06 ~17:20 UTC; results unaffected): GPUs 4-7 are shared with another user whose usage swings
    between ~0.5 and ~62 GB per card.  v1 gated on instantaneous free memory and 5 shards died of CUDA OOM.  v2:
      * budget per card = total - margin - other_peak - accounted, other_peak = max over the last other_window_s of
        (used - ours) and the configured per-card floor; our usage is ACCOUNTED as sum(job_mib[arm]) of our active shards
        (peak estimates), so our ramp-up and the other user's swings within their recent peak cannot exhaust the card;
      * a shard that fails with CUDA OOM is re-queued for its MISSING indices only (no duplicate records); any other failure,
        or an index failing more than max_retries times, stops launching (failure_draining_inflight) as before;
      * in-flight detection by (arm, index) from launch.json of unfinished run dirs."""
    c = cfg()
    with (P / 'scheduler.lock').open('x') as f:
        f.write(str(os.getpid()))
    eps = episodes(); done = complete(); ix = panel_indices(); random.Random(ORDER_SEED).shuffle(ix)
    chunks = [ix[i:i + CHUNK] for i in range(0, len(ix), CHUNK)]
    target = {a: min(len(ix), int(c['arms'][a].get('limit') or len(ix))) for a in arms}
    inflight_ids = set(); inflight_mib = collections.Counter()
    for d in P.glob('runs/*_chunk*'):
        if d.is_dir() and not (d / 'completion.json').exists():
            try:
                lj = json.loads((d / 'launch.json').read_text())
                inflight_ids |= {(lj['arm'], i) for i in lj['indices']}
                inflight_mib[int(lj['gpu'])] += int(c['job_mib'][lj['arm']])
            except Exception:
                pass
    pending = []
    for k, ch in enumerate(chunks):
        for a in arms:
            if k * CHUNK >= target[a]:
                continue
            miss = [i for i in ch if eps[i]['identity_sha256'] not in done[a] and (a, i) not in inflight_ids]
            if miss:
                pending.append((a, miss))
    if (P / 'STOP_REQUEST').exists():
        pending = []
    state = dict(status='running', scheduler=Path(__file__).name, pid=os.getpid(), started=time.time(), arms=arms, panel_size=len(ix), panel_target=target,
                 jobs=[], pending=len(pending), gpu_samples=[], other_hist={}, retries={}, oom_requeued=0)
    old = P / 'scheduler_status.json'
    if old.exists():
        try:
            o = json.loads(old.read_text())
            state['other_hist'] = o.get('other_hist', {}); state['retries'] = o.get('retries', {}); state['oom_requeued'] = o.get('oom_requeued', 0)
        except Exception:
            pass
    active = []; failed = False
    while pending or active:
        c = cfg()
        caps = {int(k): int(v) for k, v in c['max_point_jobs_per_gpu'].items()}
        job_mib = {a_: int(v) for a_, v in c['job_mib'].items()}
        margin = int(c['margin_mib']); window = float(c['other_window_s'])
        floor = {int(k): int(v) for k, v in c['other_floor_mib'].items()}
        for item in list(active):
            proc, j, log = item
            rc = proc.poll()
            if rc is None:
                continue
            log.close(); j.update(exit_code=rc, finished=time.time()); active.remove(item)
            if rc:
                rd = P / 'runs' / j['tag']; miss = []
                try:
                    miss = json.loads((rd / 'completion.json').read_text()).get('missing_indices') or []
                except Exception:
                    miss = list(j['indices'])
                if miss and _is_oom(rd) and all(state['retries'].get(f"{j['arm']}:{i}", 0) < int(c['max_retries']) for i in miss):
                    for i in miss:
                        state['retries'][f"{j['arm']}:{i}"] = state['retries'].get(f"{j['arm']}:{i}", 0) + 1
                    pending.insert(0, (j['arm'], miss)); state['oom_requeued'] += 1; j['requeued_oom'] = miss
                else:
                    failed = True; j['fatal'] = True
        try:
            audited = audit_ok() > 0
        except Exception as e:  # AssertionError or a malformed audit row / unknown scene: stop launching and diagnose
            state['audit_failure'] = (type(e).__name__ + ': ' + str(e))[:800]; failed = True; audited = False
        state['audit_rows_ok'] = audited
        if (P / 'STOP_REQUEST').exists() and pending:
            state['stop_requested'] = time.time(); pending = []
        cards = {x['gpu']: x for x in gpu_cards()}; ours = our_gpu_mib(); now = time.time()
        for g in caps:
            h = [x for x in state['other_hist'].get(str(g), []) if now - x[0] <= window] + [[now, max(0, cards[g]['used'] - ours[g])]]
            state['other_hist'][str(g)] = h
        if failed:
            state['status'] = 'failure_draining_inflight'
            if not active:
                break
        elif pending and (not state['jobs'] or audited):
            acc = collections.Counter(); n_act = collections.Counter()
            for _, j, _ in active:
                acc[j['gpu']] += job_mib[j['arm']]; n_act[j['gpu']] += 1
            for g, m in inflight_mib.items():
                acc[g] += m
            budget = {}
            for g in caps:
                other_peak = max([x[1] for x in state['other_hist'][str(g)]] + [floor.get(g, 0)])
                budget[g] = cards[g]['total'] - margin - other_peak - acc[g]
            state['budget_mib'] = budget
            for g in sorted(caps, key=lambda g: -budget[g]):
                if caps[g] <= 0:
                    continue
                while pending and n_act[g] < caps[g]:
                    k = next((k for k, (a_, _) in enumerate(pending) if job_mib[a_] <= budget[g]), None)
                    if k is None:
                        break
                    arm, ids = pending.pop(k); budget[g] -= job_mib[arm]; n_act[g] += 1
                    tag = f'{arm}_chunk{ids[0]:04d}_g{g}'
                    if (P / 'runs' / tag).exists():
                        tag += f'_{int(time.time())}'
                    log = (P / 'controller_logs' / (tag + '.log')); log.parent.mkdir(exist_ok=True); log = log.open('a')
                    proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'shard', '--gpu', str(g), '--tag', tag, '--arm', arm, '--indices', ','.join(map(str, ids))],
                                            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
                    j = dict(tag=tag, arm=arm, gpu=g, indices=ids, pid=proc.pid, started=time.time()); state['jobs'].append(j); active.append((proc, j, log))
                    time.sleep(3)
                    if not audited:
                        break
                if not audited:
                    break
        inflight_mib = collections.Counter()
        for d in P.glob('runs/*_chunk*'):
            if d.is_dir() and not (d / 'completion.json').exists() and d.name not in {j['tag'] for j in state['jobs']}:
                try:
                    lj = json.loads((d / 'launch.json').read_text()); inflight_mib[int(lj['gpu'])] += int(job_mib[lj['arm']])
                except Exception:
                    pass
        done = complete()
        state['gpu_samples'] = (state['gpu_samples'] + [dict(t=now, cards=[cards[g] for g in caps], ours={str(k): v for k, v in ours.items()})])[-240:]
        state.update(updated=time.time(), pending=len(pending), active=len(active), completed={a: len(done[a]) for a in arms})
        save(P / 'scheduler_status.json', state)
        if pending or active:
            time.sleep(30)
    done = complete()
    state.update(status='complete' if all(len(done[a]) >= target[a] for a in arms) and not failed else ('stopped' if (P / 'STOP_REQUEST').exists() else 'needs_diagnosis'),
                 completed={a: len(done[a]) for a in arms}, finished=time.time())
    save(P / 'scheduler_status.json', state); (P / 'scheduler.lock').unlink(missing_ok=True)
    return int(state['status'] != 'complete')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['setup', 'schedule', 'shard', 'smoke', 'audit'])
    p.add_argument('--gpu', type=int); p.add_argument('--tag'); p.add_argument('--arm'); p.add_argument('--arms', default=''); p.add_argument('--indices'); p.add_argument('--arms-json'); p.add_argument('--caps', default='10,0,10,10')
    a = p.parse_args()
    if a.mode == 'setup': setup(json.loads(Path(a.arms_json).read_text()), a.caps); sys.exit(0)
    if a.mode == 'audit': print('audit rows ok', audit_ok()); sys.exit(0)
    if a.mode == 'smoke': sys.exit(shard(a.arm, a.gpu, a.tag or f'smoke_{a.arm}_g{a.gpu}_{int(time.time())}', [int(i) for i in a.indices.split(',')]))
    sys.exit(schedule(a.arms.split(',')) if a.mode == 'schedule' else shard(a.arm, a.gpu, a.tag, [int(i) for i in a.indices.split(',')]))
