"""REDO navigation closed loop scheduler (2026-10-07; reports/redo_20261007/PLAN_REDO_ZH.md section 5;
PREREG_REDO_CLOSEDLOOP_ZH.md).  3 arms (E1, head_q_dec, p3mh) x the 1000 HM3D ObjectNav v2 val episodes of
selection1000.json (byte-identical to bare_depthspin_rerun_20261006_r1), fixed protocol (depthspin: depth clip planes,
per-decision 12x30 spin, navmesh re-bake) + REDO runner patches (redo_runner_entry_v1.py, byte-identical to the train capture
package: BFIX a+b, generic confirmation rule hook, strict-JSON records, component sha map), with EVERY component taken from
ONE components.json (components_v1.py).  Derived from bare_redo_train_capture_20261007_r1/run_redo_capture_v1.py (scheduling:
budget against the other users' recent peak, OUR shards identified by this package path, OOM re-queue of missing indices only,
in-flight aware) with:
  * split val, 3 arms interleaved in chunks of 4 (ORDER_SEED fixed), per-arm stop flags (E1: none), per-arm component maps
    (NAV3R_COMPONENT_SHAS), NAV3R_CONFIRM_RULE / NAV3R_BFIX for every arm, the TEACH block can never run (NAV3R_TEACHER_PATH
    is stripped and asserted absent; the runner additionally asserts split == train if it were set);
  * habitat only on GPUs 4/6/7 (GPU 5 SIGABRTs): cap 5 must be 0, any GPU outside {4,6,7} is never used;
  * no videos (runner null writer), request files in /dev/shm, no capture outputs, no bytecode writes;
  * schedule refuses placeholder components and a missing final prereg; smoke runs (runs/smoke_*) are never counted.
Modes: setup --components F [--caps 10,0,10,10] [--replace] | smoke --arm A --gpu G --indices i,j | schedule [--arms a,b,c]
       | shard (internal) | audit
v1_1 (supersedes run_redo_closedloop_v1.py; review MINOR-1 / MINOR-4): components_v1_1 (null sources are errors, pinned
production sources), analysis file redo_closedloop_validate_v1_1.py; the config records the scheduler name and schedule /
shard refuse a config written by another scheduler version."""
import argparse, collections, hashlib, json, os, random, re, shutil, subprocess, sys, time
from pathlib import Path

sys.dont_write_bytecode = True
P = Path(__file__).resolve().parent; R = P.parents[1]
sys.path.insert(0, str(P))
import components_v1_1 as CV  # noqa: E402

E5X_CFG = R / 'publication/bare_e5x_panel66_20260919_r1/package_config.json'
CODE = R / 'staging/memory_fix_20260921/code'
WORKER_PY = R / 'physbench_envs/envs/physbench-objectnav-mtu3d/bin/python'   # = $worker of run_objectnav_v26_eval_h100.sh (has torch)
DS = R / 'publication/bare_depthspin_rerun_20261006_r1'          # source of byte-identical copies (verified at setup)
CAP = R / 'publication/bare_redo_train_capture_20261007_r1'      # source of the runner entry copy (verified at setup)
NAVFIX = {"agent_height": 1.41, "agent_radius": 0.17, "agent_max_climb": 0.1, "cell_height": 0.05}
CHUNK = 4; ORDER_SEED = 20261007
ARMS = CV.ARMS
ALLOWED_GPUS = (4, 6, 7)
SMOKE_MIN_FREE_MIB = 14336
OLD = R / 'publication/bare_redo_closedloop_20261007_r1'   # c1000: OLD package, READ-ONLY (its complete identities are not re-run)
SHM = Path('/dev/shm/nav3r_redo_c1000_E1_20261011')
CODE_FILES = ('scripts/mtu3d_objectnav_worker.py', 'scripts/run_mtu3d_objectnav_ab.py', 'scripts/run_objectnav_v26_eval_h100.sh',
              'nav3r/integration/mtu3d_ptv3_bare_frame_v182b.py', 'nav3r/integration/mtu3d_ptv3_layer34_quality_gate_v182.py',
              'nav3r/navigation/mtu3d_objectnav.py', 'third_party/MTU3D/hm3d-online/data_utils.py')
# runtime files: pinned in code_sha256, re-verified by every shard, part of the per-record component map
PKG_FILES = ('redo_runner_entry_v1.py', 'e1_worker_entry_redo_v1.py', 'f3_worker_entry_redo_v1.py', 'p1_worker_entry_redo_v1.py', 'f4_head_patch.py',
             'components_v1_1.py', 'f3_head_infer.py', 'p1_proposals.py', 'mh_policy_patch.py', 'writeoff_control.py', 'selection1000.json', 'navfix_expected_fp.json')
# analysis files + preregs: pinned in analysis_sha256 at setup (frozen analysis; not part of the record provenance map)
ANALYSIS_FILES = ('depthspin_validate_v1.py', 'redo_closedloop_validate_v1_1.py', 'redo_closedloop_compare_v1.py')
IDENTICAL = {'redo_runner_entry_v1.py': (CAP, '5ab0be69f676a184f9ca9910af5a0f63eeac14db7388f98f732a1e8ce884a27c'),
             'f3_head_infer.py': (DS, '352eff5a486b18dc747fdfbefe02291c1597bc4dea60b6d505178dc0fb048411'),
             'p1_proposals.py': (DS, '0a40ed5f75aca6f155eda17b9ef6ab27b42c0dfbcb1d1b5a5524e7242ce5a146'),
             'mh_policy_patch.py': (DS, '61a0593dd54d7ad310b6af94f7aed94d61a1b4622e553543155a6c0fadd6a15c'),
             'writeoff_control.py': (DS, 'acd893145c52ff09416a0347e86362dcea742185657af8d06537e73361573564'),
             'selection1000.json': (DS, '307ec8e44c2392870d8f9098b4d3de34afc7657184e781331a86b0dad63004a6'),
             'navfix_expected_fp.json': (DS, 'bacfdeec6b1ea34d042681a25d0d6e7081c2356edcde7dc8aca753cf0362c619'),
             'depthspin_validate_v1.py': (DS, '9e6f738ee5acc8cc1edef2af00dd9ae71c7152ec7fde93eccfd389931d4652f0')}
PREREG_FINAL = 'PREREG_REDO_CLOSEDLOOP_ZH.md'
AUDIT_INVARIANTS = ['task_adapter_absent', 'baseline_ground_exact_native', 'baseline_decision_exact_native', 'write_disabled_verified', 'final_decision_exact_native', 'frozen_versions_unchanged', 'no_gradient_graph']
EXEC_OLD = 'exec "$driver" "$code/scripts/run_mtu3d_objectnav_ab.py" \\\n'
EXEC_NEW = 'exec "$driver" "$NAV3R_NAVFIX_RUNNER" \\\n'
ENV_STRIP = ('OBJECTNAV_', 'NAV3R_')


def sha(p): return CV.sha_file(p)


def save(p, j):
    t = p.with_suffix(p.suffix + '.tmp'); t.write_text(json.dumps(j, indent=2)); os.replace(t, p)


def cfg():
    return json.loads((P / 'package_config.json').read_text())


def setup(components, caps, replace):
    """validate components.json (deep), derive the arms and per-arm component maps, pin every code / package file sha."""
    c4, c5, c6, c7 = [int(x) for x in caps.split(',')]
    assert c5 == 0, 'GPU 5 must have cap 0 (habitat SIGABRT on GPU 5)'
    for f, (src, h) in IDENTICAL.items():
        assert sha(P / f) == h == sha(src / f), ('byte-identical copy check failed', f)
    comp = CV.load(components, deep=False)
    # deep checks (torch checkpoints) in the WORKER interpreter (the scheduler's habitat python has no torch)
    deep = subprocess.run([str(WORKER_PY), str(P / 'components_v1_1.py'), 'check', str(components), '--deep'], capture_output=True, text=True,
                          env=dict({k: v for k, v in os.environ.items() if not k.startswith(ENV_STRIP)}, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES=''))
    assert deep.returncode == 0, ('deep components check failed', deep.stdout[-2000:], deep.stderr[-2000:])
    arms = CV.derive_arms(comp)
    files = {k: sha(CODE / k) for k in CODE_FILES}
    for f in PKG_FILES + (Path(__file__).name,):
        files[f] = sha(P / f)
    analysis = {f: sha(P / f) for f in ANALYSIS_FILES}
    for f in (PREREG_FINAL, 'PREREG_REDO_CLOSEDLOOP_DRAFT_ZH.md'):
        if (P / f).exists():
            analysis[f] = sha(P / f)
    for a_, s in arms.items():
        assert (P / s['worker_entry']).is_file(), s['worker_entry']
    out = P / 'package_config.json'
    if out.exists():
        old = json.loads(out.read_text())
        assert replace, 'package_config.json exists: pass --replace (the old config is kept as package_config_superseded_<utc>.json)'
        assert not list(P.glob('runs/*_chunk*')), 'production runs exist: refusing to change the configuration under them'
        os.replace(out, P / f"package_config_superseded_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json")
    e5 = json.loads(E5X_CFG.read_text())
    maps = {a_: CV.component_map(comp, a_, s, files) for a_, s in arms.items()}
    j = dict(schema='nav3r-redo-closedloop-package-config/v1', scheduler=Path(__file__).name, created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), runtime_root=str(R), code_root=str(CODE),
             provenance=e5['provenance'], point_pipeline_note='v182b seed-777 provenance is used only to instantiate the point pipeline; its layer3->4 write is disabled (WriteControl), so the point branch output equals the frozen baseline before the identity head',
             stop_flags=None, selection_file=str(P / 'selection1000.json'), split='val', navfix_navmesh_settings=NAVFIX,
             navfix_expected_fp=json.loads((P / 'navfix_expected_fp.json').read_text()), mh_policy_patch_sha256=sha(P / 'mh_policy_patch.py'),
             arms=arms, components=dict(file=comp['_file'], sha256=comp['_sha256'], status=comp['status'], placeholder=bool(comp.get('placeholder')),
                                        confirm_rule=comp['_confirm'], expected_stop_rule_head_arms=comp['_stop_rule'], summary=CV.summary(comp),
                                        deep_check=dict(interpreter=str(WORKER_PY), ok=True)),
             component_maps=maps, allowed_gpus=list(ALLOWED_GPUS), max_point_jobs_per_gpu={'4': c4, '5': 0, '6': c6, '7': c7}, min_free_mib=8192,
             job_mib={'E1': 5000, 'head_q_dec': 4800, 'p3mh': 11800}, margin_mib=2560, other_window_s=7200, other_floor_mib={'4': 0, '5': 0, '6': 0, '7': 0}, max_retries=3,
             depthspin=dict(depth_clip_planes='habitat_sim_default', mapper_depth='>5m -> 5.0', per_decision_spin=12),
             redo=dict(confirm_rule=comp['_confirm'], bfix='a+b', teacher=None, f4='identity head sees mtu3d_query_features.half().float()', order_seed=ORDER_SEED, chunk=CHUNK),
             code_sha256=files, analysis_sha256=analysis)
    save(out, j)
    print(json.dumps(dict(components=j['components']['summary'], caps=j['max_point_jobs_per_gpu'], arms=list(arms), prereg_final=PREREG_FINAL in analysis), indent=1))


def verify_components(c):
    """components.json unchanged, arms re-derived == configured arms, component maps unchanged (cheap: sha only)."""
    comp = CV.load(c['components']['file'], deep=False)
    assert comp['_sha256'] == c['components']['sha256'], 'components.json changed since setup'
    arms = CV.derive_arms(comp)
    assert arms == c['arms'], 'arms derived from components.json differ from package_config arms'
    for a_, s in arms.items():
        assert CV.component_map(comp, a_, s, c['code_sha256']) == c['component_maps'][a_], ('component map changed', a_)
    return comp


def episodes():
    return json.loads(Path(cfg()['selection_file']).read_text())['episodes']


def panel_indices():
    return list(range(len(episodes())))


def config(arm, gpu, tag):
    c = cfg(); spec = c['arms'][arm]; prov = c['provenance']; out = P / 'runs' / tag
    assert int(gpu) in ALLOWED_GPUS, ('habitat only on GPUs 4/6/7', gpu)
    env = {k: v for k, v in os.environ.items() if not k.startswith(ENV_STRIP)}
    bare = spec['policy'] == 'mtu3d_baseline'
    env.update(OBJECTNAV_V26_CODE_ROOT=str(CODE), OBJECTNAV_V26_EVAL_SELECTION=str(c['selection_file']), OBJECTNAV_V26_EVAL_SPLIT=c['split'],
               OBJECTNAV_V26_EVAL_ROOT=str(out), OBJECTNAV_V26_POINT_CONTROL=spec.get('point_control', 'none'), OBJECTNAV_V26_TASK_ADAPTER='',
               OBJECTNAV_V26_ADAPTER_REPORT='' if bare else prov['adapter_report'], OBJECTNAV_V182_AGGREGATE_REPORT='' if bare else prov['aggregate_report'],
               OBJECTNAV_V182B_BARE_ADAPTER='0' if bare else '1', OBJECTNAV_V182B_EXPLORATORY='0' if bare else '1', OBJECTNAV_V183_ACTIVE_CLASS_SAFE='0', OBJECTNAV_V183_MECHANISM_REPORT='',
               OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152='0', OBJECTNAV_V26_MAX_STEPS='500', OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE='defer_commit_until_translation',
               OBJECTNAV_V26_CUDA_VISIBLE_DEVICES=str(gpu), OBJECTNAV_V26_HABITAT_GPU_INDEX='0', NAV3R_CPL_ALLOW_NO_POINT_BASELINE_ABSTENTION='0' if bare else '1',
               NAV3R_BARE_ARM=arm, NAV3R_BARE_ARM_SPEC=json.dumps(spec, sort_keys=True), NAV3R_BARE_WORKER=str(P / spec['worker_entry']), NAV3R_RECON_FIX=spec.get('recon_fix', 'none'),
               NAV3R_BARE_AUDIT_PATH=str(out / 'actual_execution_audit.jsonl'), OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='4',
               # defaults = depthspin / capture schedulers (only the p3mh arm has a point map; its spec sets all three)
               NAV3R_MEMORY_EVICT=spec.get('memory_evict', 'confidence'), NAV3R_PTV3_CONF_PERCENTILE=str(spec.get('ptv3_conf_percentile', '25.0')), NAV3R_PTV3_OVERCAP=spec.get('ptv3_overcap', 'confidence'),
               NAV3R_NAVFIX_RUNNER=str(P / 'redo_runner_entry_v1.py'), NAV3R_NAVFIX_AUDIT_PATH=str(out / 'navfix_navmesh_audit.jsonl'),
               NAV3R_DEPTHSPIN_AUDIT_PATH=str(out / 'depthspin_depth_audit.jsonl'),
               NAV3R_CONFIRM_RULE=json.dumps(c['redo']['confirm_rule'], sort_keys=True), NAV3R_BFIX='a+b',
               NAV3R_COMPONENT_SHAS=json.dumps(c['component_maps'][arm], sort_keys=True),
               NAV3R_NAVFIX_REQUEST_ROOT=str(SHM / tag), PYTHONDONTWRITEBYTECODE='1')
    if bare:
        for k in ('OBJECTNAV_V182B_BARE_ADAPTER', 'OBJECTNAV_V182B_EXPLORATORY', 'OBJECTNAV_V26_ADAPTER_REPORT', 'OBJECTNAV_V182_AGGREGATE_REPORT'):
            env.pop(k, None)
    assert 'NAV3R_TEACHER_PATH' not in env and 'NAV3R_CAPTURE_ROOT' not in env and c['split'] == 'val'
    text = (CODE / 'scripts/run_objectnav_v26_eval_h100.sh').read_text()
    old = '--worker-script "$code/scripts/mtu3d_objectnav_worker.py"'; assert text.count(old) == 1
    text = text.replace(old, '--worker-script "$NAV3R_BARE_WORKER"')
    old2 = '  --video-fps 6 \\\n'; assert text.count(old2) == 1
    flags = spec['stop_flags']
    assert isinstance(flags, list) and (arm != 'E1' or flags == [])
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
    # run_dir given: only that shard's records (used by shard() at its end, with the arm passed explicitly); smoke dirs never count
    out = {a: {} for a in cfg()['arms']}
    files = run_dir.glob('rollout/records_*.jsonl') if run_dir is not None else P.glob('runs/*_chunk*/rollout/records_*.jsonl')
    for f in files:
        arm = arm_override if arm_override is not None else f.parts[-3].split('_chunk')[0]
        if arm not in out: continue
        for i in _complete_ids(f):
            out[arm].setdefault(i, True)
    return out


def complete_merged():
    """c1000: identities already complete in the OLD package (read-only) count as done, so only missing episodes are queued."""
    out = complete()
    for f in OLD.glob('runs/*_chunk*/rollout/records_*.jsonl'):
        arm = f.parts[-3].split('_chunk')[0]
        if arm not in out: continue
        for i in _complete_ids(f):
            out[arm].setdefault(i, True)
    return out


def shard(arm, gpu, tag, indices):
    c = cfg()
    assert c.get('scheduler') == Path(__file__).name, ('package_config written by another scheduler version', c.get('scheduler'))
    assert arm in c['arms'] and int(gpu) in ALLOWED_GPUS
    for k, h in c['code_sha256'].items():
        if '/' in k: assert sha(CODE / k) == h, k
        else: assert sha(P / k) == h, k
    verify_components(c)
    eps = episodes(); assert indices and len(indices) == len(set(indices)) and all(0 <= i < len(eps) for i in indices)
    out, env, text, prov, flags = config(arm, gpu, tag); out.mkdir(parents=True, exist_ok=False)
    policy = c['arms'][arm]['policy']
    adapter = prov['adapter_checkpoint'] if policy == 'nav3r_zplusm_mtu3d' else str(R / 'ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823/best_adapter_v182.pt')
    command = ['bash', '-s', '--', policy, adapter, str(gpu), ','.join(map(str, indices)), 'rollout']
    j = dict(arm=arm, spec=c['arms'][arm], gpu=gpu, indices=indices, started=time.time(), command=command, policy=policy, stop_flags=flags, code_root=str(CODE),
             navfix=c['navfix_navmesh_settings'], depthspin=c['depthspin'], redo=c['redo'], components=dict(file=c['components']['file'], sha256=c['components']['sha256'],
             status=c['components']['status'], placeholder=c['components']['placeholder']), scheduler=Path(__file__).name)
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


def audit_ok(pattern='runs/*_chunk*'):
    # per-file cache keyed by size: only files that grew are re-validated
    c = cfg(); n = 0; exp = c['navfix_expected_fp']
    for f in [x for d in P.glob(pattern) for x in (d / 'navfix_navmesh_audit.jsonl', d / 'actual_execution_audit.jsonl', d / 'depthspin_depth_audit.jsonl') if x.exists()]:
        st = f.stat().st_size; ent = _AUDIT_CACHE.get(f)
        if ent is not None and ent[0] == st:
            n += ent[1]; continue
        k = _audit_file(f, c, exp); _AUDIT_CACHE[f] = (st, k); n += k
    return n


def _audit_file(f, c, exp):
    n = 0; arm = f.parent.name.split('_chunk')[0] if '_chunk' in f.parent.name else json.loads((f.parent / 'launch.json').read_text())['arm']
    spec = c['arms'][arm]; csha = c['components']['sha256']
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
    for l in f.open():
        if not l.endswith('\n'): continue
        x = json.loads(l); n += 1
        assert x.get('arm') == arm and x.get('redo_components_sha256') == csha, ('audit row arm / components sha', arm, x.get('arm'), x.get('redo_components_sha256'))
        if arm == 'E1':
            assert x['schema'] == 'nav3r-bare-mtu3d-navfix-actual-output/v1', x
            for k in ('ground_exact_native', 'decision_exact_native', 'og3d_exact_native', 'task_adapter_absent', 'point_system_absent', 'point_encoder_absent', 'frozen_versions_unchanged'):
                assert x[k] is True, (k, x)
            assert x['arbitration_enabled'] is False, x
            continue
        assert x['f3_qfeat_rounding'] == 'fp16' and x['f3_f4']['qfeat_rounding'] == 'fp16', x
        assert x['decision_override_theta'] == spec['decision_override_theta'] and x['f3_head_checkpoint'] == spec['head_checkpoint'], x
        if arm == 'head_q_dec':
            assert x['schema'] == 'nav3r-f3-head-fusion-nav-audit/v1' and x['arbitration_enabled'] is False, x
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
        assert x['p1_theta_q'] == spec['p1']['theta_q'] and x['p1_backbone_state'] == spec['p1']['backbone_state'], x
        assert x['p1_constants']['platt_a'] == spec['platt']['a'] and x['p1_constants']['platt_b'] == spec['platt']['b'] and x['p1_constants']['memory_policy'] == spec['memory_policy']['name'], x
        if not x['p1_proposal_inserted']: assert x['final_ground_exact_f3'] is True, x
    return n


def gpu_cards():
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free,memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    return [dict(zip(('gpu', 'free', 'used', 'total', 'util'), map(int, l.split(',')))) for l in raw.splitlines()]


def our_gpu_mib():
    """GPU memory of THIS package's processes per GPU index (other same-user jobs are budgeted like any other user's)."""
    uu = {l.split(',')[1].strip(): int(l.split(',')[0]) for l in subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], text=True).splitlines()}
    me = os.environ.get('USER') or subprocess.check_output(['id', '-un'], text=True).strip()
    out = collections.Counter()
    for l in subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'], text=True).splitlines():
        if not l.strip():
            continue
        g, p, m = [x.strip() for x in l.split(',')]
        try:
            u = subprocess.check_output(['ps', '-o', 'user=', '-p', p], text=True).strip()
            args_ = subprocess.check_output(['ps', '-o', 'args=', '-p', p], text=True)
        except subprocess.CalledProcessError:
            continue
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


def smoke(arm, gpu, indices):
    """one smoke shard (records under runs/smoke_*, never counted); exclusive lock; GPU 4/6/7 with >= 14 GB free right now."""
    assert int(gpu) in ALLOWED_GPUS, 'habitat smoke only on GPUs 4/6/7'
    free = {x['gpu']: x['free'] for x in gpu_cards()}
    assert free[int(gpu)] >= SMOKE_MIN_FREE_MIB, (f'GPU {gpu} has {free[int(gpu)]} MiB free < {SMOKE_MIN_FREE_MIB}: not launching the smoke', free)
    lock = P / 'smoke.lock'
    fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)  # max one smoke at a time
    try:
        os.write(fd, str(os.getpid()).encode())
        return shard(arm, gpu, f'smoke_{arm}_g{gpu}_{int(time.time())}', indices)
    finally:
        os.close(fd); lock.unlink()


def schedule(arms):
    """budget per card = total - margin - other_peak - accounted (other_peak = max over other_window_s of used - OUR package's
    usage); OOM failures re-queued for missing indices only (max_retries); any other failure / audit exception stops launching."""
    c = cfg()
    assert c.get('scheduler') == Path(__file__).name, ('package_config written by another scheduler version', c.get('scheduler'))
    assert not c['components']['placeholder'] and c['components']['status'] == 'PRODUCTION', 'placeholder components: refusing to schedule production runs'
    assert PREREG_FINAL in c['analysis_sha256'], f'final {PREREG_FINAL} not pinned in package_config (write it, then re-run setup --replace)'
    for f, h in c['analysis_sha256'].items():
        assert sha(P / f) == h, ('prereg / analysis file changed since setup', f)
    assert set(arms) <= set(c['arms'])
    verify_components(c)
    with (P / 'scheduler.lock').open('x') as f:
        f.write(str(os.getpid()))
    eps = episodes(); done = complete_merged(); ix = panel_indices(); random.Random(ORDER_SEED).shuffle(ix)
    chunks = [ix[i:i + CHUNK] for i in range(0, len(ix), CHUNK)]
    target = {a: len(ix) for a in arms}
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
            miss = [i for i in ch if eps[i]['identity_sha256'] not in done[a] and (a, i) not in inflight_ids]
            if miss:
                pending.append((a, miss))
    if (P / 'STOP_REQUEST').exists():
        pending = []
    state = dict(status='running', scheduler=Path(__file__).name, pid=os.getpid(), started=time.time(), arms=arms, panel_size=len(ix), panel_target=target,
                 jobs=[], pending=len(pending), gpu_samples=[], other_hist={}, retries={}, oom_requeued=0, components_sha256=c['components']['sha256'])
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
        caps = {int(k): int(v) for k, v in c['max_point_jobs_per_gpu'].items() if int(k) in ALLOWED_GPUS}
        assert int(c['max_point_jobs_per_gpu'].get('5', 0)) == 0, 'GPU 5 cap must stay 0'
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
                if caps[g] <= 0 or g not in ALLOWED_GPUS:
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
        done = complete_merged()
        state['gpu_samples'] = (state['gpu_samples'] + [dict(t=now, cards=[cards[g] for g in caps], ours={str(k): v for k, v in ours.items()})])[-240:]
        state.update(updated=time.time(), pending=len(pending), active=len(active), completed={a: len(done[a]) for a in arms})
        save(P / 'scheduler_status.json', state)
        if pending or active:
            time.sleep(30)
    done = complete_merged()
    state.update(status='complete' if all(len(done[a]) >= target[a] for a in arms) and not failed else ('stopped' if (P / 'STOP_REQUEST').exists() else 'needs_diagnosis'),
                 completed={a: len(done[a]) for a in arms}, finished=time.time())
    save(P / 'scheduler_status.json', state); (P / 'scheduler.lock').unlink(missing_ok=True)
    return int(state['status'] != 'complete')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['setup', 'schedule', 'shard', 'smoke', 'audit'])
    p.add_argument('--gpu', type=int); p.add_argument('--tag'); p.add_argument('--arm'); p.add_argument('--arms', default=','.join(ARMS)); p.add_argument('--indices')
    p.add_argument('--components'); p.add_argument('--caps', default='10,0,10,10'); p.add_argument('--replace', action='store_true'); p.add_argument('--pattern', default='runs/*_chunk*')
    a = p.parse_args()
    if a.mode == 'setup': setup(a.components, a.caps, a.replace); sys.exit(0)
    if a.mode == 'audit': print('audit rows ok', audit_ok(a.pattern)); sys.exit(0)
    if a.mode == 'smoke': sys.exit(smoke(a.arm, a.gpu, [int(i) for i in a.indices.split(',')]))
    sys.exit(schedule(a.arms.split(',')) if a.mode == 'schedule' else shard(a.arm, a.gpu, a.tag, [int(i) for i in a.indices.split(',')]))
