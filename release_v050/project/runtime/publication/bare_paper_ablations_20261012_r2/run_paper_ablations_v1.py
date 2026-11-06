"""PAPER ABLATIONS 2026-10-12 (build_abl_pkg_v1_1.py): copy of the E1+P1 scheduler; arms = ablation_arms.json conditions on top of
the E1+P1 spec (same components / protocol), arm-major queue order, per-arm ablation env (NAV3R_P1_CONTROL etc.).  Original docstring:
E1+P1 closed-loop scheduler (user decision 2026-10-08: PRIMARY navigation contrast = "E1 + P1" vs "E1"; PREREG addendum
PREREG_E1P1_ADDENDUM_ZH.md).  One arm, e1p1 (bare MTU3D + C0 + BFIX a+b + P1 point proposals, no identity head / rule D /
M1/M2), on the same 1000 val episodes (selection1000.json), protocol, runner entry (redo_runner_entry_v1.py, byte-identical),
chunking (4) and ORDER_SEED (20261007) as the main redo closed loop bare_redo_closedloop_20261007_r1, whose E1 arm is the
paired control.  Derived from run_redo_closedloop_v1_1.py (budget against the other users' recent peak, OOM re-queue of
missing indices only, GPUs 4/6/7 only, cap 5 == 0, NAV3R_*/OBJECTNAV_* env stripped, teacher never, no videos) with SHARED GPU
accounting with the main package (pattern of bare_redo_train_capture_sup_20261007_r1/run_redo_capture_sup_v1.py): processes
of BOTH packages count as "ours", and the main package's in-flight run dirs (no completion.json, launch pid alive) are
accounted at the main package's job_mib (read from its package_config at every loop, read-only).  The main package is never
written.  Modes: setup --components F [--caps 10,0,10,10] [--replace] | smoke --gpu G --indices i,j | schedule | shard | audit"""
import argparse, collections, hashlib, json, os, random, re, shutil, subprocess, sys, time
from pathlib import Path

sys.dont_write_bytecode = True
P = Path(__file__).resolve().parent; R = P.parents[1]
sys.path.insert(0, str(P))
import components_e1p1_v1 as CV  # noqa: E402

E5X_CFG = R / 'publication/bare_e5x_panel66_20260919_r1/package_config.json'
CODE = R / 'staging/memory_fix_20260921/code'
WORKER_PY = R / 'physbench_envs/envs/physbench-objectnav-mtu3d/bin/python'
MAIN = R / 'publication/bare_redo_closedloop_20261007_r1'   # paired E1 control + shared GPU accounting (READ-ONLY)
NAVFIX = {"agent_height": 1.41, "agent_radius": 0.17, "agent_max_climb": 0.1, "cell_height": 0.05}
CHUNK = 4; ORDER_SEED = 20261007
ARMS = CV.ARMS
ALLOWED_GPUS = (4, 6, 7)
SMOKE_MIN_FREE_MIB = 14336
SHM = Path('/dev/shm/nav3r_paper_abl_20261012')
CODE_FILES = ('scripts/mtu3d_objectnav_worker.py', 'scripts/run_mtu3d_objectnav_ab.py', 'scripts/run_objectnav_v26_eval_h100.sh',
              'nav3r/integration/mtu3d_ptv3_bare_frame_v182b.py', 'nav3r/integration/mtu3d_ptv3_layer34_quality_gate_v182.py',
              'nav3r/navigation/mtu3d_objectnav.py', 'third_party/MTU3D/hm3d-online/data_utils.py')
PKG_FILES = ('redo_runner_entry_v1.py', 'e1p1abl_worker_entry_v1.py', 'components_e1p1_v1.py', 'components_v1_1.py', 'p1_proposals.py', 'mh_policy_patch.py',
             'writeoff_control.py', 'selection1000.json', 'navfix_expected_fp.json', 'p1_proposals_abl.py', 'ablation_arms.json')
ANALYSIS_FILES = ('depthspin_validate_v1.py', 'redo_closedloop_validate_e1p1_v1.py', 'redo_closedloop_compare_e1p1_v1.py')
IDENTICAL = {'redo_runner_entry_v1.py': '5ab0be69f676a184f9ca9910af5a0f63eeac14db7388f98f732a1e8ce884a27c',
             'p1_proposals.py': '0a40ed5f75aca6f155eda17b9ef6ab27b42c0dfbcb1d1b5a5524e7242ce5a146',
             'mh_policy_patch.py': '61a0593dd54d7ad310b6af94f7aed94d61a1b4622e553543155a6c0fadd6a15c',
             'writeoff_control.py': 'acd893145c52ff09416a0347e86362dcea742185657af8d06537e73361573564',
             'selection1000.json': '307ec8e44c2392870d8f9098b4d3de34afc7657184e781331a86b0dad63004a6',
             'navfix_expected_fp.json': 'bacfdeec6b1ea34d042681a25d0d6e7081c2356edcde7dc8aca753cf0362c619',
             'depthspin_validate_v1.py': '9e6f738ee5acc8cc1edef2af00dd9ae71c7152ec7fde93eccfd389931d4652f0',
             'components_v1_1.py': '533892f75005269a265f303a50e9f3ee8df4a5fec4fd228ddd0a05a68e488ef7'}   # all copied from MAIN
PREREG_FINAL = 'PREREG_PAPER_ABLATIONS_ZH.md'
PREREG_DRAFT = 'PREREG_PAPER_ABLATIONS_DRAFT_ZH.md'
EXEC_OLD = 'exec "$driver" "$code/scripts/run_mtu3d_objectnav_ab.py" \\\n'
EXEC_NEW = 'exec "$driver" "$NAV3R_NAVFIX_RUNNER" \\\n'
ENV_STRIP = ('OBJECTNAV_', 'NAV3R_')
MAIN_JOB_MIB_DEFAULT = {'E1': 5000, 'head_q_dec': 4800, 'p3mh': 11800}


def sha(p): return CV.sha_file(p)


def save(p, j):
    t = p.with_suffix(p.suffix + '.tmp'); t.write_text(json.dumps(j, indent=2)); os.replace(t, p)


def cfg():
    return json.loads((P / 'package_config.json').read_text())


def main_cfg():
    return json.loads((MAIN / 'package_config.json').read_text())


ABL_FILE = 'ablation_arms.json'


def abl_arms(comp):
    """ablation arms = the E1+P1 arm spec (components json) + per-arm controls from ablation_arms.json (pinned)."""
    base = CV.derive_arms(comp)['e1p1']; spec = json.loads((P / ABL_FILE).read_text()); out = {}
    for name, a in spec['arms'].items():
        assert name.startswith('abl_') and '_chunk' not in name, name
        s = json.loads(json.dumps(base)); s['worker_entry'] = 'e1p1abl_worker_entry_v1.py'; s['point_control'] = a['point_control']; s['ablation'] = a
        for k, v in (a.get('p1_override') or {}).items():
            s['p1'][k] = v
        s['description'] = 'ABLATION ' + name + ': ' + a['description'] + ' | base: ' + base['description']
        out[name] = s
    return out


def setup(components, caps, replace):
    c4, c5, c6, c7 = [int(x) for x in caps.split(',')]
    assert c5 == 0, 'GPU 5 must have cap 0 (habitat SIGABRT on GPU 5)'
    for f, h in IDENTICAL.items():
        assert sha(P / f) == h == sha(MAIN / f), ('byte-identical copy check failed', f)
    comp = CV.load(components, deep=False)
    deep = subprocess.run([str(WORKER_PY), str(P / 'components_e1p1_v1.py'), 'check', str(components), '--deep'], capture_output=True, text=True,
                          env=dict({k: v for k, v in os.environ.items() if not k.startswith(ENV_STRIP)}, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES=''))
    assert deep.returncode == 0, ('deep components check failed', deep.stdout[-2000:], deep.stderr[-2000:])
    arms = abl_arms(comp)
    mc = main_cfg()
    # paired control: the main package's E1 arm must have the same protocol (same code root / runner / selection / navmesh /
    # confirm rule / BFIX, no stop flags) -- read-only check
    assert mc['code_root'] == str(CODE) and mc['code_sha256']['redo_runner_entry_v1.py'] == IDENTICAL['redo_runner_entry_v1.py'], 'main package protocol differs'
    assert mc['redo']['confirm_rule'] == comp['_confirm'] and mc['redo']['bfix'] == 'a+b' and mc['arms']['E1']['stop_flags'] == [], 'main E1 arm is not the paired control'
    assert mc['code_sha256']['selection1000.json'] == IDENTICAL['selection1000.json'] and mc['navfix_navmesh_settings'] == NAVFIX
    for k in CODE_FILES:
        assert sha(CODE / k) == mc['code_sha256'][k], ('code root differs from the main package', k)
    files = {k: sha(CODE / k) for k in CODE_FILES}
    for f in PKG_FILES + (Path(__file__).name,):
        files[f] = sha(P / f)
    analysis = {f: sha(P / f) for f in ANALYSIS_FILES}
    for f in (PREREG_FINAL, PREREG_DRAFT):
        if (P / f).exists():
            analysis[f] = sha(P / f)
    for a_, s in arms.items():
        assert (P / s['worker_entry']).is_file(), s['worker_entry']
    out = P / 'package_config.json'
    if out.exists():
        assert replace, 'package_config.json exists: pass --replace (the old config is kept as package_config_superseded_<utc>.json)'
        assert not list(P.glob('runs/*_chunk*')), 'production runs exist: refusing to change the configuration under them'
        os.replace(out, P / f"package_config_superseded_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json")
    e5 = json.loads(E5X_CFG.read_text())
    maps = {a_: CV.component_map(comp, a_, s, files) for a_, s in arms.items()}
    j = dict(schema='nav3r-redo-closedloop-e1p1-package-config/v1', scheduler=Path(__file__).name, created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
             runtime_root=str(R), code_root=str(CODE), provenance=e5['provenance'],
             point_pipeline_note='v182b seed-777 provenance is used only to instantiate the point pipeline; its layer3->4 write is disabled (WriteControl), so the point branch output equals the frozen baseline; no identity head',
             stop_flags=None, selection_file=str(P / 'selection1000.json'), split='val', navfix_navmesh_settings=NAVFIX,
             navfix_expected_fp=json.loads((P / 'navfix_expected_fp.json').read_text()), mh_policy_patch_sha256=sha(P / 'mh_policy_patch.py'),
             arms=arms, components=dict(file=comp['_file'], sha256=comp['_sha256'], status=comp['status'], placeholder=bool(comp.get('placeholder')),
                                        confirm_rule=comp['_confirm'], summary=CV.summary(comp), deep_check=dict(interpreter=str(WORKER_PY), ok=True)),
             component_maps=maps, main_package=dict(path=str(MAIN), package_config_sha256=sha(MAIN / 'package_config.json'), scheduler=mc.get('scheduler'),
                                                    components_sha256=mc['components']['sha256'], e1_arm=mc['arms']['E1'], confirm_rule=mc['redo']['confirm_rule']),
             allowed_gpus=list(ALLOWED_GPUS), max_point_jobs_per_gpu={'4': c4, '5': 0, '6': c6, '7': c7}, min_free_mib=8192,
             job_mib={a_: 11800 for a_ in arms}, margin_mib=2560, other_window_s=7200, other_floor_mib={'4': 0, '5': 0, '6': 0, '7': 0}, max_retries=3,
             depthspin=dict(depth_clip_planes='habitat_sim_default', mapper_depth='>5m -> 5.0', per_decision_spin=12),
             redo=dict(confirm_rule=comp['_confirm'], bfix='a+b', teacher=None, identity_head=None, rule_d=None, order_seed=ORDER_SEED, chunk=CHUNK),
             code_sha256=files, analysis_sha256=analysis)
    save(out, j)
    print(json.dumps(dict(components=j['components']['summary'], caps=j['max_point_jobs_per_gpu'], arms=list(arms), prereg_final=PREREG_FINAL in analysis), indent=1))


def verify_components(c):
    comp = CV.load(c['components']['file'], deep=False)
    assert comp['_sha256'] == c['components']['sha256'], 'components json changed since setup'
    arms = abl_arms(comp)
    assert arms == c['arms'], 'arms derived from the components json differ from package_config arms'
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
    env.update(OBJECTNAV_V26_CODE_ROOT=str(CODE), OBJECTNAV_V26_EVAL_SELECTION=str(c['selection_file']), OBJECTNAV_V26_EVAL_SPLIT=c['split'],
               OBJECTNAV_V26_EVAL_ROOT=str(out), OBJECTNAV_V26_POINT_CONTROL=spec.get('point_control', 'none'), OBJECTNAV_V26_TASK_ADAPTER='',
               OBJECTNAV_V26_ADAPTER_REPORT=prov['adapter_report'], OBJECTNAV_V182_AGGREGATE_REPORT=prov['aggregate_report'],
               OBJECTNAV_V182B_BARE_ADAPTER='1', OBJECTNAV_V182B_EXPLORATORY='1', OBJECTNAV_V183_ACTIVE_CLASS_SAFE='0', OBJECTNAV_V183_MECHANISM_REPORT='',
               OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152='0', OBJECTNAV_V26_MAX_STEPS='500', OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE='defer_commit_until_translation',
               OBJECTNAV_V26_CUDA_VISIBLE_DEVICES=str(gpu), OBJECTNAV_V26_HABITAT_GPU_INDEX='0', NAV3R_CPL_ALLOW_NO_POINT_BASELINE_ABSTENTION='1',
               NAV3R_BARE_ARM=arm, NAV3R_BARE_ARM_SPEC=json.dumps(spec, sort_keys=True), NAV3R_BARE_WORKER=str(P / spec['worker_entry']), NAV3R_RECON_FIX=spec['recon_fix'],
               NAV3R_BARE_AUDIT_PATH=str(out / 'actual_execution_audit.jsonl'), OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='4',
               NAV3R_MEMORY_EVICT=spec['memory_evict'], NAV3R_PTV3_CONF_PERCENTILE=str(spec['ptv3_conf_percentile']), NAV3R_PTV3_OVERCAP=spec['ptv3_overcap'],
               NAV3R_NAVFIX_RUNNER=str(P / 'redo_runner_entry_v1.py'), NAV3R_NAVFIX_AUDIT_PATH=str(out / 'navfix_navmesh_audit.jsonl'),
               NAV3R_DEPTHSPIN_AUDIT_PATH=str(out / 'depthspin_depth_audit.jsonl'),
               NAV3R_CONFIRM_RULE=json.dumps(c['redo']['confirm_rule'], sort_keys=True), NAV3R_BFIX='a+b',
               NAV3R_COMPONENT_SHAS=json.dumps(c['component_maps'][arm], sort_keys=True),
               NAV3R_NAVFIX_REQUEST_ROOT=str(SHM / tag), PYTHONDONTWRITEBYTECODE='1')
    abl = spec['ablation']; ablc = json.loads((P / ABL_FILE).read_text())
    env.update(NAV3R_P1_CONTROL=abl['p1_control'], NAV3R_ABLATION_ARM=arm)
    if abl.get('update_schedule'):
        env['OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE'] = abl['update_schedule']
    if abl['p1_control'].startswith('wrong_scene'):
        assert sha(Path(ablc['ws_catalog'])) == ablc['ws_catalog_sha256'], 'wrong-scene catalog changed'
        env.update(NAV3R_WS_CATALOG=ablc['ws_catalog'], NAV3R_WS_CATALOG_SHA256=ablc['ws_catalog_sha256'])
    assert 'NAV3R_TEACHER_PATH' not in env and 'NAV3R_CAPTURE_ROOT' not in env and c['split'] == 'val'
    text = (CODE / 'scripts/run_objectnav_v26_eval_h100.sh').read_text()
    old = '--worker-script "$code/scripts/mtu3d_objectnav_worker.py"'; assert text.count(old) == 1
    text = text.replace(old, '--worker-script "$NAV3R_BARE_WORKER"')
    old2 = '  --video-fps 6 \\\n'; assert text.count(old2) == 1
    flags = spec['stop_flags']
    assert flags == [], 'e1p1 has no stop flags (E1 + P1)'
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
    assert c.get('scheduler') == Path(__file__).name, ('package_config written by another scheduler version', c.get('scheduler'))
    assert arm in c['arms'] and int(gpu) in ALLOWED_GPUS
    for k, h in c['code_sha256'].items():
        if '/' in k: assert sha(CODE / k) == h, k
        else: assert sha(P / k) == h, k
    verify_components(c)
    eps = episodes(); assert indices and len(indices) == len(set(indices)) and all(0 <= i < len(eps) for i in indices)
    out, env, text, prov, flags = config(arm, gpu, tag); out.mkdir(parents=True, exist_ok=False)
    command = ['bash', '-s', '--', 'nav3r_zplusm_mtu3d', prov['adapter_checkpoint'], str(gpu), ','.join(map(str, indices)), 'rollout']
    j = dict(arm=arm, spec=c['arms'][arm], gpu=gpu, indices=indices, started=time.time(), command=command, policy='nav3r_zplusm_mtu3d', stop_flags=flags, code_root=str(CODE),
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
            assert x['depth_near'] is not None and x['depth_near'] <= 0.0101 and x['depth_far'] >= 999.0, x
            assert x['frames'] > 0 and (x['min_pos_depth'] is None or x['min_pos_depth'] >= 0.0), x
        return n
    if f.name == 'navfix_navmesh_audit.jsonl':
        for l in f.open():
            if not l.endswith('\n'): continue
            x = json.loads(l); n += 1
            assert x['schema'] == 'nav3r-navfix-navmesh-audit/v1' and x['settings'] == c['navfix_navmesh_settings'], x
            e = exp[x['scene']]; assert x['sha'] == e['sha'] and x['n_vert'] == e['n_vert'], (x, e)
        return n
    want = dict(theta_q=spec['p1']['theta_q'], tau=spec['p1']['tau'], minpts=spec['p1']['minpts'], max_proposals=spec['p1']['max_proposals'],
                persist=spec['p1']['persist'], persist_radius_m=spec['p1']['persist_radius_m'], platt_a=spec['platt']['a'], platt_b=spec['platt']['b'],
                memory_policy=spec['memory_policy']['name'])
    for l in f.open():
        if not l.endswith('\n'): continue
        x = json.loads(l); n += 1
        assert x.get('arm') == arm and x.get('redo_components_sha256') == csha, ('audit row arm / components sha', arm, x.get('arm'), x.get('redo_components_sha256'))
        assert x['schema'] == 'nav3r-e1p1-point-proposal-nav-audit/v1' and x['arbitration_enabled'] is False and x['uses_goal_coordinates'] is False and x['uses_semantic_labels'] is False, x
        assert x['head_absent'] is True and x['rule_d_fired'] is False, x
        for k in ('task_adapter_absent', 'baseline_ground_exact_native', 'baseline_decision_exact_native', 'write_disabled_verified', 'frozen_versions_unchanged', 'no_gradient_graph'):
            assert x[k] is True, (k, x)
        assert x['final_decision_exact_native'] == x['final_ground_exact_native'] == (not x['p1_proposal_inserted']), x
        assert x['p1_constants'] == want and x['p1_theta_q'] == spec['p1']['theta_q'] and x['p1_backbone_state'] == spec['p1']['backbone_state'], x
    return n


def gpu_cards():
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free,memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    return [dict(zip(('gpu', 'free', 'used', 'total', 'util'), map(int, l.split(',')))) for l in raw.splitlines()]


def our_gpu_mib():
    """GPU memory of THIS package's and the MAIN closed-loop package's processes (shared accounting)."""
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
        if u == me and (str(P) in args_ or str(MAIN) in args_):
            out[uu[g]] += int(m)
    return out


def _alive(pid):
    try:
        os.kill(int(pid), 0); return True
    except (OSError, TypeError, ValueError):
        return False


def main_inflight_mib():
    """MAIN package shards in flight (no completion.json, launch pid alive), accounted at the MAIN package's job_mib (read-only)."""
    try:
        jm = dict(MAIN_JOB_MIB_DEFAULT, **{k: int(v) for k, v in main_cfg().get('job_mib', {}).items()})
    except Exception:
        jm = dict(MAIN_JOB_MIB_DEFAULT)
    acc = collections.Counter()
    for d in MAIN.glob('runs/*_chunk*'):
        if d.is_dir() and not (d / 'completion.json').exists():
            try:
                lj = json.loads((d / 'launch.json').read_text())
                if _alive(lj.get('pid')):
                    acc[int(lj['gpu'])] += int(jm.get(lj['arm'], max(jm.values())))
            except Exception:
                pass
    return acc


OOM_SIGNS = ('out of memory', 'OutOfMemoryError', 'cudaErrorMemoryAllocation', 'CUDA error: out of memory')


def _is_oom(run_dir):
    txt = ''
    for f in [run_dir / 'navigation.log'] + list(run_dir.glob('rollout/*.stderr.log')):
        try:
            txt += f.read_text(errors='replace')[-20000:]
        except FileNotFoundError:
            pass
    return any(s in txt for s in OOM_SIGNS)


def smoke(gpu, indices, arm):
    assert int(gpu) in ALLOWED_GPUS, 'habitat smoke only on GPUs 4/6/7'
    free = {x['gpu']: x['free'] for x in gpu_cards()}
    assert free[int(gpu)] >= SMOKE_MIN_FREE_MIB, (f'GPU {gpu} has {free[int(gpu)]} MiB free < {SMOKE_MIN_FREE_MIB}: not launching the smoke', free)
    lock = P / 'smoke.lock'
    fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(fd, str(os.getpid()).encode())
        return shard(arm, gpu, f'smoke_{arm}_g{gpu}_{int(time.time())}', indices)
    finally:
        os.close(fd); lock.unlink()


def schedule(arms):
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
    eps = episodes(); done = complete(); ix = panel_indices(); random.Random(ORDER_SEED).shuffle(ix)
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
    for a in arms:  # arm-major: the arms run in the given (priority) order
        for k, ch in enumerate(chunks):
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
        except Exception as e:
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
            main_acc = main_inflight_mib()
            for g, m in main_acc.items():
                acc[g] += m
            state['main_inflight_mib'] = {str(k): v for k, v in main_acc.items()}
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
    p.add_argument('--gpu', type=int); p.add_argument('--tag'); p.add_argument('--arm', default='e1p1'); p.add_argument('--arms', default=','.join(ARMS)); p.add_argument('--indices')
    p.add_argument('--components'); p.add_argument('--caps', default='10,0,10,10'); p.add_argument('--replace', action='store_true'); p.add_argument('--pattern', default='runs/*_chunk*')
    a = p.parse_args()
    if a.mode == 'setup': setup(a.components, a.caps, a.replace); sys.exit(0)
    if a.mode == 'audit': print('audit rows ok', audit_ok(a.pattern)); sys.exit(0)
    if a.mode == 'smoke': sys.exit(smoke(a.gpu, [int(i) for i in a.indices.split(',')], a.arm))
    sys.exit(schedule(a.arms.split(',')) if a.mode == 'schedule' else shard(a.arm, a.gpu, a.tag, [int(i) for i in a.indices.split(',')]))
