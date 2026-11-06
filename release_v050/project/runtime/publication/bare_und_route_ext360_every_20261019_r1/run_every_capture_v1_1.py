"""EVERY re-capture scheduler v1.1 (2026-10-19): = run_every_capture_v1.py (sha e94e06e5...) + the patches of
build/build_every_pkg_v1_1.py (validate_every_v1_1: MTU3D natives are diagnostics; own config / status / lock / post-record names;
CPU-only repair).  Everything else unchanged.
--- v1 docstring ---
EVERY re-capture scheduler (2026-10-19, bare_und_route_ext360_every_20261019_r1; prereg und_abl_prereg_20261019 s.2/3 EVERY):
copy of bare_und_route_ext360_20261011_r1/run_und_capture_v1_2.py (sha 5f99c6a4...) with the string patches listed in
build/build_manifest_every_v1.json: ZPlusM schedule every_observation (= nav ablation abl_everyobs); same 359+1 EXT360
identities, same chunks of 4, same unchanged runner / worker entries (byte copies); NO label / GT step (the original labels,
GT clouds and supports are reused); post = validate_every_v1 (route identical to the original capture: actions, decision steps,
manifest frame keys; head-cache natives within tolerance; inflow / tx consistent), extraction of the RAW-arm attempt frames
(key re-verified) into bare_und_ext360_rawframes_20261019_r1/frames_every_r1, then deletion of the transient observed_frames/ and
semantic_support/ of the run (deletion manifest); habitat GPUs 4/6/7 only, >= 14 GiB free checked at every launch.
--- original docstring ---
EXT360 COPY (2026-10-11, bare_und_route_ext360_20261011_r1): byte copy of the 2026-10-07 UND route package's run_und_capture_v1_2.py with the
string patches listed in build/build_manifest_route.json (selection file SEL_NAME instead of selection180.json, SHM root, other_window_s 1800).
--- original docstring ---
UND route scheduler v1.2 (2026-10-07, build-und) = run_und_capture_v1_1.py (sha 4f09f4c5...) with:
  * label step = label_v3_2.py (depth-buffer-quantisation-aware render / record depth check; nothing else changed);
    GT step = gt_cloud_v2_1.py unchanged (single mode has no render / record depth comparison), reading the v3.2 labels;
  * post outputs go to a FRESH sub-directory name (semantic_evaluation_v3_2[_rN], gt_clouds_v2_1[_rN]) so that partial
    outputs of an earlier attempt are never overwritten; the names used are recorded;
  * `post --run RUN --gpu G` (re)runs label + GT + validation (+ cleanup after validation, runs/ only) on an existing run
    whose navigation completed, writing completion_post_v1_2_<ts>.json (completion.json of the earlier attempt untouched);
    `repair --gpu G` does this sequentially for every run under runs/ whose navigation completed but whose post is not
    validated (>= 14 GiB free on G checked before each run);
  * dispatch unchanged: an episode with a complete record (any version) is never re-navigated; v1_1-validated runs
    are final; validation accepts label schema v3.1 (1 mm rule) or v3.2 (tolerance rule);
  * config package_config_v1_2.json (pins label_v3_2, gt_cloud_v2_1, label_v3_1 + package_config_v1_1.json which
    gt_cloud_v2_1 reads, and the v1 package_config.json the unchanged runner / worker entries read).
--- run_und_capture_v1_1.py docstring ---
UND route scheduler v1.1 (2026-10-07, build-und) = run_und_capture_v1.py (sha 17fd845c...) pointed at the fixed
post-steps: label_v3_1.py (rgb mandatory next to semantic + semantic non-empty guard) and gt_cloud_v2_1.py (semantic
textures loaded via the rgb sensor + hard semantic checks, reads the label v3.1 results); its own config
package_config_v1_1.json (the v1 package_config.json, which the unchanged v1 runner / worker entries read, is pinned
by sha and its arm spec must equal this config's); validation checks the new GT fields.  Navigation unchanged.
--- run_und_capture_v1.py docstring ---
UND route scheduler (2026-10-07, build-und; reports/redo_20261007/recipes/recipe_und.md R1-R3, PLAN_REDO_ZH.md s.4).
= run_redo_capture_v1.py (bare_redo_train_capture_20261007_r1, sha b705237f...) adapted for the single-run understanding
route on the SAME 180 val identities as E7 (val-36 + E7X-144, selection180.json, manifest order, chunks of 4, no shuffle):
  * navigation: bare-driven write-disabled nav3r_zplusm_mtu3d (trajectory == bare MTU3D asserted per decision), fixed
    protocol (depthspin + navmesh re-bake + BFIX a+b + C0), runner = und_runner_entry_v1.py (v2 long-history row per
    natural decision), worker = und_capture_worker_entry_v1.py (inflow + transaction sidecars + head caches + E7 exports);
    split=val, TEACH off (NAV3R_TEACHER_PATH is never set), no --capture-training-root;
  * per shard, after navigation, on the same GPU: label_v3.py (semantic GT, slot states) then gt_cloud_v2.py (GT clouds,
    slot states); CPU validation; then (formal runs only, config und.delete_observed_frames_after_label) observed_frames/
    is deleted (the manifest with pose + sha256 of every frame stays) and the semantic_support files of non-slot
    decisions are pruned (sha manifest kept);
  * scheduling = run_redo_capture_v1 (budget against the other users' recent peak, OOM re-queue of missing indices only).
Modes: setup --arms-json A [--caps c4,c5,c6,c7] | plan | smoke --arm A --gpu G --indices i[,j] [--kind smoke64|formal]
       | schedule --arms A | shard (internal) | post --run RUN --gpu G (re-run label/GT/validate on one run) | audit."""
import argparse, collections, hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

P = Path(__file__).resolve().parent; R = P.parents[1]
E5X_CFG = R / 'publication/bare_e5x_panel66_20260919_r1/package_config.json'
CODE = R / 'staging/memory_fix_20260921/code'
V2 = R / 'publication/physbench_understanding_long_history_v2_20260915_r1'
E7X_CFG = R / 'publication/bare_e7x_understanding144_20260929_r1/package_config.json'
SEM_ROOT = V2 / 'assets/evaluation_scene_root'
SEM_CONFIG = SEM_ROOT / 'hm3d_annotated_val_basis.scene_dataset_config.json'
NAV_SCENE_ROOT = R / 'habitat/data/scene_datasets/hm3d/val'
DRIVER_PY = R / 'physbench_envs/envs/physbench-objectnav-habitat39/bin/python'
NAVFIX = {"agent_height": 1.41, "agent_radius": 0.17, "agent_max_climb": 0.1, "cell_height": 0.05}
CHUNK = 4
SHM = Path('/dev/shm/nav3r_und_every_ext360_20261019')
SEL_NAME = 'selection_smoke_old.json' if os.environ.get('NAV3R_EXT360_SMOKE_SELECTION') == '1' else 'selection360.json'  # EXT360: selection file of this package (smoke name only for the old-identity engineering smoke setup)
PKG_FILES = ('und_runner_entry_v1.py', 'und_capture_worker_entry_v1.py', 'und_support.py', 'writeoff_control.py', 'validate_every_v1.py', 'validate_every_v1_1.py',
             SEL_NAME, 'expected_fp_val36.json', 'package_config.json')
CONFIG_NAME = 'package_config_every_v1_1.json'
UPDATE_SCHEDULE = 'every_observation'  # EVERY: nav ablation abl_everyobs (ablation_arms.json update_schedule)
MIN_LAUNCH_FREE_MIB = 14336  # EVERY: >= 14 GiB free on the GPU at every launch
POST_MIN_FREE_MIB = 14336
CODE_FILES = ('scripts/mtu3d_objectnav_worker.py', 'scripts/run_mtu3d_objectnav_ab.py', 'scripts/run_objectnav_v26_eval_h100.sh',
              'nav3r/integration/mtu3d_ptv3_bare_frame_v182b.py', 'nav3r/integration/mtu3d_ptv3_layer34_quality_gate_v182.py',
              'nav3r/integration/objectnav_shared_counterfactual_v152.py', 'nav3r/navigation/mtu3d_objectnav.py',
              'third_party/MTU3D/hm3d-online/data_utils.py', 'third_party/MTU3D/hm3d-online/merge_utils.py')
V2_PINS = ('source/long_history_support.py', 'overlay/paired_support.py', 'source/evaluate_long_history.py', 'source/prepare_and_probe_semantics.py')
AUDIT_INVARIANTS = ('task_adapter_absent', 'baseline_ground_exact_native', 'baseline_decision_exact_native', 'write_disabled_verified',
                    'final_decision_exact_native', 'final_ground_exact_native', 'frozen_versions_unchanged', 'no_gradient_graph')
EXEC_OLD = 'exec "$driver" "$code/scripts/run_mtu3d_objectnav_ab.py" \\\n'
EXEC_NEW = 'exec "$driver" "$NAV3R_NAVFIX_RUNNER" \\\n'
ENV_STRIP = ('OBJECTNAV_', 'NAV3R_MATCHED_', 'NAV3R_CPL_', 'NAV3R_BARE_', 'NAV3R_UNDERSTANDING_', 'NAV3R_LONG_HISTORY_', 'NAV3R_ACTIVE_SEMANTIC_',
             'NAV3R_NO_TASK_', 'NAV3R_NAVFIX_', 'NAV3R_DEPTHSPIN_', 'NAV3R_CONFIRM_', 'NAV3R_BFIX', 'NAV3R_TEACHER_', 'NAV3R_CAPTURE_',
             'NAV3R_COMPONENT_', 'NAV3R_UND_', 'NAV3R_E7_')


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def save(p, j):
    t = p.with_suffix(p.suffix + '.tmp'); t.write_text(json.dumps(j, indent=2)); os.replace(t, p)


def cfg():
    return json.loads((P / CONFIG_NAME).read_text())


def setup(arms_spec, caps):
    e5 = json.loads(E5X_CFG.read_text())
    e7x = json.loads(E7X_CFG.read_text())
    files = {k: sha(CODE / k) for k in CODE_FILES}
    for f in PKG_FILES + (Path(__file__).name,):
        files[f] = sha(P / f)
    v2 = {rel: sha(V2 / rel) for rel in V2_PINS}
    for rel, h in v2.items():  # the SAME v2 module versions as E7X (labeler, slot rule, row writer)
        assert e7x['v2_module_sha256'][rel] == h, ('v2 module differs from the E7X pin', rel)
    v1 = json.loads((P / 'package_config.json').read_text())
    assert arms_spec == v1['arms'], 'the v1 worker entry asserts its arm spec against package_config.json'
    for a_, s in arms_spec.items():
        assert (P / s['worker_entry']).is_file(), s['worker_entry']
        assert s['policy'] == 'nav3r_zplusm_mtu3d' and s['write_disabled'] and s['und_exports'] and s['point_control'] == 'none', s
    sel = json.loads((P / SEL_NAME).read_text())
    c4, c5, c6, c7 = [int(x) for x in caps.split(',')]
    assert c5 == 0, 'GPU 5 SIGABRTs habitat: no capture job on GPU 5'
    for a_, s in arms_spec.items():
        assert s.get('update_schedule') == UPDATE_SCHEDULE, s
    j = dict(schema='nav3r-und-route-every-package-config/v1', created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), runtime_root=str(R), code_root=str(CODE),
             provenance=e5['provenance'], point_pipeline_note='v182b seed-777 provenance is used only to instantiate the point pipeline; its layer3->4 write is disabled (WriteControl), so the point branch output equals the frozen baseline (no F3 head, no P1 on this route)',
             stop_flags=[], selection_file=str(P / SEL_NAME), selection_canonical_sha256=sel['selection_sha256'], split='val', navfix_navmesh_settings=NAVFIX,
             navfix_expected_fp=json.loads((P / 'expected_fp_val36.json').read_text()),
             arms=arms_spec, allowed_gpus=[4, 5, 6, 7], max_point_jobs_per_gpu={'4': c4, '5': c5, '6': c6, '7': c7}, min_free_mib=8192, job_mib={a_: 12500 for a_ in arms_spec},
             margin_mib=2560, other_window_s=1800, other_floor_mib={'4': 0, '5': 0, '6': 0, '7': 0}, max_retries=3,
             depthspin=dict(depth_clip_planes='habitat_sim_default', mapper_depth='>5m -> 5.0', per_decision_spin=12),
             redo=dict(confirm_rule={'name': 'C0'}, bfix='a+b', teacher=None, head_cache='qfeat fp16 + logits + query_locs + mask', inflow=True,
                       inflow_transactions='inflowtx sidecar: snapshot / rollback log + rolled-back merge inputs; inflow = committed merges only'),
             und=dict(v2_root=str(V2), semantic_scene_root=str(SEM_ROOT), semantic_scene_config=str(SEM_CONFIG), semantic_scene_config_sha256=sha(SEM_CONFIG),
                      nav_scene_root=str(NAV_SCENE_ROOT), habitat_python=str(DRIVER_PY), observed_pixels=231, min_support=50,
                      label_out='semantic_evaluation_v3_2', gt_out='gt_clouds_v2_1', gt_range_m=[0.03, 12.0], gt_stride=4, gt_dtg_tol_m=1e-3, gt_pos_tol_m=1e-4,
                      gt_sim_mode='single', delete_observed_frames_after_label=True, prune_nonslot_support=True, chunk=CHUNK, order='manifest (' + SEL_NAME + ' order), no shuffle'),
             v2_root=str(V2), v2_module_sha256=v2, code_sha256=files)
    save(P / CONFIG_NAME, j)
    print(json.dumps({k: v for k, v in j.items() if k not in ('code_sha256', 'navfix_expected_fp', 'provenance')}, indent=1)[:5000])


def episodes():
    return json.loads(Path(cfg()['selection_file']).read_text())['episodes']


def chunks():
    n = len(episodes()); ix = list(range(n))
    return [ix[i:i + CHUNK] for i in range(0, n, CHUNK)]


def verify_pins(c):
    for k, h in c['code_sha256'].items():
        assert sha((CODE / k) if '/' in k else (P / k)) == h, ('pinned file drifted', k)
    for rel, h in c['v2_module_sha256'].items():
        assert sha(V2 / rel) == h, ('pinned v2 module drifted', rel)
    assert sha(SEM_CONFIG) == c['und']['semantic_scene_config_sha256']


def config(arm, gpu, tag, kind, root):
    c = cfg(); spec = c['arms'][arm]; prov = c['provenance']; out = root / tag
    assert spec.get('update_schedule') == UPDATE_SCHEDULE, spec
    assert kind in ('formal', 'smoke64'), kind
    env = {k: v for k, v in os.environ.items() if not k.startswith(ENV_STRIP)}
    env.update(OBJECTNAV_V26_CODE_ROOT=str(CODE), OBJECTNAV_V26_EVAL_SELECTION=str(c['selection_file']), OBJECTNAV_V26_EVAL_SPLIT=c['split'],
               OBJECTNAV_V26_EVAL_ROOT=str(out), OBJECTNAV_V26_POINT_CONTROL=spec.get('point_control', 'none'), OBJECTNAV_V26_TASK_ADAPTER='',
               OBJECTNAV_V26_ADAPTER_REPORT=prov['adapter_report'], OBJECTNAV_V182_AGGREGATE_REPORT=prov['aggregate_report'],
               OBJECTNAV_V182B_BARE_ADAPTER='1', OBJECTNAV_V182B_EXPLORATORY='1', OBJECTNAV_V183_ACTIVE_CLASS_SAFE='0', OBJECTNAV_V183_MECHANISM_REPORT='',
               OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152='0', OBJECTNAV_V26_MAX_STEPS='64' if kind == 'smoke64' else '500',
               OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE=UPDATE_SCHEDULE,
               OBJECTNAV_V26_CUDA_VISIBLE_DEVICES=str(gpu), OBJECTNAV_V26_HABITAT_GPU_INDEX='0', NAV3R_CPL_ALLOW_NO_POINT_BASELINE_ABSTENTION='1',
               NAV3R_BARE_ARM=arm, NAV3R_BARE_ARM_SPEC=json.dumps(spec, sort_keys=True), NAV3R_BARE_WORKER=str(P / spec['worker_entry']), NAV3R_RECON_FIX=spec.get('recon_fix', 'none'),
               NAV3R_BARE_AUDIT_PATH=str(out / 'actual_execution_audit.jsonl'), OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='4',
               NAV3R_MEMORY_EVICT=spec['memory_evict'], NAV3R_PTV3_CONF_PERCENTILE=str(spec['ptv3_conf_percentile']), NAV3R_PTV3_OVERCAP=spec['ptv3_overcap'],
               NAV3R_NAVFIX_RUNNER=str(P / 'und_runner_entry_v1.py'), NAV3R_NAVFIX_AUDIT_PATH=str(out / 'navfix_navmesh_audit.jsonl'),
               NAV3R_DEPTHSPIN_AUDIT_PATH=str(out / 'depthspin_depth_audit.jsonl'),
               NAV3R_CONFIRM_RULE=json.dumps(c['redo']['confirm_rule']), NAV3R_BFIX=c['redo']['bfix'],
               NAV3R_CAPTURE_ROOT=str(out / 'clouds'), NAV3R_COMPONENT_SHAS=json.dumps({k: v for k, v in c['code_sha256'].items()}, sort_keys=True),
               NAV3R_NAVFIX_REQUEST_ROOT=str(SHM / tag),
               NAV3R_UNDERSTANDING_OUTPUT=str(out), NAV3R_UND_AUDIT_PATH=str(out / 'und_audit.jsonl'),
               NAV3R_LONG_HISTORY_RUN_KIND='smoke' if kind == 'smoke64' else 'formal', PYTHONDONTWRITEBYTECODE='1')
    assert 'NAV3R_TEACHER_PATH' not in env
    text = (CODE / 'scripts/run_objectnav_v26_eval_h100.sh').read_text()
    old = '--worker-script "$code/scripts/mtu3d_objectnav_worker.py"'; assert text.count(old) == 1
    text = text.replace(old, '--worker-script "$NAV3R_BARE_WORKER"')
    old2 = '  --video-fps 6 \\\n'; assert text.count(old2) == 1
    flags = spec['stop_flags'] if 'stop_flags' in spec else c['stop_flags']
    text = text.replace(old2, '  --video-fps 6 ' + ' '.join(flags) + ' \\\n')
    assert text.count(EXEC_OLD) == 1; text = text.replace(EXEC_OLD, EXEC_NEW)
    assert '--capture-training-root' not in text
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


def run_post_step(script, out, gpu, extra, log_name):
    c = cfg()
    env = {k: v for k, v in os.environ.items() if not k.startswith(ENV_STRIP)}
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), MAGNUM_LOG='quiet', HABITAT_SIM_LOG='quiet', PYTHONDONTWRITEBYTECODE='1',
               OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='4')
    cmd = [c['und']['habitat_python'], str(P / script), str(out)] + list(extra)
    with (out / f'{log_name}.{int(time.time())}').open('x') as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        return proc.wait()


def fresh_name(out, base):
    """first non-existing sub-directory name among base, base_r2, base_r3, ... (never reuse a partial output)."""
    if not (out / base).exists():
        return base
    k = 2
    while (out / f'{base}_r{k}').exists():
        k += 1
    return f'{base}_r{k}'


def post(out, gpu, kind, indices, *, cleanup_allowed=True):
    """EVERY: NO label / GT step (original ones reused).  CPU validation (validate_run without the post checks + validate_every_v1
    against the original capture) -> every_validation_<ts>.json -> (validated, any kind) deletion of the transient observed_frames/
    and semantic_support/ (deletion manifest).  cleanup_allowed is ignored: smoke runs are cleaned too (storage)."""
    j = dict(post_version='every_v1')
    try:
        j['validation'] = validate_run(out, indices, kind=kind, require_post=False)
        sys.path.insert(0, str(P)); import validate_every_v1_1 as VE  # v1.1: natives are diagnostics
        j['every'] = VE.validate_every(out, [episodes()[i]['identity_sha256'] for i in indices], kind=kind)
        j['validated'] = bool(j['every']['validated'])
    except Exception as e:  # noqa: BLE001 - recorded; the scheduler stops launching on a failed shard
        j['validated'] = False; j['validation_error'] = repr(e)[:2000]
    vp = out / f'every_validation_v1_1_{int(time.time())}.json'; assert not vp.exists()  # newest file wins in the read-out; never overwritten
    vp.write_text(json.dumps(dict(validated=j['validated'], validation=j.get('validation'), every=j.get('every'),
                                  error=j.get('validation_error'), t=time.time()), indent=1, default=str))
    if j['validated']:
        # RAW frames (second source): the original run's commit-attempt frames from this re-capture's observed frames, key re-verified,
        # extracted BEFORE the transient frames are deleted (bare_und_ext360_rawframes_20261019_r1/extract_every_frames_v1.py)
        try:
            xp = P.parent / 'bare_und_ext360_rawframes_20261019_r1'; sys.path.insert(0, str(xp)); import extract_every_frames_v1 as XF
            done = [k for k, v in j['every']['per_episode'].items() if v.get('validated')]
            formal = out.parent == P / 'runs'  # formal runs: only episodes the standalone render (frames_r1) did not verify
            j['rawframes_extract'] = XF.extract_run(out, done, XF.OUT if formal else XF.H / 'smoke_frames_every_r1', skip_if_validated_in=(XF.H / 'frames_r1') if formal else None)
        except Exception as e:  # noqa: BLE001 - recorded; never blocks the EVERY run
            j['rawframes_extract'] = repr(e)[:2000]
        j['cleanup'] = cleanup(out)
    return j


def slot_keys(out):
    """(identity, decision_index) of the slot states of complete episodes, by the v2 rule (pinned select_rows)."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(P))
    import und_support
    import label_v3_2 as label_v3
    _, lhs, _ = label_v3.v2_modules()
    _, rows = label_v3.load_rows(out)
    sel, kept, _ = label_v3.slot_rows(rows, label_v3.complete_records(out), lhs.select_rows)
    return {(r['pair']['episode_identity_sha256'], int(r['pair']['decision_index'])) for r in sel}, rows, und_support


def cleanup(out):
    """EVERY storage rule: after the validated every check delete observed_frames/ (manifest with key + pose + sha kept) and ALL
    semantic_support files (the original capture's supports are used; their sha stays in the paired rows) - transient files
    this package wrote; deletion manifest semantic_support_deleted.json."""
    pruned = []
    sd = out / 'semantic_support'
    for p in (sorted(sd.glob('*.npz')) if sd.exists() else []):
        assert p.parent == out / 'semantic_support', p
        pruned.append(dict(path=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest(), bytes=p.stat().st_size))
        p.unlink()
    (out / f'semantic_support_deleted_v1_1_{int(time.time())}.json').write_text(json.dumps(dict(rule='EVERY: all supports deleted after the validated every check (original supports reused)', files=pruned), indent=1))
    fr = out / 'observed_frames'
    n_files = sum(1 for _ in fr.rglob('*.npz')) if fr.exists() else 0
    n_bytes = sum(f.stat().st_size for f in fr.rglob('*.npz')) if fr.exists() else 0
    if fr.exists():
        assert fr.resolve().parent == out.resolve() and fr.name == 'observed_frames'
        shutil.rmtree(fr)
    return dict(observed_frames_deleted=n_files, observed_frames_bytes=n_bytes, support_pruned=len(pruned), support_pruned_bytes=sum(x['bytes'] for x in pruned))


def shard(arm, gpu, tag, indices, kind='formal', root=None):
    c = cfg(); verify_pins(c)
    root = root or (P / 'runs')
    eps = episodes(); assert indices and len(indices) == len(set(indices)) and all(0 <= i < len(eps) for i in indices)
    out, env, text, prov, flags = config(arm, gpu, tag, kind, root); out.mkdir(parents=True, exist_ok=False)
    policy = c['arms'][arm]['policy']
    command = ['bash', '-s', '--', policy, prov['adapter_checkpoint'], str(gpu), ','.join(map(str, indices)), 'rollout']
    j = dict(arm=arm, spec=c['arms'][arm], gpu=gpu, indices=indices, kind=kind, started=time.time(), command=command, policy=policy, stop_flags=flags,
             code_root=str(CODE), navfix=c['navfix_navmesh_settings'], depthspin=c['depthspin'], redo=c['redo'], und=c['und'], scheduler=Path(__file__).name)
    save(out / 'launch.json', j)
    with (out / 'navigation.log').open('x') as log:
        proc = subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT)
        j['pid'] = proc.pid; save(out / 'launch.json', j); proc.communicate(text.encode())
    shutil.rmtree(SHM / tag, ignore_errors=True)
    done = complete(out, arm)[arm]
    j.update(exit_code=proc.returncode, navigation_finished=time.time(), missing_indices=[i for i in indices if eps[i]['identity_sha256'] not in done])
    save(out / 'completion.json', j)
    if done:  # label / GT / validate the complete episodes even when an OOM left some indices missing (re-queued elsewhere)
        j.update(post(out, gpu, kind, [i for i in indices if eps[i]['identity_sha256'] in done], cleanup_allowed=(root == P / 'runs')))
    else:
        j['validated'] = False
    j['finished'] = time.time()
    save(out / 'completion.json', j)
    return int(proc.returncode != 0 or bool(j['missing_indices']) or not j.get('validated'))


_AUDIT_CACHE = {}


def audit_ok():
    c = cfg(); n = 0; exp = c['navfix_expected_fp']
    for f in [x for pat in ('navfix_navmesh_audit.jsonl', 'actual_execution_audit.jsonl', 'depthspin_depth_audit.jsonl', 'und_audit.jsonl') for x in P.glob('runs/*/' + pat)]:
        st = f.stat().st_size; ent = _AUDIT_CACHE.get(f)
        if ent is not None and ent[0] == st:
            n += ent[1]; continue
        k = _audit_file(f, c, exp); _AUDIT_CACHE[f] = (st, k); n += k
    return n


def _audit_file(f, c, exp):
    n = 0
    for l in f.open():
        if not l.endswith('\n'): continue
        x = json.loads(l); n += 1
        if f.name == 'depthspin_depth_audit.jsonl':
            assert x['schema'] == 'nav3r-depthspin-depth-audit/v1', x
            assert x['depth_near'] is not None and x['depth_near'] <= 0.0101 and x['depth_far'] >= 999.0, x
            assert x['frames'] > 0 and (x['min_pos_depth'] is None or x['min_pos_depth'] >= 0.0), x
        elif f.name == 'navfix_navmesh_audit.jsonl':
            assert x['schema'] == 'nav3r-navfix-navmesh-audit/v1' and x['settings'] == c['navfix_navmesh_settings'], x
            e = exp[x['scene']]; assert x['sha'] == e['sha'] and x['n_vert'] == e['n_vert'], (x, e)
        elif f.name == 'und_audit.jsonl':
            assert x['schema'] == 'nav3r-und-route-audit/v1' and x['executed_equals_raw_bare_logits'] is True, x
            assert x['pair_decision_index'] == x['decision_index'] and x['gt_loaded'] is False and x['goal_coordinates_used'] is False, x
        else:
            assert x['schema'] == 'nav3r-global-cloud-capture-audit/v1', x
            for k in AUDIT_INVARIANTS:
                assert x[k] is True, (k, x)
            assert x['arbitration_enabled'] is False and x['f3_applied'] is False and x.get('head_cache_path') and x['v132_anywhere'] is False, x
    return n


def _jsonl(p):
    return [json.loads(l) for l in Path(p).open() if l.endswith('\n') and l.strip()] if Path(p).exists() else []


def validate_run(run, indices, *, kind='formal', require_post=True, label_out=None, gt_out=None):
    """CPU checks of one run (complete episodes of `indices`).  Never outcome-based."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(P))
    import und_support
    c = cfg(); eps = episodes(); budget = 64 if kind == 'smoke64' else 500
    expected = {eps[i]['identity_sha256'] for i in indices}
    recs = {}
    for f in sorted((run / 'rollout').glob('records_*.jsonl')):
        for x in _jsonl(f):
            if x.get('status') == 'complete' and x['identity_sha256'] in expected:
                assert x['identity_sha256'] not in recs, 'duplicate complete record'
                recs[x['identity_sha256']] = x
    assert set(recs) == expected, ('missing complete records', sorted(i[:12] for i in expected - set(recs)))
    assert not (run / 'teacher_labels.jsonl').exists() and not list(run.rglob('teacher_labels*.jsonl')), 'teacher labels must not exist on the val route'
    for name in ('navfix_navmesh_audit.jsonl', 'actual_execution_audit.jsonl', 'depthspin_depth_audit.jsonl', 'und_audit.jsonl'):
        assert (run / name).exists() and _audit_file(run / name, c, c['navfix_expected_fp']) > 0, ('audit file missing / empty', name)
    audit = _jsonl(run / 'actual_execution_audit.jsonl'); uaud = _jsonl(run / 'und_audit.jsonl')
    rows = _jsonl(run / 'rollout/paired_evaluation.jsonl')
    stats = collections.Counter()
    for k, r in recs.items():
        assert r['policy'] == 'nav3r_zplusm_mtu3d' and r['maximum_episode_steps'] == budget and r['initial_scan_steps'] == 12, k
        assert r['stop_called'] or r['steps'] == budget, k
        assert [float(v) for v in r['depth_range_m']] == [0.01, 1000.0], r['depth_range_m']
        pr = r['nav3r_protocol']
        assert pr['per_decision_spin'] is True and pr['confirm_rule'] == {'name': 'C0'} and pr['bfix'] == 'a+b', pr
        assert r['zplusm_navigation_update_schedule'] == UPDATE_SCHEDULE and r['candidate_local_control_mode'] == 'none'
        assert not r['official_goal_coordinates_passed_to_policy'] and not r['simulator_semantic_sensor_enabled']
        n = r['decision_count']
        a = [x for x in audit if x['identity_sha256'] == k]; ua = [x for x in uaud if x['identity_sha256'] == k]
        rr = sorted((x for x in rows if x['pair']['episode_identity_sha256'] == k), key=lambda x: x['pair']['decision_index'])
        assert len(a) == n and len(ua) == n and len(rr) == n, (k[:12], len(a), len(ua), len(rr), n)
        assert [x['pair']['decision_index'] for x in rr] == list(range(n)), k
        last = 0
        man = und_support.read_manifest(run / 'observed_frames_manifest' / f'{k}.jsonl')
        for d, x in zip(r['decision_trace'], rr):
            pair, sup, lh = x['pair'], x['support'], x['long_history']
            assert pair['executed_equals_raw_bare_logits'] is True and pair['same_state'] and not pair['teacher_used_by_model']
            assert pair['candidate_snapshot_sha256'] == d['details']['understanding_pair']['candidate_snapshot_sha256']
            assert lh['initial_scan_actions'] == 12 and lh['action_count'] == int(d['step']) and lh['action_count'] < budget, (lh, d['step'])
            assert lh['additional_actions'] == 0 and not lh['uses_future_observations'] and lh['scope'] == ('smoke' if kind == 'smoke64' else 'formal')
            assert last <= sup['observed_frame_count'] <= len(man); last = sup['observed_frame_count']
            assert sha(pair['cache_path']) == pair['cache_sha256']
            if Path(sup['support_path']).exists():
                assert sha(sup['support_path']) == sup['support_sha256']
            if pair['inflow_path'] is not None:
                assert sha(pair['inflow_path']) == pair['inflow_sha256'] and sha(pair['inflow_tx_path']) == pair['inflow_tx_sha256']
                t = und_support.check_tx_against_inflow(pair['inflow_path'], pair['inflow_tx_path'])
                stats['inflow_files'] += 1; stats['rolled_back_merges'] += t['rolled_back_merges']
            stats['decisions'] += 1
        stats['episodes'] += 1; stats['frames'] += len(man)
    if require_post:
        u = dict(c['und'], label_out=label_out or c['und']['label_out'], gt_out=gt_out or c['und']['gt_out'])
        lab = json.loads((run / u['label_out'] / 'evaluation_complete.json').read_text())
        assert lab['status'] == ('complete_snapshot') and lab['source_rows_sha256'] == sha(run / 'rollout/paired_evaluation.jsonl'), lab.get('status')
        dfrac = lab['min_depth_fraction_within_tol'] if lab['schema'] == 'nav3r-und-semantic-gt-complete/v3.2' else lab['min_depth_fraction_within_1mm']
        assert lab['schema'] in ('nav3r-und-semantic-gt-complete/v3.1', 'nav3r-und-semantic-gt-complete/v3.2') and (dfrac is None or dfrac >= 0.999), (lab['schema'], dfrac)
        labelled = {(f.split('_')[0], int(f.split('_')[1].split('.')[0])) for f in lab['results']}
        gidx = _jsonl(run / u['gt_out'] / 'index.jsonl')
        assert {g['identity'] for g in gidx} >= set(recs), 'GT clouds missing for an episode'
        gt_states = {(g['identity'], w['decision_index']) for g in gidx for w in g['written']}
        assert labelled == gt_states, ('label states != GT cloud states', len(labelled), len(gt_states))
        for g in gidx:
            assert g['schema'] == 'nav3r-und-gt-cloud/v2.1' and g['checks']['semantic_nonzero_fraction'] >= 0.05 and g['checks']['semantic_scene_objects'] > 0, g['identity'][:12]
            for w in g['written']:
                lres = json.loads((run / u['label_out'] / f"{g['identity']}_{w['decision_index']:04d}.json").read_text())
                assert lres['schema'] in ('nav3r-und-semantic-gt/v3.1', 'nav3r-und-semantic-gt/v3.2') and lres['semantic_nonzero_fraction_so_far'] >= 0.05
                assert w['distinct_ids'] >= 2 and w['label_observed_target'] == lres['observed_target'], (g['identity'][:12], w)
                if w['label_observed_target']:
                    assert w['target_points'] > 0 or w['observed_without_target_points_exemption'], (g['identity'][:12], w)
                    stats['observed_slot_states'] += 1; stats['observed_with_target_points'] += int(w['target_points'] > 0)
        stats['slot_states'] = len(labelled)
    return dict(stats)


def gpu_cards():
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free,memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    return [dict(zip(('gpu', 'free', 'used', 'total', 'util'), map(int, l.split(',')))) for l in raw.splitlines()]


def our_gpu_mib():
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
        if u == me and str(P) in args_:  # only THIS package's processes are "ours"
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
    """= run_redo_capture_v1.schedule (budget vs. the other users' recent peak, OOM re-queue of missing indices only),
    manifest-order chunks (no shuffle).  A shard whose label / GT / validation fails is fatal (stop launching)."""
    c = cfg()
    assert not (P / 'scheduler.lock').exists(), 'the v1 scheduler is still running (scheduler.lock): wait until it has exited'
    with (P / 'scheduler_v1_1.lock').open('x') as f:
        f.write(str(os.getpid()))
    eps = episodes(); done = complete(); chs = chunks()
    target = {a: min(len(eps), int(c['arms'][a].get('limit') or len(eps))) for a in arms}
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
    for k, ch in enumerate(chs):
        for a in arms:
            if k * CHUNK >= target[a]:
                continue
            miss = [i for i in ch if eps[i]['identity_sha256'] not in done[a] and (a, i) not in inflight_ids]
            if miss:
                pending.append((a, miss))
    if (P / 'STOP_REQUEST').exists():
        pending = []
    state = dict(status='running', scheduler=Path(__file__).name, pid=os.getpid(), started=time.time(), arms=arms, panel_size=len(eps), panel_target=target,
                 jobs=[], pending=len(pending), gpu_samples=[], other_hist={}, retries={}, oom_requeued=0)
    old = P / 'scheduler_status_v1_1.json' if (P / 'scheduler_status_v1_1.json').exists() else P / 'scheduler_status.json'  # v1 file read only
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
                rd = P / 'runs' / j['tag']; miss = []; cj = {}
                try:
                    cj = json.loads((rd / 'completion.json').read_text()); miss = cj.get('missing_indices') or []
                except Exception:
                    miss = list(j['indices'])
                post_ok = cj.get('validated', False) or not (set(j['indices']) - set(miss))
                if miss and post_ok and _is_oom(rd) and all(state['retries'].get(f"{j['arm']}:{i}", 0) < int(c['max_retries']) for i in miss):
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
            budget = {}
            for g in caps:
                other_peak = max([x[1] for x in state['other_hist'][str(g)]] + [floor.get(g, 0)])
                budget[g] = cards[g]['total'] - margin - other_peak - acc[g]
            state['budget_mib'] = budget
            for g in sorted(caps, key=lambda g: -budget[g]):
                if caps[g] <= 0:
                    continue
                while pending and n_act[g] < caps[g] and gpu_free_mib(g) >= MIN_LAUNCH_FREE_MIB:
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
        save(P / 'scheduler_status_v1_1.json', state)
        if pending or active:
            time.sleep(30)
    done = complete()
    state.update(status='complete' if all(len(done[a]) >= target[a] for a in arms) and not failed else ('stopped' if (P / 'STOP_REQUEST').exists() else 'needs_diagnosis'),
                 completed={a: len(done[a]) for a in arms}, finished=time.time())
    save(P / 'scheduler_status_v1_1.json', state); (P / 'scheduler_v1_1.lock').unlink(missing_ok=True)
    return int(state['status'] != 'complete')


def gpu_free_mib(gpu):
    return next(x['free'] for x in gpu_cards() if x['gpu'] == int(gpu))


def runs_needing_post():
    """runs/ whose navigation finished with >= 1 complete episode but whose post (any version) is not validated."""
    out = []
    for d in sorted(P.glob('runs/*_chunk*')):
        cj = d / 'completion.json'
        if not cj.exists():
            continue  # in flight
        j = json.loads(cj.read_text())
        if j.get('validated') or 'navigation_finished' not in j:
            continue
        if any(json.loads(f.read_text()).get('validated') for pat in ('completion_post_v1_2_*.json', 'completion_post_every_v1_1_*.json') for f in d.glob(pat)):
            continue
        if not complete(d, j['arm'])[j['arm']]:
            continue
        out.append(d)
    return out


def post_run(rd, gpu):
    """post on one existing run dir (complete episodes only); result -> completion_post_v1_2_<ts>.json."""
    assert int(gpu) in (4, 6, 7), 'habitat post steps only on GPU 4/6/7'
    free = gpu_free_mib(gpu)
    if free < 0:  # EVERY post is CPU only
        raise SystemExit('unreachable')
    verify_pins(cfg())
    lj = json.loads((rd / 'launch.json').read_text()); eps = episodes()
    done = complete(rd, lj['arm'])[lj['arm']]
    idx = [i for i in lj['indices'] if eps[i]['identity_sha256'] in done]
    t0 = time.time()
    j = post(rd, gpu, lj.get('kind', 'formal'), idx, cleanup_allowed=(rd.parent == P / 'runs'))
    j.update(run=str(rd), indices=idx, gpu=int(gpu), gpu_free_mib_at_start=free, started=t0, finished=time.time(), scheduler=Path(__file__).name)
    save(rd / f'completion_post_every_v1_1_{int(t0)}.json', j)
    return j


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['setup', 'plan', 'schedule', 'shard', 'smoke', 'post', 'repair', 'audit'])
    p.add_argument('--gpu', type=int); p.add_argument('--tag'); p.add_argument('--arm'); p.add_argument('--arms', default=''); p.add_argument('--indices'); p.add_argument('--arms-json')
    p.add_argument('--caps', default='4,0,4,4'); p.add_argument('--kind', default='smoke64', choices=['smoke64', 'formal']); p.add_argument('--run')
    a = p.parse_args()
    if a.mode == 'setup': setup(json.loads(Path(a.arms_json).read_text()), a.caps); sys.exit(0)
    if a.mode == 'audit': print('audit rows ok', audit_ok()); sys.exit(0)
    if a.mode == 'plan':
        print(json.dumps(dict(episodes=len(episodes()), chunk=CHUNK, chunks=chunks(), done={k: len(v) for k, v in complete().items()},
                              runs_needing_post=[d.name for d in runs_needing_post()], not_launched=True), indent=1)); sys.exit(0)
    if a.mode == 'smoke':
        sys.exit(shard(a.arm, a.gpu, a.tag or f'smoke_{a.arm}_{a.kind}_g{a.gpu}_{int(time.time())}', [int(i) for i in a.indices.split(',')], kind=a.kind, root=P / 'smoke_runs'))
    if a.mode == 'post':
        j = post_run(Path(a.run).resolve(), a.gpu)
        print(json.dumps(j, indent=1)); sys.exit(0 if j.get('validated') else 1)
    if a.mode == 'repair':
        res = {}
        for rd in runs_needing_post():
            pass  # v1.1: the EVERY post is CPU only (no GPU memory wait)
            res[rd.name] = post_run(rd, a.gpu).get('validated')
            print(json.dumps({rd.name: res[rd.name]}), flush=True)
        sys.exit(0 if all(res.values()) else 1)
    sys.exit(schedule(a.arms.split(',')) if a.mode == 'schedule' else shard(a.arm, a.gpu, a.tag, [int(i) for i in a.indices.split(',')]))
