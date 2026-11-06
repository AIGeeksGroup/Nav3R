"""Builds the EVERY re-capture package bare_und_route_ext360_every_20261019_r1 (2026-10-19) from the EXT360 capture package
bare_und_route_ext360_20261011_r1 (read-only):
  * byte copies (sha-checked): und_runner_entry_v1.py, und_capture_worker_entry_v1.py, und_support.py, writeoff_control.py,
    selection360.json, expected_fp_val36.json - the entries / support module are unchanged, so the trajectory, the inflow /
    transaction / head-cache dumps, the same-state rows and the manifests are produced by exactly the original code;
  * package_config.json (read by the entries) = the capture's package_config.json with selection_file -> the copy here and
    arms = {"und_every": original und_route spec + "update_schedule": "every_observation"};
  * run_every_capture_v1.py = run_und_capture_v1_2.py + the string patches in PATCHES (each anchor asserted unique);
  * build/build_manifest_every_v1.json: source / output sha256 + the patch list.
Run once from anywhere: python3 build_every_pkg_v1.py (refuses to overwrite)."""
import hashlib
import json
import shutil
import time
from pathlib import Path

H = Path(__file__).resolve().parents[1]  # package dir (this builder lives in build/)
PUB = H.parent
SRC = PUB / 'bare_und_route_ext360_20261011_r1'
COPIES = {'und_runner_entry_v1.py': 'fb52a4ece7571e05d728fe95344891b076f812869c19784ab22022aeac5c9bf5',
          'und_capture_worker_entry_v1.py': 'e459ba0b6175ca60d18ac6dc9ed14f014479e45d8036d1ae17ab404bac4edaf5',
          'und_support.py': '08b5eaaf6a79175d55b1216028ae8552b098cee41d623d5a648f5bbe5a14daf6',
          'writeoff_control.py': 'acd893145c52ff09416a0347e86362dcea742185657af8d06537e73361573564',
          'selection360.json': '39aa77b2c5ced3acc9af97de5ad303729f39f1bfd20ea79acddd7dd74af14d3e',
          'expected_fp_val36.json': 'bacfdeec6b1ea34d042681a25d0d6e7081c2356edcde7dc8aca753cf0362c619'}
SCHED_SRC = ('run_und_capture_v1_2.py', '5f99c6a4b17d79997def38581f2d315ce0c76d1919112d87db6479fc759831da')
CFG_SRC = ('package_config.json', 'b69df44eed7af6d0cc6a31c0efa833c7d0473d9f96d739bb2b2669741c3acbba')

HEADER = '''"""EVERY re-capture scheduler (2026-10-19, bare_und_route_ext360_every_20261019_r1; prereg und_abl_prereg_20261019 s.2/3 EVERY):
copy of bare_und_route_ext360_20261011_r1/run_und_capture_v1_2.py (sha 5f99c6a4...) with the string patches listed in
build/build_manifest_every_v1.json: ZPlusM schedule every_observation (= nav ablation abl_everyobs); same 359+1 EXT360
identities, same chunks of 4, same unchanged runner / worker entries (byte copies); NO label / GT step (the original labels,
GT clouds and supports are reused); post = validate_every_v1 (route identical to the original capture: actions, decision steps,
manifest frame keys; head-cache natives within tolerance; inflow / tx consistent), extraction of the RAW-arm attempt frames
(key re-verified) into bare_und_ext360_rawframes_20261019_r1/frames_every_r1, then deletion of the transient observed_frames/ and
semantic_support/ of the run (deletion manifest); habitat GPUs 4/6/7 only, >= 14 GiB free checked at every launch.
--- original docstring ---
'''

PATCHES = [
    ('docstring', '"""EXT360 COPY (2026-10-11, bare_und_route_ext360_20261011_r1)', HEADER + 'EXT360 COPY (2026-10-11, bare_und_route_ext360_20261011_r1)'),
    ('shm', "SHM = Path('/dev/shm/nav3r_und_route_ext360_20261011')", "SHM = Path('/dev/shm/nav3r_und_every_ext360_20261019')"),
    ('pkg_files', "PKG_FILES = ('und_runner_entry_v1.py', 'und_capture_worker_entry_v1.py', 'und_support.py', 'writeoff_control.py', 'label_v3_2.py',\n             'label_v3_1.py', 'gt_cloud_v2_1.py', SEL_NAME, 'expected_fp_val36.json', 'package_config.json', 'package_config_v1_1.json')",
     "PKG_FILES = ('und_runner_entry_v1.py', 'und_capture_worker_entry_v1.py', 'und_support.py', 'writeoff_control.py', 'validate_every_v1.py',\n             SEL_NAME, 'expected_fp_val36.json', 'package_config.json')"),
    ('config_name', "CONFIG_NAME = 'package_config_v1_2.json'", "CONFIG_NAME = 'package_config_every_v1.json'\nUPDATE_SCHEDULE = 'every_observation'  # EVERY: nav ablation abl_everyobs (ablation_arms.json update_schedule)\nMIN_LAUNCH_FREE_MIB = 14336  # EVERY: >= 14 GiB free on the GPU at every launch"),
    ('setup_caps', "    c4, c5, c6, c7 = [int(x) for x in caps.split(',')]\n", "    c4, c5, c6, c7 = [int(x) for x in caps.split(',')]\n    assert c5 == 0, 'GPU 5 SIGABRTs habitat: no capture job on GPU 5'\n    for a_, s in arms_spec.items():\n        assert s.get('update_schedule') == UPDATE_SCHEDULE, s\n"),
    ('schema', "j = dict(schema='nav3r-und-route-package-config/v1.2',", "j = dict(schema='nav3r-und-route-every-package-config/v1',"),
    ('schedule_env', "               OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE='defer_commit_until_translation',\n",
     "               OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE=UPDATE_SCHEDULE,\n"),
    ('config_assert', "    c = cfg(); spec = c['arms'][arm]; prov = c['provenance']; out = root / tag\n",
     "    c = cfg(); spec = c['arms'][arm]; prov = c['provenance']; out = root / tag\n    assert spec.get('update_schedule') == UPDATE_SCHEDULE, spec\n"),
    ('post', '''def post(out, gpu, kind, indices, *, cleanup_allowed=True):
    """label v3.2 -> GT clouds v2.1 -> CPU validation -> (formal, runs/ only) frame deletion + non-slot support pruning."""
    c = cfg(); u = c['und']
    label_out, gt_out = fresh_name(out, u['label_out']), fresh_name(out, u['gt_out'])
    j = dict(post_version='v1.2', label_out=label_out, gt_out=gt_out)
    j['label_exit'] = run_post_step('label_v3_2.py', out, gpu, ['--out-name', label_out], 'label_v3_2.log')
    if j['label_exit'] == 0:
        j['gt_exit'] = run_post_step('gt_cloud_v2_1.py', out, gpu, ['--out-name', gt_out, '--label-dir', label_out, '--range-min', str(u['gt_range_m'][0]), '--range-max', str(u['gt_range_m'][1]),
                                                                  '--stride', str(u['gt_stride']), '--dtg-tol', str(u['gt_dtg_tol_m']), '--pos-tol', str(u['gt_pos_tol_m']),
                                                                  '--sim-mode', u['gt_sim_mode']], 'gt_cloud_v2_1.log')
    try:
        j['validation'] = validate_run(out, indices, kind=kind, require_post=(j.get('gt_exit') == 0), label_out=label_out, gt_out=gt_out)
        j['validated'] = bool(j['label_exit'] == 0 and j.get('gt_exit') == 0)
    except Exception as e:  # noqa: BLE001 - recorded; the scheduler stops launching on a failed shard
        j['validated'] = False; j['validation_error'] = repr(e)[:2000]
    if j['validated'] and kind == 'formal' and cleanup_allowed and c['und']['delete_observed_frames_after_label']:
        j['cleanup'] = cleanup(out)
    return j
''', '''def post(out, gpu, kind, indices, *, cleanup_allowed=True):
    """EVERY: NO label / GT step (original ones reused).  CPU validation (validate_run without the post checks + validate_every_v1
    against the original capture) -> every_validation_<ts>.json -> (validated, any kind) deletion of the transient observed_frames/
    and semantic_support/ (deletion manifest).  cleanup_allowed is ignored: smoke runs are cleaned too (storage)."""
    j = dict(post_version='every_v1')
    try:
        j['validation'] = validate_run(out, indices, kind=kind, require_post=False)
        sys.path.insert(0, str(P)); import validate_every_v1 as VE
        j['every'] = VE.validate_every(out, [episodes()[i]['identity_sha256'] for i in indices], kind=kind)
        j['validated'] = bool(j['every']['validated'])
    except Exception as e:  # noqa: BLE001 - recorded; the scheduler stops launching on a failed shard
        j['validated'] = False; j['validation_error'] = repr(e)[:2000]
    vp = out / f'every_validation_{int(time.time())}.json'; assert not vp.exists()  # newest file wins in the read-out; never overwritten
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
'''),
    ('cleanup', '''def cleanup(out):
    """Storage rule: delete observed_frames/ (frames this package wrote; manifest with pose + sha kept) and prune the
    semantic_support files of non-slot decisions (sha list kept).  Runs only after a validated label + GT step."""
    keys, rows, und_support = slot_keys(out)
    pruned = []
    for r in (rows if cfg()['und']['prune_nonslot_support'] else []):
        k = (r['pair']['episode_identity_sha256'], int(r['pair']['decision_index']))
        p = Path(r['support']['support_path'])
        assert p.parent == out / 'semantic_support', p
        if k not in keys and p.exists():
            pruned.append(dict(path=p.name, sha256=r['support']['support_sha256'], bytes=p.stat().st_size))
            p.unlink()
    (out / 'semantic_support_pruned.json').write_text(json.dumps(dict(rule='non-slot decisions pruned after validated label v3', files=pruned), indent=1))
''', '''def cleanup(out):
    """EVERY storage rule: after the validated every check delete observed_frames/ (manifest with key + pose + sha kept) and ALL
    semantic_support files (the original capture's supports are used; their sha stays in the paired rows) - transient files
    this package wrote; deletion manifest semantic_support_deleted.json."""
    pruned = []
    sd = out / 'semantic_support'
    for p in (sorted(sd.glob('*.npz')) if sd.exists() else []):
        assert p.parent == out / 'semantic_support', p
        pruned.append(dict(path=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest(), bytes=p.stat().st_size))
        p.unlink()
    (out / 'semantic_support_deleted.json').write_text(json.dumps(dict(rule='EVERY: all supports deleted after the validated every check (original supports reused)', files=pruned), indent=1))
'''),
    ('validate_schedule', "        assert r['zplusm_navigation_update_schedule'] == 'defer_commit_until_translation' and r['candidate_local_control_mode'] == 'none'",
     "        assert r['zplusm_navigation_update_schedule'] == UPDATE_SCHEDULE and r['candidate_local_control_mode'] == 'none'"),
    ('launch_free', "                while pending and n_act[g] < caps[g]:\n",
     "                while pending and n_act[g] < caps[g] and gpu_free_mib(g) >= MIN_LAUNCH_FREE_MIB:\n"),
    ('post_run_free', "    if free < POST_MIN_FREE_MIB:\n        raise SystemExit(f'GPU {gpu} has {free} MiB free < {POST_MIN_FREE_MIB}: not started')\n",
     "    if free < 0:  # EVERY post is CPU only\n        raise SystemExit('unreachable')\n"),
]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sched_only():
    """re-generate ONLY run_every_capture_v1.py (this package's own file) from the pinned source + PATCHES; new manifest file."""
    assert sha(SRC / SCHED_SRC[0]) == SCHED_SRC[1]
    text = (SRC / SCHED_SRC[0]).read_text(); pl = []
    for name, old, new in PATCHES:
        assert text.count(old) == 1, (name, text.count(old)); text = text.replace(old, new)
        pl.append(dict(name=name, old_sha256=hashlib.sha256(old.encode()).hexdigest(), new_sha256=hashlib.sha256(new.encode()).hexdigest()))
    compile(text, 'run_every_capture_v1.py', 'exec'); dst = H / 'run_every_capture_v1.py'; prev = sha(dst) if dst.exists() else None
    dst.write_text(text)
    m = H / 'build' / f'build_manifest_every_v1_sched_{int(time.time())}.json'; assert not m.exists()
    m.write_text(json.dumps(dict(built=time.time(), previous_sha256=prev, run_every_capture_v1=sha(dst), patches=pl, builder_sha256=sha(__file__)), indent=1))
    print(sha(dst))


def main():
    import sys
    if '--sched-only' in sys.argv:
        return sched_only()
    man = H / 'build' / 'build_manifest_every_v1.json'; assert not man.exists(), 'already built'
    (H / 'build').mkdir(exist_ok=True)
    out = dict(built=time.time(), source_package=str(SRC), copies={}, patches=[], outputs={})
    for f, h in COPIES.items():
        assert sha(SRC / f) == h, ('source drifted', f); assert not (H / f).exists(), f
        shutil.copyfile(SRC / f, H / f); assert sha(H / f) == h; out['copies'][f] = h
    assert sha(SRC / CFG_SRC[0]) == CFG_SRC[1]
    cfg = json.loads((SRC / CFG_SRC[0]).read_text())
    spec = dict(cfg['arms']['und_route']); spec['update_schedule'] = 'every_observation'
    spec['description'] = ('EVERY re-capture of the EXT360 bare route: identical und_route spec, ZPlusM schedule every_observation (nav ablation abl_everyobs); '
                           'inflow / tx / head caches / same-state rows / manifests by the unchanged entries; no label / GT step | original: ' + spec['description'])
    cfg.update(schema='nav3r-und-route-every-entry-config/v1', created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), selection_file=str(H / 'selection360.json'),
               arms={'und_every': spec}, source_package_config=dict(path=str(SRC / CFG_SRC[0]), sha256=CFG_SRC[1]))
    assert not (H / 'package_config.json').exists()
    (H / 'package_config.json').write_text(json.dumps(cfg, indent=1)); out['outputs']['package_config.json'] = sha(H / 'package_config.json')
    assert sha(SRC / SCHED_SRC[0]) == SCHED_SRC[1]
    text = (SRC / SCHED_SRC[0]).read_text()
    for name, old, new in PATCHES:
        assert text.count(old) == 1, (name, text.count(old))
        text = text.replace(old, new)
        out['patches'].append(dict(name=name, old_sha256=hashlib.sha256(old.encode()).hexdigest(), new_sha256=hashlib.sha256(new.encode()).hexdigest(), old_head=old[:80], new_head=new[:80]))
    compile(text, 'run_every_capture_v1.py', 'exec')
    dst = H / 'run_every_capture_v1.py'; assert not dst.exists(); dst.write_text(text); out['outputs']['run_every_capture_v1.py'] = sha(dst)
    out['scheduler_source'] = dict(path=str(SRC / SCHED_SRC[0]), sha256=SCHED_SRC[1]); out['builder_sha256'] = sha(__file__)
    man.write_text(json.dumps(out, indent=1)); print(json.dumps(out['outputs'], indent=1))


if __name__ == '__main__':
    main()
