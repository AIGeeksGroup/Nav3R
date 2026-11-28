"""PTS2 build (2026-10-08): run_pts2_capture_v1.py = run_redo_capture_v1.py (sha b705237f..., verbatim) with the asserted
replacements below (package files, /dev/shm root, schedule + merge-depth env, PTS2 audit check, config schema).
Usage: build_pts2_scheduler_v1.py OLD_PACKAGE_DIR OUT_DIR"""
import hashlib
import sys
from pathlib import Path

OLD, OUT = Path(sys.argv[1]), Path(sys.argv[2])
t = (OLD / "run_redo_capture_v1.py").read_text(encoding="utf-8")
assert hashlib.sha256(t.encode()).hexdigest() == "b705237f7a0912115bf65a05469bc8bff7c1a167e5c797d6889e4a4c4333583c"


def rep(old, new):
    global t
    assert t.count(old) == 1, (t.count(old), old[:80])
    t = t.replace(old, new)


end = t.index('"""', 3)
t = '''"""PTS2 train capture scheduler (2026-10-08, scope build-pts2; user-approved "改采集端"; PREREG_PTS2_CAPTURE_ZH.md).
= run_redo_capture_v1.py of bare_redo_train_capture_20261007_r1 (sha b705237f...; v2 budget scheduler, OOM re-queue of
missing indices only, GPUs 4/6/7, our shards identified by package path) with: runner pts2_runner_entry_v1.py, worker
pts2_capture_worker_entry_v1.py (+ pts2_support.py), OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE = package_config pts2.schedule
(every_observation; redo capture: defer_commit_until_translation), NAV3R_PTS2_MERGE_MAX_DEPTH_M = pts2.merge_max_depth_m,
the per-decision capture audit row must carry the PTS2 provenance, /dev/shm/nav3r_pts2_capture_20261008.  Same 600 train600
episodes, same chunking (CHUNK 4, ORDER_SEED 20261007) and protocol (depthspin + BFIX a+b + C0 + TEACH + REC).
Modes: setup --arms-json A [--caps c4,c5,c6,c7], smoke --arm A --gpu G --indices i,j, schedule --arms a, shard (internal),
audit."""''' + t[end + 3:]
rep("SHM = Path('/dev/shm/nav3r_redo_capture_20261007')\n",
    "SHM = Path('/dev/shm/nav3r_pts2_capture_20261008')\n"
    "PTS2 = {'schedule': 'every_observation', 'merge_max_depth_m': 10.0}\n"
    "PTS2_AUDIT = {'merge_max_depth_m': 10.0, 'tx_sidecar': True, 'inflow_scan_index': True}\n")
rep("PKG_FILES = ('redo_runner_entry_v1.py', 'redo_capture_worker_entry_v1.py', 'writeoff_control.py', 'selection_train600.json', 'expected_fp_train600.json', 'PREREG_REDO_CAPTURE_ZH.md')\n",
    "PKG_FILES = ('pts2_runner_entry_v1.py', 'pts2_capture_worker_entry_v1.py', 'pts2_support.py', 'writeoff_control.py', 'selection_train600.json', 'expected_fp_train600.json', 'PREREG_PTS2_CAPTURE_ZH.md')\n")
rep("""    for a_, s in arms_spec.items():
        assert (P / s['worker_entry']).is_file(), s['worker_entry']
""", """    for a_, s in arms_spec.items():
        assert (P / s['worker_entry']).is_file(), s['worker_entry']
        assert s.get('pts2') == PTS2, (a_, s.get('pts2'))
""")
rep("    j = dict(schema='nav3r-redo-train-capture-package-config/v1', ",
    "    j = dict(schema='nav3r-pts2-train-capture-package-config/v1', pts2=PTS2, ")
rep("""             redo=dict(confirm_rule={'name': 'C0'}, bfix='a+b', teacher='object<=1.0m geodesic to any viewpoint (snap<=1.0m) else nearest reachable frontier', head_cache='qfeat fp16 + logits + query_locs + mask', inflow=True),
""", """             redo=dict(confirm_rule={'name': 'C0'}, bfix='a+b', teacher='object<=1.0m geodesic to any viewpoint (snap<=1.0m) else nearest reachable frontier', head_cache='qfeat fp16 + logits + query_locs + mask', inflow=True),
             pts2_notes=dict(commit='every_observation: decision-spin + in-place-turn frames committed (redo capture: defer_commit_until_translation)',
                             merge_depth='ZPlusM merge window (0.05, 10.0) m; calibration / gate window (0.05, 5.0) m unchanged; occupancy mapper > 5 m -> 5.0 unchanged; PTv3 max_range 12 m unchanged',
                             memory='LRU 131072 @ 0.03 m, write-disabled (unchanged); M5 re-selected downstream', inflow='committed merges only + inflowtx sidecar + update_scan_index'),
""")
rep("'NAV3R_CONFIRM_', 'NAV3R_BFIX', 'NAV3R_TEACHER_', 'NAV3R_CAPTURE_', 'NAV3R_COMPONENT_'))}",
    "'NAV3R_CONFIRM_', 'NAV3R_BFIX', 'NAV3R_TEACHER_', 'NAV3R_CAPTURE_', 'NAV3R_COMPONENT_', 'NAV3R_PTS2_'))}")
rep("OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE='defer_commit_until_translation',",
    "OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE=c['pts2']['schedule'],")
rep("               NAV3R_NAVFIX_RUNNER=str(P / 'redo_runner_entry_v1.py'), ",
    "               NAV3R_PTS2_SCHEDULE=c['pts2']['schedule'], NAV3R_PTS2_MERGE_MAX_DEPTH_M=str(float(c['pts2']['merge_max_depth_m'])),\n"
    "               NAV3R_NAVFIX_RUNNER=str(P / 'pts2_runner_entry_v1.py'), ")
rep("""    out, env, text, prov, flags = config(arm, gpu, tag); out.mkdir(parents=True, exist_ok=False)
""", """    assert c['pts2'] == PTS2 and c['arms'][arm].get('pts2') == PTS2, (c.get('pts2'), c['arms'][arm].get('pts2'))
    out, env, text, prov, flags = config(arm, gpu, tag); out.mkdir(parents=True, exist_ok=False)
""")
rep("navfix=c['navfix_navmesh_settings'], depthspin=c['depthspin'], redo=c['redo'], scheduler=Path(__file__).name)",
    "navfix=c['navfix_navmesh_settings'], depthspin=c['depthspin'], redo=c['redo'], pts2=c['pts2'], scheduler=Path(__file__).name)")
rep("""                assert x['arbitration_enabled'] is False and x['f3_applied'] is False and x.get('head_cache_path'), x
""", """                assert x['arbitration_enabled'] is False and x['f3_applied'] is False and x.get('head_cache_path'), x
                assert x.get('pts2') == PTS2_AUDIT, x  # PTS2 worker provenance (merge depth, tx sidecar, scan index)
""")
assert "redo_runner_entry_v1.py" not in t and "redo_capture_worker_entry_v1.py" not in t and "nav3r_redo_capture_20261007" not in t
assert "\r" not in t
compile(t, "run_pts2_capture_v1.py", "exec")
(OUT / "run_pts2_capture_v1.py").write_text(t, encoding="utf-8", newline="\n")
print("run_pts2_capture_v1.py", hashlib.sha256(t.encode()).hexdigest())
