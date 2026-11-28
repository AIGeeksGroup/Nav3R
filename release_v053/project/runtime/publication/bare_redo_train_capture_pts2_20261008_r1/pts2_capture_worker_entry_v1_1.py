"""PTS2 train capture worker v1_1 (2026-10-08, lead decision: far-band sensor-consistency filter ON) = VERBATIM
pts2_capture_worker_entry_v1.py (sha 01b00646...) except: config package_config_v1_1.json, and the P-FAR block after the
PTS2 v1 block (applied to the text AFTER all v1 patches; every anchor asserted unique):
  (P-FAR) far band = pixels of the merge window outside the deployed calibration window (sensor depth d in [5.0, 10.0) m,
          i.e. _nav3r_merge_valid & ~finite).  With NAV3R_PTS2_FAR_FILTER=abs0.10_rel0.05 a far pixel is merged only if
          |calibrated depth - d| <= max(0.10 m, 0.05 * d) (calibrated = predicted * depth_scale + depth_offset, exactly the
          depth the merged ray gets).  Near pixels (< 5 m) and every gate / accept / reject decision are untouched.
          NAV3R_PTS2_FAR_FILTER unset / off = v1 behaviour.  Per accepted update pts2_merge_band (computed on the FILTERED
          mask, i.e. what is merged) gets far_filter = {rule, n_far_candidates, n_far_consistent, n_far_kept, n_far_dropped};
          the bare audit row pts2 dict gets far_filter.
--- v1 docstring ---
PTS2 train capture worker (2026-10-08, scope build-pts2; user-approved method change "改采集端": make the point map
keep more of what the agent sees).  = VERBATIM code of bare_redo_train_capture_20261007_r1/redo_capture_worker_entry_v1.py
(sha 8f8be232...; inflow capture + slim identity-head cache, trajectory == bare MTU3D asserted per decision; its docstring
follows) + the PTS2 block before the final exec (applied to the text AFTER the redo patches; every anchor asserted unique):
  (P-DEPTH) ZPlusM point-map MERGE window: sensor depth (0.05, NAV3R_PTS2_MERGE_MAX_DEPTH_M) instead of (0.05, 5.0).  The
            metric scale / robust-affine calibration, the residual gate (median 0.10 / p90 0.20 m), the scale-match count
            and update_point_branch's valid-sensor-depth precheck keep the deployed (0.05, 5.0) window, so every accept /
            reject decision is the deployed one; only the far pixels (5 m .. max) of an ACCEPTED window are added to the
            merge.  NAV3R_PTS2_MERGE_MAX_DEPTH_M unset / 5.0 = deployed mask (recorded per update: mask_equal_deployed).
            Per accepted update zplusm_runtime.pts2_merge_band = near / far band statistics of the merged pixels
            (count, calibrated-depth error vs the Habitat sensor, relative error, confidence, 1 m sensor-depth histogram).
            The occupancy mapper (runner, > 5 m -> 5.0) and the PTv3 preprocessing (max_range_m 12.0) are unchanged.
  (P-TX)    transaction log of update_point_branch's snapshot / rollback (= UND route U-TX; functions copied verbatim
            into pts2_support.py): inflow = COMMITTED merges only (exact M0 replay without a rollback heuristic; with
            committed rotation views the map is at the LRU cap almost always, where the old heuristic refuses), merges
            of a rolled-back update + the log -> inflowtx_<id>_<dec>.npz sidecar written with every inflow file.
  (P-REQ)   every merge carries the runner scan_index of the scan_update request that produced it (inflow key
            update_scan_index; joins merges to action_trace steps / phases in the validator).
  (P-AUD)   the per-decision bare audit row gets pts2 = {merge_max_depth_m, tx_sidecar, inflow_scan_index}.
The commit-schedule change (decision-spin and in-place-turn frames committed) is NOT a worker patch: the runner is started
with the existing --zplusm-navigation-update-schedule every_observation (deployed capture: defer_commit_until_translation).
Both schedules request a ZPlusM update for every new navigation frame (same Stream3R state sequence, same proactive
stream reset before rotation-only windows, same gates); they differ only in commit_point_map for frames not produced by a
translation >= 0.05 m.  A committed rotation-only window is the code path the initial 12x30 scan already uses.
Dry run: NAV3R_PTS2_WORKER_DRYRUN=<path> writes the patched worker text, compiles it and exits (no model load).
--- redo_capture_worker_entry_v1.py docstring ---
REDO train capture worker (2026-10-07; reports/redo_20261007/PLAN_REDO_ZH.md section 1) = the inflow capture wrapper of
bare_memhorizon_inflow_20261001_r1/capture_worker_entry.py (docstring below, unchanged logic) + a SLIM identity-head cache
written at EVERY decision (also before the point branch is active): head_<identity>_<decision>.npz with the frozen MTU3D
query features of the live stage-2 forward (fp16, as the original training cached them), query_locs (MTU3D xzy centre+size),
real-object mask, frozen baseline ground / decision logits, goal category, decision index.  No local memory / batch dump
(storage rule).  Trajectory == bare MTU3D (asserted per decision, as in the inflow wrapper).
--- original docstring ---
INFLOW capture wrapper (PREREG_MEMHORIZON_ZH.md): bare-driven trajectory (Nav3R point pipeline with the v182b write
DISABLED, no head, no Decision override -> trajectory == bare policy, asserted per decision) that records the exact INPUT
of every cumulative-map merge, so that any memory policy can be replayed offline bit-exactly:
  per merge: map step, the per-frame voxel-de-duplicated points (fp32), colors (uint8), confidence (fp32), camera pose
  (the reconstruction never reads the accumulated map: its depth hint is the Habitat RGB-D sensor).
At every high-level decision with an active point branch it writes inflow_<identity>_<decision>.npz with the merges since
the previous written decision, the decision metadata (reference pose, MTU3D candidate boxes, frozen baseline logits, goal)
and the step / size / sha256 of the deployed map at that moment (replay validation).  The deployed map itself is not
dumped (disk).  Runtime patching of the unchanged deployed worker, pattern of the existing capture_worker_entry.py.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

P = Path(__file__).resolve().parent
CFG = json.loads((P / "package_config_v1_1.json").read_text())
C = Path(CFG["code_root"])
source = C / "scripts/mtu3d_objectnav_worker.py"
assert hashlib.sha256(source.read_bytes()).hexdigest() == CFG["code_sha256"]["scripts/mtu3d_objectnav_worker.py"]
ARM = os.environ["NAV3R_BARE_ARM"]
SPEC = json.loads(os.environ["NAV3R_BARE_ARM_SPEC"])
assert SPEC == CFG["arms"][ARM] and SPEC["runs"] is True and SPEC.get("capture_global_cloud") is True and SPEC.get("inflow_dump") is True
assert SPEC.get("head_cache_dump") is True and SPEC.get("capture_local_memory") is False
assert SPEC.get("point_control") in ("none",)
sys.path.insert(0, str(C))
sys.path.insert(0, str(P))
text = source.read_text()


def patch(anchor, addition, where):
    global text
    assert text.count(anchor) == 1, (text.count(anchor), anchor[:60])
    text = text.replace(anchor, addition + anchor if where == "before" else anchor + addition)


# ---- inflow recording inside the cumulative ZPlusM map (module-level buffer)
patch("class CumulativeZPlusM:\n", '''NAV3R_INFLOW = {"buf": [], "pose": None}


''', "before")

patch('''        new_count = np.ones(len(points), dtype=np.float32)
        new_last = np.full(len(points), self.step, dtype=np.int64)
        all_points = np.concatenate((self.points, points), axis=0)
        all_colors = np.concatenate((self.colors, colors), axis=0)
        all_confidence = np.concatenate((self.confidence, confidence), axis=0)
''', '''        NAV3R_INFLOW["buf"].append((int(self.step), np.asarray(points, dtype=np.float32).copy(), np.asarray(colors, dtype=np.uint8).copy(),
                                    np.asarray(confidence, dtype=np.float32).copy(), None if NAV3R_INFLOW["pose"] is None else NAV3R_INFLOW["pose"].copy()))
''', "before")

patch('''        pose = np.asarray(current_sensor_pose_c2w, dtype=np.float32)
        points_world = points_gl @ pose[:3, :3].T + pose[:3, 3]
        finite_world = np.isfinite(points_world).all(axis=1) & np.isfinite(conf)
''', '''        NAV3R_INFLOW["pose"] = pose.copy()
''', "after")

patch('''        self.confidence = np.empty((0,), dtype=np.float32)
        self.observation_count = np.empty((0,), dtype=np.float32)
        self.last_observed_step = np.empty((0,), dtype=np.int64)
        self.step = 0
        self.last_attempt_runtime = {}
''', '''        NAV3R_INFLOW["buf"].clear()
        NAV3R_INFLOW["pose"] = None
''', "after")

patch("    model.stage2_runner = stage2_runner\n", '''    from writeoff_control import WriteControl
    bare_spec = json.loads(os.environ["NAV3R_BARE_ARM_SPEC"])
    assert args.policy == "nav3r_zplusm_mtu3d" and args.task_adapter is None and task_adapter is None
    assert args.allow_v182b_bare_adapter and adapter_kind == "candidate_local_v182"
    assert system is not None and point_encoder is not None and not calibration
    assert not args.capture_training_cache and not args.shared_counterfactual_audit_v152 and not args.enable_v183_active_class_safe
    assert args.candidate_local_control_mode == bare_spec.get("point_control", "none")
    bare_parameters = list(model.pq3d_stage1.parameters()) + list(model.pq3d_stage2.parameters()) + list(system.parameters())
    if hasattr(point_encoder, "parameters"):
        bare_parameters += list(point_encoder.parameters())
    bare_versions = [p._version for p in bare_parameters]
    bare_write_control = WriteControl(system, disabled=True)
    capture_root = Path(os.environ["NAV3R_CAPTURE_ROOT"]); capture_root.mkdir(parents=True, exist_ok=True)
    last_capture_path = None
''', "before")

patch("        nonlocal last_v183_active_class_audit\n", '''        nonlocal last_capture_path
        last_capture_path = None
''', "after")

patch('        if task_adapter is not None:\n            baseline = task_adapter.apply(', '''        bare_native_ground = baseline["ground_logits"].detach().clone()
        bare_native_decision = baseline["decision_logits"].detach().clone()
        assert task_adapter is None and args.task_adapter is None
''', "before")

patch('            if args.enable_v183_active_class_safe:\n                output = apply_v183_active_class_safe_arbitration(', '''            if fusion_active and cumulative is not None and len(cumulative.points) > 0:
                _buf = NAV3R_INFLOW["buf"]
                _h = __import__("hashlib").sha256()
                for _a, _dt in ((cumulative.points, np.float32), (cumulative.colors, np.uint8), (cumulative.confidence, np.float32),
                                (cumulative.observation_count, np.float32), (cumulative.last_observed_step, np.int64)):
                    _h.update(np.ascontiguousarray(_a, dtype=_dt).tobytes())
                capture_path = capture_root / f"inflow_{current_episode_identity}_{int(current_decision_index):04d}.npz"
                np.savez_compressed(
                    capture_path,
                    update_steps=np.asarray([b[0] for b in _buf], dtype=np.int64),
                    update_counts=np.asarray([len(b[1]) for b in _buf], dtype=np.int64),
                    update_poses=(np.stack([b[4] if b[4] is not None else np.full((4, 4), np.nan, np.float32) for b in _buf]).astype(np.float32) if _buf else np.zeros((0, 4, 4), np.float32)),
                    points=(np.concatenate([b[1] for b in _buf]).astype(np.float32) if _buf else np.zeros((0, 3), np.float32)),
                    colors=(np.concatenate([b[2] for b in _buf]).astype(np.uint8) if _buf else np.zeros((0, 3), np.uint8)),
                    confidence=(np.concatenate([b[3] for b in _buf]).astype(np.float32) if _buf else np.zeros((0,), np.float32)),
                    map_step=np.array(int(cumulative.step)), map_count=np.array(int(len(cumulative.points))), map_sha256=np.array(_h.hexdigest()),
                    reference_pose_c2w_opengl=np.asarray(point_reference_pose_c2w, dtype=np.float32),
                    query_locs_mtu3d=official_world_batch["query_locs"][0].detach().cpu().numpy().astype(np.float32),
                    real_obj_mask=official_world_batch["real_obj_pad_masks"][0].detach().cpu().numpy().astype(bool),
                    baseline_ground_logits=bare_native_ground[0].detach().cpu().numpy().astype(np.float32),
                    baseline_decision_logits=bare_native_decision[0].detach().cpu().numpy().astype(np.float32),
                    goal_category=np.array(str(current_goal_category)),
                    decision_index=np.array(int(current_decision_index)),
                    highres_point_count=np.array(int(len(point_cache["highres_point_locs"])) if point_cache is not None and "highres_point_locs" in point_cache else -1),
                )
                _buf.clear()
                last_capture_path = str(capture_path)
''', "before")

patch('        output["_nav3r_agent_frame_output"] = False\n', '''        assert task_adapter is None and args.task_adapter is None
        assert torch.equal(baseline["ground_logits"], bare_native_ground)
        assert torch.equal(baseline["decision_logits"], bare_native_decision)
        assert all(p._version == v and p.grad is None for p, v in zip(bare_parameters, bare_versions))
        assert not torch.is_grad_enabled()
        assert bare_write_control.max_applied == 0.0
        _hq = baseline.get("mtu3d_query_features")
        assert _hq is not None and _hq.shape[1] == official_world_batch["query_locs"].shape[1], "query features must align with candidates"
        head_path = capture_root / f"head_{current_episode_identity}_{int(current_decision_index):04d}.npz"
        np.savez_compressed(
            head_path,
            qfeat=_hq[0].detach().float().cpu().numpy().astype(np.float16),
            query_locs_mtu3d=official_world_batch["query_locs"][0].detach().cpu().numpy().astype(np.float32),
            real_obj_mask=official_world_batch["real_obj_pad_masks"][0].detach().cpu().numpy().astype(bool),
            baseline_ground_logits=bare_native_ground[0].detach().cpu().numpy().astype(np.float32),
            baseline_decision_logits=bare_native_decision[0].detach().cpu().numpy().astype(np.float32),
            goal_category=np.array(str(current_goal_category)),
            decision_index=np.array(int(current_decision_index)),
            identity=np.array(str(current_episode_identity)),
        )
        assert torch.equal(output["decision_logits"], bare_native_decision)
        assert torch.equal(output["ground_logits"], bare_native_ground) and torch.equal(output["og3d_logits"], bare_native_ground)
        bare_audit = dict(schema="nav3r-global-cloud-capture-audit/v1", arm=os.environ["NAV3R_BARE_ARM"],
            identity_sha256=current_episode_identity, decision_index=int(current_decision_index),
            task_adapter_absent=True, baseline_ground_exact_native=True, baseline_decision_exact_native=True,
            fusion_active=bool(fusion_active), f3_applied=False, head_cache_path=str(head_path), write_disabled_verified=True, final_decision_exact_native=True,
            final_ground_exact_f3=False, final_ground_exact_native=True, capture_path=last_capture_path,
            point_control=args.candidate_local_control_mode, write_observation=bare_write_control.snapshot(),
            v132_anywhere=False, arbitration_enabled=False, frozen_versions_unchanged=True, no_gradient_graph=True)
        with open(os.environ["NAV3R_BARE_AUDIT_PATH"], "a") as bare_file:
            bare_file.write(json.dumps(bare_audit) + "\\n")
''', "before")

patch('            details["v183_active_class_safe_audit"] = last_v183_active_class_audit\n', '''            details["global_cloud_capture_path"] = last_capture_path
''', "after")



# ---------------------------------------------------------------------------------------------------------------------
# PTS2 block (2026-10-08, scope build-pts2).  Applied to the text AFTER the redo patches above.
# ---------------------------------------------------------------------------------------------------------------------
assert CFG.get("pts2") and SPEC.get("pts2") == CFG["pts2"], (SPEC.get("pts2"), CFG.get("pts2"))
assert SPEC["pts2"]["schedule"] == "every_observation", SPEC["pts2"]
assert float(os.environ["NAV3R_PTS2_MERGE_MAX_DEPTH_M"]) == float(SPEC["pts2"]["merge_max_depth_m"]), os.environ.get("NAV3R_PTS2_MERGE_MAX_DEPTH_M")
assert (P / "pts2_support.py").is_file()
sys.dont_write_bytecode = True


def replace_once(anchor, new):
    global text
    assert text.count(anchor) == 1, (text.count(anchor), anchor[:60])
    text = text.replace(anchor, new)


# (P-DEPTH) module-level switch + support module, read INSIDE the exec'd worker (this entry's names are not visible there)
patch("class CumulativeZPlusM:\n", """NAV3R_PTS2_MERGE_MAX_DEPTH_M = float(os.environ.get("NAV3R_PTS2_MERGE_MAX_DEPTH_M", "5.0"))
assert 5.0 <= NAV3R_PTS2_MERGE_MAX_DEPTH_M <= 12.0, NAV3R_PTS2_MERGE_MAX_DEPTH_M
import pts2_support as _nav3r_pts2


""", "before")
patch("        flat_camera = points_camera.reshape(-1, 3)\n", """        # PTS2 (P-DEPTH): merge window; `finite` (0.05..5 m) stays the calibration / gate window above
        _nav3r_merge_valid = (
            np.isfinite(predicted_depth)
            & np.isfinite(depth)
            & np.isfinite(confidence)
            & (predicted_depth > 1.0e-4)
            & (depth > 0.05)
            & (depth < NAV3R_PTS2_MERGE_MAX_DEPTH_M)
            & (confidence > 1.0e-5)
        )
        _nav3r_band = _nav3r_pts2.band_stats(predicted_depth, depth, confidence, _nav3r_merge_valid, finite,
                                             depth_scale, depth_offset, NAV3R_PTS2_MERGE_MAX_DEPTH_M)
""", "before")
replace_once("        valid = finite.reshape(-1)\n", "        valid = _nav3r_merge_valid.reshape(-1)\n")
patch('            "window_points": int(finite_world.sum()),\n', """            "pts2_merge_band": _nav3r_band,
""", "after")

# (P-TX) transaction log (U-TX semantics): reset with the inflow buffer, snapshot before the candidate update, rollback in
# the except path, sidecar written right BEFORE the redo inflow dump (same condition; the buffer holds committed merges)
patch("""        NAV3R_INFLOW["buf"].clear()
        NAV3R_INFLOW["pose"] = None
""", """        NAV3R_INFLOW.setdefault("tx", []).clear()
        NAV3R_INFLOW.setdefault("rb", []).clear()
""", "after")
patch("        previous_points = cumulative.points\n", """        _nav3r_tx = _nav3r_pts2.inflow_snapshot(NAV3R_INFLOW, cumulative)
""", "before")
replace_once("""        except Exception as error:
            cumulative.points = previous_points
""", """        except Exception as error:
            _nav3r_pts2.inflow_rollback(NAV3R_INFLOW, _nav3r_tx, cumulative, error)
            cumulative.points = previous_points
""")
patch("""            if fusion_active and cumulative is not None and len(cumulative.points) > 0:
                _buf = NAV3R_INFLOW["buf"]
""", """            if fusion_active and cumulative is not None and len(cumulative.points) > 0:
                _nav3r_pts2.inflow_tx_dump(NAV3R_INFLOW, capture_root / f"inflowtx_{current_episode_identity}_{int(current_decision_index):04d}.npz",
                                           committed_count=len(NAV3R_INFLOW["buf"]))
""", "before")

# (P-REQ) scan_index of the producing request on every merge (6th buffer element; U-TX / redo readers use elements 0-4)
replace_once("""None if NAV3R_INFLOW["pose"] is None else NAV3R_INFLOW["pose"].copy()))
""", """None if NAV3R_INFLOW["pose"] is None else NAV3R_INFLOW["pose"].copy(), int(NAV3R_INFLOW.get("req", -999))))
""")
patch('            geometry_update_requested = bool(request.get("update_geometry", True))\n', """            NAV3R_INFLOW["req"] = int(request["scan_index"]) if request_type == "scan_update" else -1
""", "before")
replace_once("""                    update_counts=np.asarray([len(b[1]) for b in _buf], dtype=np.int64),
""", """                    update_counts=np.asarray([len(b[1]) for b in _buf], dtype=np.int64),
                    update_scan_index=np.asarray([b[5] for b in _buf], dtype=np.int64),
""")

# (P-AUD) provenance in the per-decision bare audit row
replace_once("""            v132_anywhere=False, arbitration_enabled=False, frozen_versions_unchanged=True, no_gradient_graph=True)
""", """            v132_anywhere=False, arbitration_enabled=False, frozen_versions_unchanged=True, no_gradient_graph=True,
            pts2=dict(merge_max_depth_m=NAV3R_PTS2_MERGE_MAX_DEPTH_M, tx_sidecar=True, inflow_scan_index=True))
""")
for _needle in ("_nav3r_merge_valid.reshape(-1)", "update_scan_index=", "inflow_rollback(", "inflow_tx_dump(", "pts2_merge_band"):
    assert text.count(_needle) == 1, _needle


# ---------------------------------------------------------------------------------------------------------------------
# P-FAR block (v1_1, 2026-10-08, lead decision).  Applied AFTER the PTS2 v1 block above.
# ---------------------------------------------------------------------------------------------------------------------
assert SPEC["pts2"].get("far_filter") == "abs0.10_rel0.05" and os.environ.get("NAV3R_PTS2_FAR_FILTER") == SPEC["pts2"]["far_filter"], (SPEC["pts2"], os.environ.get("NAV3R_PTS2_FAR_FILTER"))
replace_once("import pts2_support as _nav3r_pts2\n", """import pts2_support as _nav3r_pts2
NAV3R_PTS2_FAR_FILTER = os.environ.get("NAV3R_PTS2_FAR_FILTER", "off")
assert NAV3R_PTS2_FAR_FILTER in ("off", "abs0.10_rel0.05"), NAV3R_PTS2_FAR_FILTER
""")
replace_once("""        _nav3r_band = _nav3r_pts2.band_stats(predicted_depth, depth, confidence, _nav3r_merge_valid, finite,
                                             depth_scale, depth_offset, NAV3R_PTS2_MERGE_MAX_DEPTH_M)
""", """        # PTS2 v1_1 (P-FAR): far-band sensor-consistency filter (near pixels and all gates untouched)
        _nav3r_far_cand = _nav3r_merge_valid & ~finite
        _nav3r_far_err = np.abs(predicted_depth * depth_scale + depth_offset - depth)
        _nav3r_far_ok = _nav3r_far_cand & (_nav3r_far_err <= np.maximum(0.10, 0.05 * depth))
        if NAV3R_PTS2_FAR_FILTER == "abs0.10_rel0.05":
            _nav3r_merge_valid = _nav3r_merge_valid & (finite | _nav3r_far_ok)
        _nav3r_far_filter = dict(rule=NAV3R_PTS2_FAR_FILTER, n_far_candidates=int(_nav3r_far_cand.sum()), n_far_consistent=int(_nav3r_far_ok.sum()),
                                 n_far_kept=int((_nav3r_merge_valid & ~finite).sum()))
        _nav3r_far_filter["n_far_dropped"] = _nav3r_far_filter["n_far_candidates"] - _nav3r_far_filter["n_far_kept"]
        _nav3r_band = _nav3r_pts2.band_stats(predicted_depth, depth, confidence, _nav3r_merge_valid, finite,
                                             depth_scale, depth_offset, NAV3R_PTS2_MERGE_MAX_DEPTH_M)
        _nav3r_band["far_filter"] = _nav3r_far_filter
""")
replace_once("""            pts2=dict(merge_max_depth_m=NAV3R_PTS2_MERGE_MAX_DEPTH_M, tx_sidecar=True, inflow_scan_index=True))
""", """            pts2=dict(merge_max_depth_m=NAV3R_PTS2_MERGE_MAX_DEPTH_M, tx_sidecar=True, inflow_scan_index=True, far_filter=NAV3R_PTS2_FAR_FILTER))
""")
for _needle in ('_nav3r_far_filter["n_far_dropped"]', "NAV3R_PTS2_FAR_FILTER = os.environ", "far_filter=NAV3R_PTS2_FAR_FILTER"):
    assert text.count(_needle) == 1, _needle

if os.environ.get("NAV3R_PTS2_WORKER_DRYRUN"):
    _out = Path(os.environ["NAV3R_PTS2_WORKER_DRYRUN"])
    _out.write_text(text)
    compile(text, str(source), "exec")
    print("patched worker compiled:", _out, hashlib.sha256(text.encode()).hexdigest())
    sys.exit(0)
exec(compile(text, str(source), "exec"), dict(__name__="__main__", __file__=str(source)))
