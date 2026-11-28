"""REDO train capture worker (2026-10-07; reports/redo_20261007/PLAN_REDO_ZH.md section 1) = the inflow capture wrapper of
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
CFG = json.loads((P / "package_config.json").read_text())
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

exec(compile(text, str(source), "exec"), dict(__name__="__main__", __file__=str(source)))
