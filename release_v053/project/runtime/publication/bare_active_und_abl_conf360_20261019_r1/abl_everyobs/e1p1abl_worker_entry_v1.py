"""PAPER ABLATIONS 2026-10-12 (build_abl_pkg_v1_1.py): copy of the E1+P1 worker wrapper + ablation controls (raw-map memory
policy, P1 feature controls, wrong-scene substitution, no-gate proposer).  Original docstring:
E1+P1 closed-loop worker wrapper (user decision 2026-10-08: PRIMARY navigation contrast "E1 + P1" vs "E1").
Derived from bare_redo_closedloop_20261007_r1/p1_worker_entry_redo_v1.py (P3 stack) with the identity head REMOVED:
  * no F3 head / F4 / fusion, no rule D: MTU3D's frozen ground / og3d / Decision logits are used unchanged (asserted ==
    native at every decision) and P1 always sees rule_d_fired = False;
  * P1 point proposals exactly as in p3mh: PointProposer (p1_proposals.py, byte-identical) on the quality-gated point cache of
    the fixed-geometry reconstruction; a winning proposal is inserted with insert_winner (one extra real-object candidate after
    MTU3D's real objects, fused/og3d logit 100, Decision := object); the published gate_ground_logits are the frozen
    baseline logits with 100.0 at the inserted index (same semantics as p3mh; the runner reads them only for the M1/M2
    gates, which E1 does not have: stop flags [] asserted);
  * memory-horizon policy via mh_policy_patch (byte-identical) incl. the M5 protected-set update after P1, as in p3mh;
  * every component (S1 backbone, pointsem head, verifier, calibration / Platt, theta_q, tau / minpts / top-16, persist,
    memory policy) comes from the arm spec derived from components_e1p1 json; component sha256 asserted before loading; the
    loaded PointProposer's Platt / theta_q / tau / minpts / max_proposals / persist / persist_radius are asserted == spec;
  * per decision: no task adapter, baseline exact native, write disabled, frozen versions unchanged, no gradient graph, no
    head; final logits == native unless a P1 winner was inserted; one audit row (schema nav3r-e1p1-point-proposal-nav-audit/v1).
NAV3R_REDO_DRYRUN=<file>: write the patched worker text, compile, exit."""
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
assert ARM in CFG["arms"] and ARM.startswith("abl_") and SPEC == CFG["arms"][ARM] and SPEC["runs"] is True and SPEC["policy"] == "nav3r_zplusm_mtu3d"
assert SPEC["worker_entry"] == Path(__file__).name and SPEC["stop_flags"] == []
assert not any(k in SPEC for k in ("head_checkpoint", "head_inputs", "decision_override_theta", "head_qfeat_rounding")), "e1p1 has no identity head / rule D"
assert hashlib.sha256(Path(CFG["components"]["file"]).read_bytes()).hexdigest() == CFG["components"]["sha256"]


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


for _k in ("backbone_state", "pointsem_checkpoint", "verifier_checkpoint", "calibration_json"):
    assert _sha(SPEC["p1"][_k]) == SPEC["component_sha256"]["p1:" + _k], ("P1 component sha256", _k)
assert not os.environ.get("NAV3R_TEACHER_PATH"), "teacher labels are never written in the val closed loop"
COMPONENTS_SHA = CFG["components"]["sha256"]
sys.path.insert(0, str(C))
sys.path.insert(0, str(P))
text = source.read_text()
assert hashlib.sha256((P / "mh_policy_patch.py").read_bytes()).hexdigest() == CFG["mh_policy_patch_sha256"]
assert hashlib.sha256((P / "p1_proposals_abl.py").read_bytes()).hexdigest() == CFG["code_sha256"]["p1_proposals_abl.py"]
assert hashlib.sha256((P / "writeoff_control.py").read_bytes()).hexdigest() == CFG["code_sha256"]["writeoff_control.py"]
import mh_policy_patch
assert {k: v for k, v in SPEC["memory_policy"].items() if k != "name"} == mh_policy_patch.POLICY_SPECS[SPEC["memory_policy"]["name"]]
text = mh_policy_patch.apply(text, SPEC["memory_policy"])  # memory-horizon policy (PREREG_MEMHORIZON_ZH.md), as in p3mh


def patch(anchor, addition, where):
    global text
    assert text.count(anchor) == 1, (text.count(anchor), anchor[:60])
    text = text.replace(anchor, addition + anchor if where == "before" else anchor + addition)


def replace_once(old, new):
    global text
    assert text.count(old) == 1, (text.count(old), old[:60])
    text = text.replace(old, new)


replace_once('        if len(selected) > self.maximum_points:\n            # Even deterministic sampling in lexicographic voxel order avoids\n            # retaining only the newest camera view when the map is full.\n            keep = np.linspace(\n                0, len(selected) - 1, self.maximum_points, dtype=np.int64\n            )\n            selected = selected[keep]\n            selected_voxel = selected_voxel[keep]\n', '        if len(selected) > self.maximum_points:\n            # PAPER ABLATION abl_raw: the raw Habitat RGB-D map uses the SAME memory policy as the reconstruction map\n            # (mh_policy_patch: protected voxels first, then most recently observed), not lexicographic subsampling.\n            _mh = NAV3R_MH["spec"]; _last = last_observed[selected_voxel]\n            if _mh["kind"] == "protect" and NAV3R_MH["protected"]:\n                _ug = unique_grid[selected_voxel].astype(np.int64) + _MH_OFF\n                _uk = (_ug[:, 0] << 42) | (_ug[:, 1] << 21) | _ug[:, 2]\n                _prot = np.isin(_uk, np.fromiter(NAV3R_MH["protected"].keys(), np.int64, len(NAV3R_MH["protected"])))\n            else:\n                _prot = np.zeros(len(selected), bool)\n            keep = np.sort(np.lexsort((-_last, ~_prot))[: self.maximum_points])\n            selected = selected[keep]\n            selected_voxel = selected_voxel[keep]\n')  # abl_raw memory policy
replace_once('        self.last_attempt_runtime: dict[str, Any] = {}\n\n    def reset_stream_session(self) -> None:\n        # Raw RGB-D has no hidden recurrent reconstruction state.\n', '        self.last_attempt_runtime: dict[str, Any] = {}\n        NAV3R_MH["protected"] = {}; NAV3R_MH["prep_src"] = None; NAV3R_MH["prep_agent"] = None  # PAPER ABLATION abl_raw: reset policy state\n\n    def reset_stream_session(self) -> None:\n        # Raw RGB-D has no hidden recurrent reconstruction state.\n')  # raw-map reset clears the policy state
replace_once("        prepared = prepare_sonata_from_sim3_aligned_navr1_package(\n            package,\n", "        if NAV3R_WS is not None:\n            package = NAV3R_WS.substitute(package, np.asarray(reference_pose, dtype=np.float32), str(current_scene_id), str(current_episode_identity), int(current_decision_index), str(current_goal_category))\n        prepared = prepare_sonata_from_sim3_aligned_navr1_package(\n            package,\n")  # wrong-scene substitution before the PTv3 input is prepared

patch("    model.stage2_runner = stage2_runner\n", '''    from writeoff_control import WriteControl
    from p1_proposals_abl import PointProposer, insert_winner
    bare_spec = json.loads(os.environ["NAV3R_BARE_ARM_SPEC"])
    assert args.policy == "nav3r_zplusm_mtu3d" and args.task_adapter is None and task_adapter is None
    assert args.allow_v182b_bare_adapter and adapter_kind == "candidate_local_v182"
    assert system is not None and point_encoder is not None and not calibration
    assert not args.capture_training_cache and not args.shared_counterfactual_audit_v152
    assert not args.enable_v183_active_class_safe
    assert args.candidate_local_control_mode == bare_spec["ablation"]["point_control"]
    assert os.environ.get("NAV3R_RECON_FIX") == bare_spec["recon_fix"], (os.environ.get("NAV3R_RECON_FIX"), bare_spec["recon_fix"])
    bare_parameters = list(model.pq3d_stage1.parameters()) + list(model.pq3d_stage2.parameters()) + list(system.parameters())
    if hasattr(point_encoder, "parameters"):
        bare_parameters += list(point_encoder.parameters())
    p1_backbone_state = bare_spec["p1"]["backbone_state"]
    # S1: semantically fine-tuned point encoder (method component, from components json); loaded before the frozen-version snapshot
    point_encoder.backbone.load_state_dict(torch.load(p1_backbone_state, map_location="cpu", weights_only=False)["state"])
    point_encoder.eval()
    bare_versions = [p._version for p in bare_parameters]
    bare_write_control = WriteControl(system, disabled=True)
    p1_device = next(model.pq3d_stage2.parameters()).device
    proposer = PointProposer(bare_spec["p1"], p1_device)
    assert proposer.platt_a == float(bare_spec["platt"]["a"]) and proposer.platt_b == float(bare_spec["platt"]["b"]), "Platt a/b"
    assert proposer.theta_q == float(bare_spec["p1"]["theta_q"]) and proposer.tau == float(bare_spec["p1"]["tau"])
    assert proposer.minpts == int(bare_spec["p1"]["minpts"]) and proposer.max_proposals == int(bare_spec["p1"]["max_proposals"])
    assert proposer.persist == int(bare_spec["p1"]["persist"]) and proposer.persist_radius == float(bare_spec["p1"]["persist_radius_m"])
    nav3r_p1_constants = dict(theta_q=proposer.theta_q, tau=proposer.tau, minpts=proposer.minpts, max_proposals=proposer.max_proposals,
                              persist=proposer.persist, persist_radius_m=proposer.persist_radius,
                              platt_a=proposer.platt_a, platt_b=proposer.platt_b, memory_policy=bare_spec["memory_policy"]["name"])
    last_p1_audit = None
    last_gate = None
    NAV3R_P1C = os.environ["NAV3R_P1_CONTROL"]
    assert NAV3R_P1C == bare_spec["ablation"]["p1_control"] and NAV3R_P1C in ("none", "ptv3_zero", "feature_shuffle", "nogate", "wrong_scene_1", "wrong_scene_2", "wrong_scene_3")
    assert (NAV3R_P1C == "nogate") == (not bool(bare_spec["p1"].get("compare_mtu3d", True)))
    assert proposer.compare_mtu3d == bool(bare_spec["p1"].get("compare_mtu3d", True))

    def nav3r_p1_control(cache, identity, decision):
        # PAPER ABLATION: point-feature controls applied to the P1 input (and to the M5 protection, which reads the same features)
        if cache is None or NAV3R_P1C not in ("ptv3_zero", "feature_shuffle"):
            return cache
        c2 = dict(cache); f = cache["highres_backbone_features"]
        if NAV3R_P1C == "ptv3_zero":
            c2["highres_backbone_features"] = torch.zeros_like(f)
        else:
            g = torch.Generator(device="cpu"); g.manual_seed(int(hashlib.sha256(("fshuf|%s|%d" % (identity, decision)).encode()).hexdigest()[:15], 16))
            c2["highres_backbone_features"] = f[torch.randperm(int(f.shape[0]), generator=g).to(f.device)]
        return c2

    class NAV3R_WrongScene:
        # PAPER ABLATION wrong_scene_k: the encoded point map is replaced by the k-th donor (HM3D-train scene, same goal category,
        # matched decision index) placed relative to the current reference camera; donor choice depends only on identities
        def __init__(self, catalog_path, catalog_sha, rank):
            raw = open(catalog_path, "rb").read()
            assert hashlib.sha256(raw).hexdigest() == catalog_sha, "wrong-scene catalog sha256"
            self.cat = json.loads(raw)["categories"]; self.rank = int(rank); assert self.rank in (1, 2, 3)
            self.cache = {}; self.last = None

        def donor(self, identity, category):
            pool = self.cat[category]
            return sorted(pool, key=lambda e: hashlib.sha256(("nav3r-ws-donor-v1|%s|%s" % (identity, e["identity"])).encode()).hexdigest())[self.rank - 1]

        def substitute(self, package, ref_c2w, scene, identity, decision, category):
            import io
            e = self.donor(identity, str(category).strip().lower())
            assert e["scene"] != str(scene).split("/")[-1].split(".")[0], "donor from the current scene"
            d = e["decisions"][min(int(decision), len(e["decisions"]) - 1)]
            if d["file"] not in self.cache:
                raw = open(d["file"], "rb").read(); assert hashlib.sha256(raw).hexdigest() == d["file_sha256"], "donor file sha256"
                z = np.load(io.BytesIO(raw)); self.cache = {d["file"]: {k: z[k] for k in z.files}}
            z = self.cache[d["file"]]; ref = np.asarray(ref_c2w, np.float64)
            world = (z["points_rel"].astype(np.float64) @ ref[:3, :3].T + ref[:3, 3]).astype(np.float32)
            self.last = dict(donor_identity=e["identity"], donor_scene=e["scene"], donor_decision=int(d["decision"]), n_points=int(len(world)), current_decision=int(decision))
            return {"point_cloud_world": world, "point_colors_uint8": z["colors"], "point_confidence": z["conf"], "point_observation_count": z["obs"], "point_age": z["age"]}

    NAV3R_WS = None
    if NAV3R_P1C.startswith("wrong_scene"):
        NAV3R_WS = NAV3R_WrongScene(os.environ["NAV3R_WS_CATALOG"], os.environ["NAV3R_WS_CATALOG_SHA256"], int(NAV3R_P1C[-1]))
''', "before")

patch("        nonlocal last_v183_active_class_audit\n", '''        nonlocal last_p1_audit, last_gate
        last_p1_audit = None
        last_gate = None
''', "after")

patch('        if task_adapter is not None:\n            baseline = task_adapter.apply(', '''        bare_native_ground = baseline["ground_logits"].detach().clone()
        bare_native_decision = baseline["decision_logits"].detach().clone()
        assert task_adapter is None and args.task_adapter is None
''', "before")

# path A (no point cache yet): the frozen output itself (no head)
patch('            output = apply_calibration(baseline)\n            output["nav3r_point_branch_active"] = False\n', '''            assert torch.equal(output["ground_logits"], bare_native_ground)
''', "after")

# path B (point cache present, write disabled): the point-branch output must equal the frozen baseline (no head applied)
patch('            if args.enable_v183_active_class_safe:\n                output = apply_v183_active_class_safe_arbitration(', '''            if fusion_active:
                assert torch.equal(output["ground_logits"], bare_native_ground), "write-disabled point branch must equal the frozen baseline"
''', "before")

patch('        output["_nav3r_agent_frame_output"] = False\n', '''        assert task_adapter is None and args.task_adapter is None
        assert torch.equal(baseline["ground_logits"], bare_native_ground)
        assert torch.equal(baseline["decision_logits"], bare_native_decision)
        assert all(p._version == v and p.grad is None for p, v in zip(bare_parameters, bare_versions))
        assert not torch.is_grad_enabled()
        assert bare_write_control.max_applied == 0.0
        # no identity head / rule D: MTU3D's frozen output is the final output unless P1 inserts a winner
        assert torch.equal(output["ground_logits"], bare_native_ground) and torch.equal(output["og3d_logits"], bare_native_ground)
        assert torch.equal(output["decision_logits"], bare_native_decision)
        # ---- P1 point-cloud proposals (fixed-geometry reconstruction, frozen features, train-fixed thresholds from the components json)
        p1_n_real = int(official_world_batch["real_obj_pad_masks"][0].sum().item())
        p1_winner = None
        p1_cache = nav3r_p1_control(point_cache, current_episode_identity, int(current_decision_index))
        if point_cache is not None:
            p1_winner, p1_audit = proposer.propose(p1_cache, point_reference_pose_c2w, current_goal_category, official_world_batch,
                                                   bare_native_ground[0].detach().float().cpu().tolist(), False,
                                                   episode_identity=current_episode_identity, decision_index=int(current_decision_index))
        else:
            p1_audit = dict(schema="nav3r-p1-point-proposal-audit/v1", reason="no_point_cache", n_proposals=0, winner=None, rule_d_fired=False)
        assert p1_audit.get("rule_d_fired") is False
        p1_audit["nav3r_p1_constants"] = nav3r_p1_constants
        if NAV3R_MH["spec"]["kind"] == "protect" and point_cache is not None and not NAV3R_P1C.startswith("wrong_scene") and NAV3R_MH["prep_src"] is not None and str(current_goal_category).strip().lower() in ("bed", "chair", "plant", "sofa", "toilet", "tv_monitor"):
            from scipy.spatial import cKDTree as _KD
            _feats = p1_cache["highres_backbone_features"]; _locs = point_cache["highres_point_locs"].detach().float().cpu().numpy()
            _gi = ["bed", "chair", "plant", "sofa", "toilet", "tv_monitor"].index(str(current_goal_category).strip().lower())
            with torch.no_grad():
                _prob = torch.cat([torch.softmax(proposer.head(_feats[_i:_i + 131072].to(proposer.device).float()), -1)[:, _gi] for _i in range(0, int(_feats.shape[0]), 131072)]).float().cpu().numpy()
            _dm, _perm = _KD(NAV3R_MH["prep_agent"]).query(_locs, k=1)
            mh_protect_update(cumulative.points, NAV3R_MH["prep_src"][_perm], _prob, cumulative.step)
        gate = [float(v) for v in bare_native_ground[0].detach().float().cpu().tolist()]
        if p1_winner is not None:
            output = insert_winner(output, p1_winner, p1_n_real)
            gate = gate[:p1_n_real] + [100.0] + gate[p1_n_real:]
            p1_audit["inserted_index"] = p1_n_real
            assert torch.equal(output["ground_logits"][:, :p1_n_real], bare_native_ground[:, :p1_n_real]) and torch.equal(output["ground_logits"][:, p1_n_real + 1:], bare_native_ground[:, p1_n_real:])
            assert int(torch.argmax(output["decision_logits"])) == 1 and float(output["ground_logits"][0, p1_n_real]) == 100.0
        last_p1_audit = p1_audit
        last_gate = gate
        bare_audit = dict(schema="nav3r-e1p1-point-proposal-nav-audit/v1", arm=os.environ["NAV3R_BARE_ARM"],
            identity_sha256=current_episode_identity, decision_index=int(current_decision_index),
            task_adapter_absent=True, baseline_ground_exact_native=True, baseline_decision_exact_native=True,
            fusion_active=bool(fusion_active), head_absent=True, rule_d_fired=False, write_disabled_verified=True,
            final_decision_exact_native=p1_winner is None, final_ground_exact_native=p1_winner is None,
            point_control=args.candidate_local_control_mode, p1_control=NAV3R_P1C, ws_donor=(NAV3R_WS.last if NAV3R_WS is not None else None),
            p1_proposal_inserted=p1_winner is not None, p1_reason=p1_audit.get("reason"), p1_n_proposals=int(p1_audit.get("n_proposals", 0)),
            p1_best_q=p1_audit.get("best_q"), p1_recon_fix=os.environ.get("NAV3R_RECON_FIX"), p1_backbone_state=p1_backbone_state,
            p1_theta_q=nav3r_p1_constants["theta_q"], p1_constants=nav3r_p1_constants,
            write_observation=bare_write_control.snapshot(), v132_anywhere=False, arbitration_enabled=False,
            frozen_versions_unchanged=True, no_gradient_graph=True, uses_goal_coordinates=False, uses_semantic_labels=False,
            redo_components_sha256=%r)
        with open(os.environ["NAV3R_BARE_AUDIT_PATH"], "a") as bare_file:
            bare_file.write(json.dumps(bare_audit) + "\\n")
''' % COMPONENTS_SHA, "before")

patch('            details["v183_active_class_safe_audit"] = last_v183_active_class_audit\n', '''            details["gate_ground_logits"] = last_gate
            details["p1_audit"] = last_p1_audit
''', "after")

if os.environ.get("NAV3R_REDO_DRYRUN"):
    Path(os.environ["NAV3R_REDO_DRYRUN"]).write_text(text)
    compile(text, str(source), "exec")
    print("patched e1p1 worker compiled:", hashlib.sha256(text.encode()).hexdigest())
    sys.exit(0)
sys.path.insert(0, str(P.parent))
import active_capture_abl as active_capture
text = active_capture.add_to_text(text, point=True)
if os.environ.get("NAV3R_ACTIVE_DRYRUN"):
    Path(os.environ["NAV3R_ACTIVE_DRYRUN"]).write_text(text)
    compile(text, str(source), "exec")
    sys.exit(0)
exec(compile(text, str(source), "exec"), dict(__name__="__main__", __file__=str(source), active_capture=active_capture))
