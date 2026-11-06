"""REDO closed loop, arm p3mh worker wrapper = bare_depthspin_rerun_20261006_r1/p1_worker_entry.py (sha 16621de2...; P3 stack:
identity head + rule D + M1/M2 + P1 point-cloud proposals + memory-horizon policy via mh_policy_patch; docstring of the
original below) with the REDO changes:
  * every component (S1 backbone, pointsem head, verifier, calibration / Platt, theta_q, P1 constants, identity head + theta_D,
    memory policy) comes from the arm spec derived from components.json; every component file's sha256 is asserted against
    the spec before it is loaded; the loaded PointProposer's Platt a/b, theta_q, tau, minpts, max_proposals are asserted equal
    to the spec;
  * the memory policy may be M5t09 (protect) or any other preregistered POLICY_SPECS entry such as M0 (LRU 131072);
  * F4: F3Head from the byte-identical f3_head_infer.py + anchored runtime patch f4_head_patch (fp16-rounded query features);
  * every p1_audit and audit row carries theta_q / tau / minpts / max_proposals / Platt and the components sha256.
NAV3R_REDO_DRYRUN=<file>: write the patched worker text, compile, exit.
--- original docstring ---
P3 + MEMORY-HORIZON POLICY closed-loop worker wrapper (PREREG_MEMHORIZON_ZH.md): the P3 entry below plus
mh_policy_patch.apply(text, arm["memory_policy"]) and, for protect policies, the protected-set update right after P1.
Original: P1 closed-loop worker wrapper: head_q_dec stack (identity q head + rule D + M1/M2) + POINT-CLOUD PROPOSALS.
Pattern: f3_worker_entry.py (Nav3R point pipeline with the v182b write DISABLED so the point branch equals the frozen
bare MTU3D output bit for bit).  Differences:
  * the identity head is applied on EVERY decision (also before the point cache exists), exactly as in the bare-policy
    head_q_dec arm, so the MTU3D-candidate path equals that arm;
  * after the head, P1 proposals are computed from the quality-gated point cache of the FIXED-geometry reconstruction
    (NAV3R_RECON_FIX=aspect); a winning proposal is inserted as one extra real-object candidate (p1_proposals.py);
  * every decision asserts: no task adapter, baseline exact native, write disabled, frozen versions unchanged, no
    gradient graph, MTU3D-candidate logits equal the head output; one audit row per decision with the proposal audit."""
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
assert ARM == "p3mh" and SPEC == CFG["arms"][ARM] and SPEC["runs"] is True and SPEC["policy"] == "nav3r_zplusm_mtu3d"
assert SPEC["worker_entry"] == Path(__file__).name and SPEC["head_qfeat_rounding"] == "fp16"
assert SPEC["head_inputs"] == "qfeat+logit" and int(SPEC["head_hidden"]) == 256
assert hashlib.sha256(Path(CFG["components"]["file"]).read_bytes()).hexdigest() == CFG["components"]["sha256"]


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


assert _sha(SPEC["head_checkpoint"]) == SPEC["component_sha256"]["head_checkpoint"], "identity head checkpoint sha256"
for _k in ("backbone_state", "pointsem_checkpoint", "verifier_checkpoint", "calibration_json"):
    assert _sha(SPEC["p1"][_k]) == SPEC["component_sha256"]["p1:" + _k], ("P1 component sha256", _k)
assert not os.environ.get("NAV3R_TEACHER_PATH"), "teacher labels are never written in the val closed loop"
COMPONENTS_SHA = CFG["components"]["sha256"]
F3_INFER = (str(P / "f3_head_infer.py"), CFG["code_sha256"]["f3_head_infer.py"])
sys.path.insert(0, str(C))
sys.path.insert(0, str(P))
text = source.read_text()
assert hashlib.sha256((P / "mh_policy_patch.py").read_bytes()).hexdigest() == CFG["mh_policy_patch_sha256"]
assert hashlib.sha256((P / "p1_proposals.py").read_bytes()).hexdigest() == CFG["code_sha256"]["p1_proposals.py"]
assert hashlib.sha256((P / "writeoff_control.py").read_bytes()).hexdigest() == CFG["code_sha256"]["writeoff_control.py"]
import mh_policy_patch
assert {k: v for k, v in SPEC["memory_policy"].items() if k != "name"} == mh_policy_patch.POLICY_SPECS[SPEC["memory_policy"]["name"]]
text = mh_policy_patch.apply(text, SPEC["memory_policy"])  # memory-horizon policy (PREREG_MEMHORIZON_ZH.md)


def patch(anchor, addition, where):
    global text
    assert text.count(anchor) == 1, (text.count(anchor), anchor[:60])
    text = text.replace(anchor, addition + anchor if where == "before" else anchor + addition)


patch("    model.stage2_runner = stage2_runner\n", '''    from writeoff_control import WriteControl
    import f4_head_patch as _nav3r_f4p
    _nav3r_f3m = _nav3r_f4p.load_f3_head_module(%r, %r)
    assert _nav3r_f3m.NAV3R_F4_PATCHED
    F3Head = _nav3r_f3m.F3Head
    from p1_proposals import PointProposer, insert_winner
    bare_spec = json.loads(os.environ["NAV3R_BARE_ARM_SPEC"])
    assert args.policy == "nav3r_zplusm_mtu3d" and args.task_adapter is None and task_adapter is None
    assert args.allow_v182b_bare_adapter and adapter_kind == "candidate_local_v182"
    assert system is not None and point_encoder is not None and not calibration
    assert not args.capture_training_cache and not args.shared_counterfactual_audit_v152
    assert not args.enable_v183_active_class_safe
    assert args.candidate_local_control_mode == "none"
    assert os.environ.get("NAV3R_RECON_FIX") == bare_spec["recon_fix"], (os.environ.get("NAV3R_RECON_FIX"), bare_spec["recon_fix"])
    bare_parameters = list(model.pq3d_stage1.parameters()) + list(model.pq3d_stage2.parameters()) + list(system.parameters())
    if hasattr(point_encoder, "parameters"):
        bare_parameters += list(point_encoder.parameters())
    p1_backbone_state = bare_spec["p1"]["backbone_state"]
    # S1: semantically fine-tuned point encoder (method component, from components.json); loaded before the frozen-version snapshot
    point_encoder.backbone.load_state_dict(torch.load(p1_backbone_state, map_location="cpu", weights_only=False)["state"])
    point_encoder.eval()
    bare_versions = [p._version for p in bare_parameters]
    bare_write_control = WriteControl(system, disabled=True)
    p1_device = next(model.pq3d_stage2.parameters()).device
    f3_head = F3Head(bare_spec["head_checkpoint"], bare_spec["head_inputs"], int(bare_spec["head_hidden"]), p1_device,
                     decision_override_theta=bare_spec["decision_override_theta"])
    proposer = PointProposer(bare_spec["p1"], p1_device)
    assert proposer.platt_a == float(bare_spec["platt"]["a"]) and proposer.platt_b == float(bare_spec["platt"]["b"]), "Platt a/b"
    assert proposer.theta_q == float(bare_spec["p1"]["theta_q"]) and proposer.tau == float(bare_spec["p1"]["tau"])
    assert proposer.minpts == int(bare_spec["p1"]["minpts"]) and proposer.max_proposals == int(bare_spec["p1"]["max_proposals"]) and proposer.persist == 1
    nav3r_p1_constants = dict(theta_q=proposer.theta_q, tau=proposer.tau, minpts=proposer.minpts, max_proposals=proposer.max_proposals,
                              platt_a=proposer.platt_a, platt_b=proposer.platt_b, memory_policy=bare_spec["memory_policy"]["name"])
    last_f3_audit = None
    last_p1_audit = None
''' % F3_INFER, "before")

patch("        nonlocal last_v183_active_class_audit\n", '''        nonlocal last_f3_audit, last_p1_audit
        last_f3_audit = None
        last_p1_audit = None
        bare_f3_ground = None
        local_memory = None
''', "after")

patch('        if task_adapter is not None:\n            baseline = task_adapter.apply(', '''        bare_native_ground = baseline["ground_logits"].detach().clone()
        bare_native_decision = baseline["decision_logits"].detach().clone()
        assert task_adapter is None and args.task_adapter is None
''', "before")

# path A (no point cache yet): identity head on the frozen output, as in the bare-policy head_q_dec arm
patch('            output = apply_calibration(baseline)\n            output["nav3r_point_branch_active"] = False\n', '''            assert torch.equal(output["ground_logits"], bare_native_ground)
            output, f3_audit = f3_head.apply(output, baseline, official_world_batch, None, current_goal_category)
            last_f3_audit = f3_audit
            bare_f3_ground = output["ground_logits"].detach().clone()
''', "after")

# path B (point cache present, write disabled): identity head on the point-branch output (== frozen baseline)
patch('            if args.enable_v183_active_class_safe:\n                output = apply_v183_active_class_safe_arbitration(', '''            if fusion_active:
                if local_memory is None:
                    local_memory = system.prepare_local_memory(fused_batch, point_cache, gate_mode="public")
                assert torch.equal(output["ground_logits"], bare_native_ground), "write-disabled point branch must equal the frozen baseline"
                output, f3_audit = f3_head.apply(output, baseline, fused_batch, local_memory, current_goal_category)
                last_f3_audit = f3_audit
                bare_f3_ground = output["ground_logits"].detach().clone()
''', "before")

patch('        output["_nav3r_agent_frame_output"] = False\n', '''        assert task_adapter is None and args.task_adapter is None
        assert torch.equal(baseline["ground_logits"], bare_native_ground)
        assert torch.equal(baseline["decision_logits"], bare_native_decision)
        assert all(p._version == v and p.grad is None for p, v in zip(bare_parameters, bare_versions))
        assert not torch.is_grad_enabled()
        assert bare_write_control.max_applied == 0.0
        assert last_f3_audit is not None and bare_f3_ground is not None
        assert last_f3_audit["f4"]["qfeat_rounding"] == "fp16"
        f3_overridden = bool(last_f3_audit.get("decision_overridden"))
        assert torch.equal(output["ground_logits"], bare_f3_ground) and torch.equal(output["og3d_logits"], bare_f3_ground)
        if f3_overridden:
            assert int(torch.argmax(output["decision_logits"])) == 1
        else:
            assert torch.equal(output["decision_logits"], bare_native_decision)
        # ---- P1 point-cloud proposals (fixed-geometry reconstruction, frozen features, train-fixed thresholds from components.json)
        p1_n_real = int(official_world_batch["real_obj_pad_masks"][0].sum().item())
        p1_winner = None
        if point_cache is not None:
            p1_winner, p1_audit = proposer.propose(point_cache, point_reference_pose_c2w, current_goal_category, official_world_batch,
                                                   bare_native_ground[0].detach().float().cpu().tolist(), f3_overridden,
                                                   episode_identity=current_episode_identity, decision_index=int(current_decision_index))
        else:
            p1_audit = dict(schema="nav3r-p1-point-proposal-audit/v1", reason="no_point_cache", n_proposals=0, winner=None)
        p1_audit["nav3r_p1_constants"] = nav3r_p1_constants
        if NAV3R_MH["spec"]["kind"] == "protect" and point_cache is not None and NAV3R_MH["prep_src"] is not None and str(current_goal_category).strip().lower() in ("bed", "chair", "plant", "sofa", "toilet", "tv_monitor"):
            from scipy.spatial import cKDTree as _KD
            _feats = point_cache["highres_backbone_features"]; _locs = point_cache["highres_point_locs"].detach().float().cpu().numpy()
            _gi = ["bed", "chair", "plant", "sofa", "toilet", "tv_monitor"].index(str(current_goal_category).strip().lower())
            with torch.no_grad():
                _prob = torch.cat([torch.softmax(proposer.head(_feats[_i:_i + 131072].to(proposer.device).float()), -1)[:, _gi] for _i in range(0, int(_feats.shape[0]), 131072)]).float().cpu().numpy()
            _dm, _perm = _KD(NAV3R_MH["prep_agent"]).query(_locs, k=1)
            mh_protect_update(cumulative.points, NAV3R_MH["prep_src"][_perm], _prob, cumulative.step)
        if p1_winner is not None:
            output = insert_winner(output, p1_winner, p1_n_real)
            gate = list(last_f3_audit["gate_ground_logits"])
            last_f3_audit["gate_ground_logits"] = gate[:p1_n_real] + [100.0] + gate[p1_n_real:]
            p1_audit["inserted_index"] = p1_n_real
            assert torch.equal(output["ground_logits"][:, :p1_n_real], bare_f3_ground[:, :p1_n_real]) and torch.equal(output["ground_logits"][:, p1_n_real + 1:], bare_f3_ground[:, p1_n_real:])
            assert int(torch.argmax(output["decision_logits"])) == 1 and float(output["ground_logits"][0, p1_n_real]) == 100.0
        last_p1_audit = p1_audit
        bare_audit = dict(schema="nav3r-p1-point-proposal-nav-audit/v1", arm=os.environ["NAV3R_BARE_ARM"],
            identity_sha256=current_episode_identity, decision_index=int(current_decision_index),
            task_adapter_absent=True, baseline_ground_exact_native=True, baseline_decision_exact_native=True,
            fusion_active=bool(fusion_active), f3_applied=True, write_disabled_verified=True,
            final_decision_exact_native=not (f3_overridden or p1_winner is not None),
            decision_overridden=f3_overridden, decision_override_theta=bare_spec["decision_override_theta"],
            final_ground_exact_f3=p1_winner is None, mtu3d_candidate_logits_exact_f3=True,
            f3_argmax_changed=bool(last_f3_audit["argmax_changed"]), f3_delta_max_abs=float(last_f3_audit["delta_max_abs"]),
            f3_head_checkpoint=bare_spec["head_checkpoint"], f3_qfeat_rounding="fp16", f3_f4=last_f3_audit["f4"], point_control=args.candidate_local_control_mode,
            p1_proposal_inserted=p1_winner is not None, p1_reason=p1_audit.get("reason"), p1_n_proposals=int(p1_audit.get("n_proposals", 0)),
            p1_best_q=p1_audit.get("best_q"), p1_recon_fix=os.environ.get("NAV3R_RECON_FIX"), p1_backbone_state=p1_backbone_state,
            p1_theta_q=nav3r_p1_constants["theta_q"], p1_constants=nav3r_p1_constants,
            write_observation=bare_write_control.snapshot(), v132_anywhere=False, arbitration_enabled=False,
            frozen_versions_unchanged=True, no_gradient_graph=True, uses_goal_coordinates=False, uses_semantic_labels=False,
            redo_components_sha256=%r)
        with open(os.environ["NAV3R_BARE_AUDIT_PATH"], "a") as bare_file:
            bare_file.write(json.dumps(bare_audit) + "\\n")
''' % COMPONENTS_SHA, "before")

patch('            details["v183_active_class_safe_audit"] = last_v183_active_class_audit\n', '''            details["f3_head_audit"] = last_f3_audit
            details["gate_ground_logits"] = (last_f3_audit or {}).get("gate_ground_logits") or (last_f3_audit or {}).get("baseline_ground_logits")
            details["p1_audit"] = last_p1_audit
''', "after")

if os.environ.get("NAV3R_REDO_DRYRUN"):
    Path(os.environ["NAV3R_REDO_DRYRUN"]).write_text(text)
    compile(text, str(source), "exec")
    print("patched p3mh worker compiled:", hashlib.sha256(text.encode()).hexdigest())
    sys.exit(0)
exec(compile(text, str(source), "exec"), dict(__name__="__main__", __file__=str(source)))
