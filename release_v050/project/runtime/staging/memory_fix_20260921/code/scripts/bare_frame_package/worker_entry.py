"""bare_frame E5/E6 worker wrapper: byte-pinned patched worker + read-only per-arm assertions + audit.

Pattern copied from publication/physbench_objectnav_correct_no_task66_20260915_r1/
worker_entry.py.  The staging worker source (bare_frame_20260918 copy, patched
with --allow-v182b-bare-adapter) is never rewritten on disk; its text is
mutated in memory at four unique anchors and executed.  The arm is selected by
NAV3R_BARE_ARM and its expectations by NAV3R_BARE_ARM_SPEC (JSON written by
run_panel.py from package_config.json).  Every decision asserts that no task
adapter exists, that the baseline is the exact native bare MTU3D output, that
the published logits equal the arm's expected branch, that frozen versions
are unchanged, and appends one audit row to NAV3R_BARE_AUDIT_PATH.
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
assert SPEC == CFG["arms"][ARM] and SPEC["runs"] is True
SMOKE = bool(CFG.get("pipeline_smoke_only"))  # baked into the injected text as a literal (fresh exec namespace)
EXPLORATORY = bool(CFG.get("exploratory"))  # E5X (NOT confirmatory): baked literal; must match the worker flag and both acceptances
assert bool(SPEC.get("exploratory", False)) is EXPLORATORY
sys.path.insert(0, str(C))
sys.path.insert(0, str(P))
text = source.read_text()

start = "    model.stage2_runner = stage2_runner\n"
assert text.count(start) == 1
text = text.replace(start, '''    from writeoff_control import WriteControl
    bare_spec = json.loads(os.environ["NAV3R_BARE_ARM_SPEC"])
    bare_pipeline_smoke = ''' + repr(SMOKE) + '''
    bare_exploratory = ''' + repr(EXPLORATORY) + '''
    assert args.policy == "nav3r_zplusm_mtu3d" and args.task_adapter is None and task_adapter is None
    assert args.allow_v182b_bare_adapter and adapter_kind == "candidate_local_v182"
    assert system is not None and point_encoder is not None and not calibration
    assert not args.capture_training_cache
    assert v182_runtime_acceptance is not None
    assert v182_runtime_acceptance["schema"] == "nav3r-v182b-bare-layer34-quality-runtime-acceptance/v1"
    assert v182_runtime_acceptance["shared_task_adapter_sha256"] is None
    assert adapter_payload.get("shared_task_adapter_sha256") is None
    assert adapter_payload.get("reference_frame") == "bare_mtu3d"
    # pipeline-smoke coupling: a smoke package runs only with the smoke flag and vice versa
    assert bool(args.v182b_pipeline_smoke_only) is bare_pipeline_smoke, "pipeline-smoke flag/package mismatch"
    assert bool(v182_runtime_acceptance["pipeline_smoke_only"]) is bare_pipeline_smoke
    # exploratory coupling: an E5X package runs only with --allow-v182b-exploratory-provenance and vice versa,
    # and the admitted provenance must be labelled exploratory_best_seed exactly when the package is.
    assert bool(args.allow_v182b_exploratory_provenance) is bare_exploratory, "exploratory flag/package mismatch"
    assert bool(v182_runtime_acceptance.get("exploratory_best_seed", False)) is bare_exploratory
    if bare_exploratory:
        assert v182_runtime_acceptance["confirmatory"] is False and v182_runtime_acceptance["selected_by"] == "exploratory_best_seed"
    assert bool(args.enable_v183_active_class_safe) is bool(bare_spec["v183"])
    assert (v183_runtime_acceptance is not None) is bool(bare_spec["v183"])
    if bare_spec["v183"]:
        assert v183_runtime_acceptance["schema"] == "nav3r-v183-active-class-safe-bare-runtime-acceptance/v1"
        assert v183_runtime_acceptance["bound_adapter_sha256"] == v182_runtime_acceptance["adapter_sha256"]
        assert bool(v183_runtime_acceptance["pipeline_smoke_only"]) is bare_pipeline_smoke
        assert bool(v183_runtime_acceptance.get("exploratory_best_seed", False)) is bare_exploratory
        if bare_exploratory:
            assert v183_runtime_acceptance["confirmatory"] is False
    assert args.candidate_local_control_mode == bare_spec["point_control"]
    assert bool(args.shared_counterfactual_audit_v152) is bool(bare_spec["shared_audit"])
    bare_parameters = list(model.pq3d_stage1.parameters()) + list(model.pq3d_stage2.parameters()) + list(system.parameters())
    if hasattr(point_encoder, "parameters"):
        bare_parameters += list(point_encoder.parameters())
    bare_versions = [p._version for p in bare_parameters]
    bare_write_control = WriteControl(system, disabled=bool(bare_spec["write_disabled"]))
''' + start)

anchor = '        if task_adapter is not None:\n            baseline = task_adapter.apply('
assert text.count(anchor) == 1
text = text.replace(anchor, '''        bare_native_ground = baseline["ground_logits"].detach().clone()
        bare_native_decision = baseline["decision_logits"].detach().clone()
        bare_point_ground = None
        bare_point_decision = None
        assert task_adapter is None and args.task_adapter is None
''' + anchor)

anchor = '            if args.enable_v183_active_class_safe:\n                output = apply_v183_active_class_safe_arbitration('
assert text.count(anchor) == 1
text = text.replace(anchor, '''            bare_point_ground = output["ground_logits"].detach().clone()
            bare_point_decision = output["decision_logits"].detach().clone()
''' + anchor)

end = '        output["_nav3r_agent_frame_output"] = False\n'
assert text.count(end) == 1
text = text.replace(end, '''        assert task_adapter is None and args.task_adapter is None
        assert torch.equal(baseline["ground_logits"], bare_native_ground)
        assert torch.equal(baseline["decision_logits"], bare_native_decision)
        assert all(p._version == v and p.grad is None for p, v in zip(bare_parameters, bare_versions))
        assert not torch.is_grad_enabled()
        bare_accepted = bool(output.get("nav3r_v183_accept_point_branch", False)) if bare_spec["v183"] else None
        if fusion_active:
            assert bare_point_ground is not None and bare_point_decision is not None
            bare_point_decision_changed = bool(bare_point_decision.argmax(dim=-1).ne(bare_native_decision.argmax(dim=-1)).any())
            bare_point_ground_changed = bool(bare_point_ground.argmax(dim=-1).ne(bare_native_ground.argmax(dim=-1)).any())
            bare_point_ground_max_delta = float((bare_point_ground - bare_native_ground).abs().max())
            if bare_spec["v183"]:
                bare_expected_ground = bare_point_ground if bare_accepted else bare_native_ground
                assert torch.equal(output["decision_logits"], bare_native_decision)
            else:
                bare_expected_ground = bare_point_ground
                assert torch.equal(output["decision_logits"], bare_point_decision)
            assert torch.equal(output["ground_logits"], bare_expected_ground)
            assert torch.equal(output["og3d_logits"], bare_expected_ground)
            if bare_spec["expect_exact_bare"]:
                assert torch.equal(bare_point_ground, bare_native_ground)
                assert torch.equal(bare_point_decision, bare_native_decision)
                assert torch.equal(output["ground_logits"], bare_native_ground)
        else:
            bare_point_decision_changed = None
            bare_point_ground_changed = None
            bare_point_ground_max_delta = 0.0
            assert torch.equal(output["ground_logits"], bare_native_ground)
            assert torch.equal(output["decision_logits"], bare_native_decision)
        if bare_spec["write_disabled"]:
            assert bare_write_control.max_applied == 0.0
        bare_audit = dict(schema="nav3r-bare-frame-nav-audit/v1", arm=os.environ["NAV3R_BARE_ARM"],
            identity_sha256=current_episode_identity, decision_index=int(current_decision_index),
            task_adapter_absent=True, baseline_ground_exact_native=True, baseline_decision_exact_native=True,
            fusion_active=bool(fusion_active), arbitration_enabled=bool(bare_spec["v183"]), accepted_point=bare_accepted,
            final_decision_exact_native=bool(torch.equal(output["decision_logits"], bare_native_decision)),
            final_ground_exact_native=bool(torch.equal(output["ground_logits"], bare_native_ground)),
            final_ground_exact_expected_branch=True,
            point_decision_argmax_changed=bare_point_decision_changed, point_ground_argmax_changed=bare_point_ground_changed,
            point_ground_max_abs_delta=bare_point_ground_max_delta, point_control=args.candidate_local_control_mode,
            write_observation=bare_write_control.snapshot(), v182b_acceptance_schema=v182_runtime_acceptance["schema"],
            v183_acceptance_schema=(v183_runtime_acceptance or {}).get("schema"), v132_anywhere=False,
            pipeline_smoke_only=bool(v182_runtime_acceptance["pipeline_smoke_only"]),
            exploratory_best_seed=bool(v182_runtime_acceptance.get("exploratory_best_seed", False)),
            confirmatory=not bool(v182_runtime_acceptance.get("exploratory_best_seed", False)),
            frozen_versions_unchanged=True, no_gradient_graph=True,
            same_state_control_audit=last_shared_counterfactual_audit, v183_audit=last_v183_active_class_audit)
        with open(os.environ["NAV3R_BARE_AUDIT_PATH"], "a") as bare_file:
            bare_file.write(json.dumps(bare_audit) + "\\n")
''' + end)

exec(compile(text, str(source), "exec"), dict(__name__="__main__", __file__=str(source)))
