"""REDO closed loop, arm head_q_dec worker wrapper = bare_depthspin_rerun_20261006_r1/f3_worker_entry_bare.py (sha a3bf15d7...;
identity head on MTU3D's own final query features in the bare pipeline, rule D, frozen Decision otherwise, one audit row per
decision; docstring of the original below) with the REDO changes:
  * every component comes from the arm spec derived from components.json (no hard-coded path / value); the head checkpoint
    sha256 is asserted against the spec before loading;
  * F4: F3Head comes from the byte-identical f3_head_infer.py with the anchored runtime patch f4_head_patch (query features
    rounded .half().float() exactly as the training cache; fp32 diagnostic in every head audit);
  * audit rows carry f3_qfeat_rounding, the F4 diagnostic summary and the components sha256.
NAV3R_REDO_DRYRUN=<file>: write the patched worker text, compile, exit.
--- original docstring ---
Option-A worker wrapper: re-learned ground head on MTU3D's OWN final query features (no point cloud) in the bare
pipeline (policy mtu3d_baseline, no ZPlusM/PTv3).  Pattern: bare_e1 worker_entry + f3_worker_entry.
At every decision the frozen stage-2 forward runs once; the head (inputs qfeat+logit) re-scores REAL OBJECT
candidates; Decision logits stay the frozen baseline's; frozen baseline logits are published as gate_ground_logits.
Assertions per decision: no task adapter / point system / point encoder, baseline exact native, Decision exact native,
frozen versions unchanged, no gradient graph; one audit row per decision."""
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
assert ARM == "head_q_dec" and SPEC == CFG["arms"][ARM] and SPEC["runs"] is True and SPEC["policy"] == "mtu3d_baseline"
assert SPEC["worker_entry"] == Path(__file__).name and not SPEC.get("p1")
assert SPEC["head_inputs"] == "qfeat+logit" and int(SPEC["head_hidden"]) == 256 and SPEC["head_qfeat_rounding"] == "fp16"
assert "ptv3" not in SPEC["head_inputs"] and "geom" not in SPEC["head_inputs"], "bare pipeline has no point cloud"
assert hashlib.sha256(Path(CFG["components"]["file"]).read_bytes()).hexdigest() == CFG["components"]["sha256"]
assert hashlib.sha256(Path(SPEC["head_checkpoint"]).read_bytes()).hexdigest() == SPEC["component_sha256"]["head_checkpoint"], "identity head checkpoint sha256"
assert not os.environ.get("NAV3R_TEACHER_PATH"), "teacher labels are never written in the val closed loop"
COMPONENTS_SHA = CFG["components"]["sha256"]
F3_INFER = (str(P / "f3_head_infer.py"), CFG["code_sha256"]["f3_head_infer.py"])
sys.path.insert(0, str(C))
sys.path.insert(0, str(P))
text = source.read_text()


def patch(anchor, addition, where):
    global text
    assert text.count(anchor) == 1, (text.count(anchor), anchor[:60])
    text = text.replace(anchor, addition + anchor if where == "before" else anchor + addition)


patch("    model.stage2_runner = stage2_runner\n", '''    import f4_head_patch as _nav3r_f4p
    _nav3r_f3m = _nav3r_f4p.load_f3_head_module(%r, %r)
    assert _nav3r_f3m.NAV3R_F4_PATCHED
    F3Head = _nav3r_f3m.F3Head
    bare_spec = json.loads(os.environ["NAV3R_BARE_ARM_SPEC"])
    assert args.policy == "mtu3d_baseline"
    assert task_adapter is None and system is None and point_encoder is None
    assert adapter_kind is None and not calibration
    assert not args.capture_training_cache and not args.enable_v183_active_class_safe
    assert not args.shared_counterfactual_audit_v152
    bare_parameters = list(model.pq3d_stage1.parameters()) + list(model.pq3d_stage2.parameters())
    assert all(not p.requires_grad for p in bare_parameters)
    bare_versions = [p._version for p in bare_parameters]
    f3_head = F3Head(bare_spec["head_checkpoint"], bare_spec["head_inputs"], int(bare_spec["head_hidden"]), next(model.pq3d_stage2.parameters()).device,
                     decision_override_theta=bare_spec["decision_override_theta"])
    last_f3_audit = None
''' % F3_INFER, "before")

patch("        nonlocal last_v183_active_class_audit\n", '''        nonlocal last_f3_audit
        last_f3_audit = None
        bare_f3_ground = None
''', "after")

patch('        if task_adapter is not None:\n            baseline = task_adapter.apply(', '''        bare_native_ground = baseline["ground_logits"].detach().clone()
        bare_native_decision = baseline["decision_logits"].detach().clone()
        assert task_adapter is None and args.task_adapter is None
''', "before")

# bare path: output = apply_calibration(baseline) inside ``if not fusion_active:``; apply the head right after it.
patch('            output = apply_calibration(baseline)\n            output["nav3r_point_branch_active"] = False\n', '''            assert torch.equal(output["ground_logits"], bare_native_ground)
            output, f3_audit = f3_head.apply(output, baseline, official_world_batch, None, current_goal_category)
            last_f3_audit = f3_audit
            bare_f3_ground = output["ground_logits"].detach().clone()
''', "after")

patch('        output["_nav3r_agent_frame_output"] = False\n', '''        assert task_adapter is None and system is None and point_encoder is None
        assert torch.equal(baseline["ground_logits"], bare_native_ground)
        assert torch.equal(baseline["decision_logits"], bare_native_decision)
        assert all(p._version == v and not p.requires_grad for p, v in zip(bare_parameters, bare_versions))
        assert not torch.is_grad_enabled()
        assert last_f3_audit is not None and bare_f3_ground is not None
        assert last_f3_audit["f4"]["qfeat_rounding"] == "fp16"
        f3_overridden = bool(last_f3_audit.get("decision_overridden"))
        if f3_overridden:
            assert int(torch.argmax(output["decision_logits"])) == 1
        else:
            assert torch.equal(output["decision_logits"], bare_native_decision)
        assert torch.equal(output["ground_logits"], bare_f3_ground) and torch.equal(output["og3d_logits"], bare_f3_ground)
        bare_audit = dict(schema="nav3r-f3-head-fusion-nav-audit/v1", arm=os.environ["NAV3R_BARE_ARM"],
            identity_sha256=current_episode_identity, decision_index=int(current_decision_index),
            task_adapter_absent=True, baseline_ground_exact_native=True, baseline_decision_exact_native=True,
            fusion_active=False, f3_applied=True, write_disabled_verified=True, final_decision_exact_native=not f3_overridden,
            decision_overridden=f3_overridden, decision_override_theta=bare_spec["decision_override_theta"],
            final_ground_exact_f3=True, f3_argmax_changed=bool(last_f3_audit["argmax_changed"]), f3_delta_max_abs=float(last_f3_audit["delta_max_abs"]),
            f3_head_checkpoint=bare_spec["head_checkpoint"], f3_qfeat_rounding="fp16", f3_f4=last_f3_audit["f4"], point_control="none", point_system_absent=True,
            write_observation=None, v132_anywhere=False, arbitration_enabled=False, frozen_versions_unchanged=True, no_gradient_graph=True,
            redo_components_sha256=%r)
        with open(os.environ["NAV3R_BARE_AUDIT_PATH"], "a") as bare_file:
            bare_file.write(json.dumps(bare_audit) + "\\n")
''' % COMPONENTS_SHA, "before")

patch('            details["v183_active_class_safe_audit"] = last_v183_active_class_audit\n', '''            details["f3_head_audit"] = last_f3_audit
            details["gate_ground_logits"] = (last_f3_audit or {}).get("gate_ground_logits") or (last_f3_audit or {}).get("baseline_ground_logits")
''', "after")

if os.environ.get("NAV3R_REDO_DRYRUN"):
    Path(os.environ["NAV3R_REDO_DRYRUN"]).write_text(text)
    compile(text, str(source), "exec")
    print("patched head_q_dec worker compiled:", hashlib.sha256(text.encode()).hexdigest())
    sys.exit(0)
exec(compile(text, str(source), "exec"), dict(__name__="__main__", __file__=str(source)))
