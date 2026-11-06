"""REDO closed loop, arm E1 (bare MTU3D) worker wrapper = bare_depthspin_rerun_20261006_r1/e1_worker_entry_navfix.py
(sha 3beb2fd5..., instrumentation only: byte-pinned bare baseline, no task residual, one audit row per decision asserting
native ground / decision / og3d logits and frozen parameters) with REDO provenance: the arm spec must equal the one derived
from components.json at setup (scheduler re-derives it per shard), E1 has no head / rule D / M1/M2 / P1 (its stop flags are
asserted empty; the generic confirmation rule and BFIX a+b come from the runner entry via NAV3R_CONFIRM_RULE / NAV3R_BFIX),
and every audit row carries the components sha256.  NAV3R_REDO_DRYRUN=<file>: write the patched worker text, compile, exit."""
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
assert ARM == "E1" and SPEC == CFG["arms"][ARM] and SPEC["runs"] is True and SPEC["policy"] == "mtu3d_baseline" and not SPEC.get("head_checkpoint")
assert SPEC["stop_flags"] == [] and not SPEC.get("p1") and SPEC["worker_entry"] == Path(__file__).name
assert hashlib.sha256(Path(CFG["components"]["file"]).read_bytes()).hexdigest() == CFG["components"]["sha256"]
assert not os.environ.get("NAV3R_TEACHER_PATH"), "teacher labels are never written in the val closed loop"
COMPONENTS_SHA = CFG["components"]["sha256"]
sys.path.insert(0, str(C))
text = source.read_text()


def patch(anchor, addition, where):
    global text
    assert text.count(anchor) == 1, (text.count(anchor), anchor[:60])
    text = text.replace(anchor, addition + anchor if where == "before" else anchor + addition)


patch("    model.stage2_runner = stage2_runner\n", '''    assert args.policy == "mtu3d_baseline"
    assert task_adapter is None and system is None and point_encoder is None
    assert adapter_kind is None and not calibration
    assert not args.capture_training_cache and not args.enable_v183_active_class_safe
    assert not args.shared_counterfactual_audit_v152
    assert not args.allow_cpl_no_point_baseline_abstention
    bare_parameters = list(model.pq3d_stage1.parameters()) + list(model.pq3d_stage2.parameters())
    assert all(not p.requires_grad for p in bare_parameters)
    bare_versions = [p._version for p in bare_parameters]
''', "before")
patch('        if task_adapter is not None:\n            baseline = task_adapter.apply(', '''        bare_ground = baseline["ground_logits"].detach().clone()
        bare_decision = baseline["decision_logits"].detach().clone()
''', "before")
patch('        output["_nav3r_agent_frame_output"] = False\n', '''        assert task_adapter is None and system is None and point_encoder is None
        assert torch.equal(output["ground_logits"], bare_ground)
        assert torch.equal(output["og3d_logits"], bare_ground)
        assert torch.equal(output["decision_logits"], bare_decision)
        assert all(p._version == version and not p.requires_grad for p, version in zip(bare_parameters, bare_versions))
        bare_audit = dict(schema="nav3r-bare-mtu3d-navfix-actual-output/v1", arm=os.environ["NAV3R_BARE_ARM"], identity_sha256=current_episode_identity,
            decision_index=int(current_decision_index), ground_exact_native=True, decision_exact_native=True,
            og3d_exact_native=True, task_adapter_absent=True, point_system_absent=True, point_encoder_absent=True,
            arbitration_enabled=False, frozen_versions_unchanged=True, redo_components_sha256=%r)
        with open(os.environ["NAV3R_BARE_AUDIT_PATH"], "a") as bare_file:
            bare_file.write(json.dumps(bare_audit) + "\\n")
''' % COMPONENTS_SHA, "before")
if os.environ.get("NAV3R_REDO_DRYRUN"):
    Path(os.environ["NAV3R_REDO_DRYRUN"]).write_text(text)
    compile(text, str(source), "exec")
    print("patched E1 worker compiled:", hashlib.sha256(text.encode()).hexdigest())
    sys.exit(0)
sys.path.insert(0, str(P.parent))
import active_capture
text = active_capture.add_to_text(text, point=False)
if os.environ.get("NAV3R_ACTIVE_DRYRUN"):
    Path(os.environ["NAV3R_ACTIVE_DRYRUN"]).write_text(text)
    compile(text, str(source), "exec")
    sys.exit(0)
exec(compile(text, str(source), "exec"), dict(__name__="__main__", __file__=str(source), active_capture=active_capture))
