"""E1 (bare MTU3D) worker wrapper for the navmesh-protocol re-run: instrumentation only, identical logic to
publication/bare_e1_full983_20260918_r1/worker_entry.py (byte-pinned bare baseline, no task residual, one audit row per
decision asserting native ground / decision / og3d logits and frozen parameters), but pointed at this package's code root
(staging/memory_fix_20260921/code, sha256 from package_config.json) so that all re-run arms share one code root."""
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
assert SPEC == CFG["arms"][ARM] and SPEC["runs"] is True and SPEC["policy"] == "mtu3d_baseline" and not SPEC.get("head_checkpoint")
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
            arbitration_enabled=False, frozen_versions_unchanged=True)
        with open(os.environ["NAV3R_BARE_AUDIT_PATH"], "a") as bare_file:
            bare_file.write(json.dumps(bare_audit) + "\\n")
''', "before")
exec(compile(text, str(source), "exec"), dict(__name__="__main__", __file__=str(source)))
