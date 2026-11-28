"""E7 bare-route worker wrapper: package-pinned worker snapshot + read-only assertions + same-state capture.

Pattern: publication/bare_e1_full983_20260918_r1/worker_entry.py (the worker source is never
rewritten; its text is mutated in memory at unique anchors and executed).  The text executed is
the package SNAPSHOT pinned/scripts/mtu3d_objectnav_worker.py (byte copy of the staging worker taken
at package generation, SHA pinned in package_config.json / preregistration.json), so later staging
edits cannot change what a preregistered package runs.  The nav3r/integration modules the worker
imports from the staging code root are SHA-checked before anything runs (e7_support.verify_launch_critical).

What the policy does here is EXACTLY the E2 bare on-policy capture path of the unmodified worker:
``--policy mtu3d_baseline --capture-training-cache`` (no task adapter, no point adapter, no v183).
The frozen MTU3D decides; the point runtime (ZPlusM reconstruction + frozen PTv3 candidate-local
memory) runs only as a shadow and the worker's own capture code saves the v26 decision cache
(batch + local_memory + raw bare logits + reconstruction quality) BEFORE the executed decision is
published.  The injected code adds, per decision:

  * assertions: policy is mtu3d_baseline, task_adapter is None, adapter_kind is None, no calibration,
    no v183, no v152 audit, no point control, executed Ground/og3d/Decision bitwise equal to the raw
    bare stage-2 logits cloned right after the frozen forward (before any adapter could apply),
    frozen parameter versions unchanged, no gradient graph.  The audit row records the OUTCOME of
    each comparison (it is written before the assertions fire, so a violation leaves a row with False);
  * the same-state row (``details["understanding_pair"]``) pointing at the v26 cache (or a light
    no-point state payload when no quality-gated point cache exists yet); its
    ``executed_equals_raw_bare_logits`` is computed against the pre-forward clones, not the dict
    the worker returns;
  * the v2 policy-side observation/support export (record_views / export_support, GT-free);
  * one audit row per decision appended to NAV3R_E7_AUDIT_PATH.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # never write __pycache__ into the pre-existing v2 / staging directories
P = Path(__file__).resolve().parent
CFG = json.loads((P / "package_config.json").read_text(encoding="utf-8"))
C = Path(CFG["code_root"])
source = P / "pinned/scripts/mtu3d_objectnav_worker.py"
assert hashlib.sha256(source.read_bytes()).hexdigest() == CFG["code_sha256"]["scripts/mtu3d_objectnav_worker.py"], "pinned worker snapshot drifted"
assert os.environ.get("NAV3R_E7_BARE_ROUTE") == "1"
sys.path.insert(0, str(C))
sys.path.insert(0, str(P))
import e7_support  # noqa: E402

e7_support.import_v2()
e7_support.verify_launch_critical()
text = source.read_text(encoding="utf-8")


def once(text, anchor, replacement):
    assert text.count(anchor) == 1, anchor[:120]
    return text.replace(anchor, replacement)


# 1. module-level slot for the same-state row (as in the v2 overlay worker)
text = once(text, "    last_v183_active_class_audit: dict[str, Any] | None = None\n",
            "    last_v183_active_class_audit: dict[str, Any] | None = None\n    last_understanding_pair = None\n")
text = once(text, "        nonlocal last_v183_active_class_audit\n",
            "        nonlocal last_v183_active_class_audit, last_understanding_pair\n        last_understanding_pair = None\n        e7_local_memory = None\n")

# 2. keep a handle on the shadow local memory the worker's capture code just saved
text = once(text, '                local_memory = system.prepare_local_memory(\n                    capture_batch, point_cache, gate_mode="public"\n                )\n',
            '                local_memory = system.prepare_local_memory(\n                    capture_batch, point_cache, gate_mode="public"\n                )\n                e7_local_memory = local_memory\n')

# 3. raw bare logits captured right after the frozen stage-2 forward (before any adapter could apply)
anchor = '        if task_adapter is not None:\n            baseline = task_adapter.apply('
text = once(text, anchor, '''        e7_bare_ground = baseline["ground_logits"].detach().clone()
        e7_bare_decision = baseline["decision_logits"].detach().clone()
        assert task_adapter is None and args.task_adapter is None
''' + anchor)

# 4. one-time construction assertions
start = "    model.stage2_runner = stage2_runner\n"
text = once(text, start, '''    assert args.policy == "mtu3d_baseline" and args.task_adapter is None and task_adapter is None
    assert adapter_kind is None and not calibration and task_adapter_payload is None
    assert args.capture_training_cache and args.maximum_training_cache_decisions == 0
    assert system is not None and point_encoder is not None and cumulative is not None
    assert type(system).__name__ == "MTU3DPTV3CandidateMemorySystem"
    assert not args.enable_v183_active_class_safe and not args.shared_counterfactual_audit_v152
    assert not args.allow_cpl_no_point_baseline_abstention and not args.allow_v182b_bare_adapter
    assert not args.v182b_pipeline_smoke_only
    assert not args.allow_v171_on_policy_training_capture and not args.allow_v177_bounded_source_training_capture
    assert args.candidate_local_control_mode == "none" and args.wrong_scene_bank is None
    assert v182_runtime_acceptance is None and v183_runtime_acceptance is None
    e7_frozen_parameters = list(model.pq3d_stage1.parameters()) + list(model.pq3d_stage2.parameters()) + list(system.parameters())
    if hasattr(point_encoder, "parameters"):
        e7_frozen_parameters += list(point_encoder.parameters())
    assert all(not p.requires_grad for p in model.pq3d_stage1.parameters()) and all(not p.requires_grad for p in model.pq3d_stage2.parameters())
    e7_frozen_versions = [p._version for p in e7_frozen_parameters]
    e7_frozen_checkpoint_sha256 = {"mtu3d_stage2": sha256_file(args.stage2_checkpoint), "sonata_ptv3": sha256_file(args.sonata_checkpoint)}
    e7_output_root = Path(os.environ["NAV3R_UNDERSTANDING_OUTPUT"])
''' + start)

# 5. per-decision comparisons + same-state row + audit (row written BEFORE the assertions fire),
#    right before the executed output is returned
end = '        output["_nav3r_agent_frame_output"] = False\n'
text = once(text, end, '''        e7_checks = dict(
            task_adapter_absent=bool(task_adapter is None and args.task_adapter is None),
            point_adapter_absent=bool(adapter_kind is None and task_adapter_payload is None and not calibration),
            fusion_active=bool(fusion_active),
            ground_exact_raw_bare=bool(torch.equal(output["ground_logits"], e7_bare_ground)),
            og3d_exact_raw_bare=bool(torch.equal(output["og3d_logits"], e7_bare_ground)),
            decision_exact_raw_bare=bool(torch.equal(output["decision_logits"], e7_bare_decision)),
            baseline_dict_unchanged=bool(torch.equal(baseline["ground_logits"], e7_bare_ground) and torch.equal(baseline["decision_logits"], e7_bare_decision)),
            frozen_versions_unchanged=bool(all(p._version == v and p.grad is None for p, v in zip(e7_frozen_parameters, e7_frozen_versions))),
            no_gradient_graph=bool(not output["ground_logits"].requires_grad and not baseline["ground_logits"].requires_grad and not output["decision_logits"].requires_grad),
            point_runtime_shadow=bool(system is not None and type(system).__name__ == "MTU3DPTV3CandidateMemorySystem" and not fusion_active),
            arbitration_enabled=bool(args.enable_v183_active_class_safe),
            capture_attempted=bool(isinstance(last_capture_result, dict)),
        )
        e7_nopoint_path = None
        if not e7_checks["capture_attempted"] or not last_capture_result.get("saved"):
            e7_nopoint_path = e7_support.save_nopoint_state(
                root=e7_output_root, identity=current_episode_identity, decision_index=int(current_decision_index),
                batch=official_world_batch, baseline=baseline,
                capture_reason=(last_capture_result or {}).get("reason", "capture_not_attempted") if e7_checks["capture_attempted"] else "capture_not_attempted",
                split=str((pending_capture_metadata or {}).get("split", "")),
                frozen_checkpoint_sha256=e7_frozen_checkpoint_sha256, capture_tensor_container=capture_tensor_container)
        last_understanding_pair = e7_support.build_pair(
            batch=official_world_batch, output=output, raw_ground=e7_bare_ground, raw_decision=e7_bare_decision,
            local_memory=e7_local_memory, identity=current_episode_identity, scene=current_scene_id,
            decision_index=int(current_decision_index), capture_result=last_capture_result if e7_checks["capture_attempted"] else None,
            nopoint_path=e7_nopoint_path)
        e7_support.write_audit(os.environ["NAV3R_E7_AUDIT_PATH"], dict(
            schema=e7_support.AUDIT_SCHEMA, identity_sha256=current_episode_identity, decision_index=int(current_decision_index),
            policy="mtu3d_baseline", rollout_policy=e7_support.BARE_POLICY, shadow_system=type(system).__name__,
            grad_mode_enabled=bool(torch.is_grad_enabled()), v132_anywhere=False, comparison_source="torch.equal against pre-forward clones",
            point_cache_available=bool(last_understanding_pair["point_cache_available"]), capture_reason=last_understanding_pair["capture_reason"],
            cache_kind=last_understanding_pair["cache_kind"], cache_path=last_understanding_pair["cache_path"],
            cache_sha256=last_understanding_pair["cache_sha256"], candidate_count=int(sum(last_understanding_pair["candidate_valid"])),
            **e7_checks))
        assert e7_checks["capture_attempted"], "E7 requires a capture attempt at every decision"
        assert e7_checks["task_adapter_absent"] and e7_checks["point_adapter_absent"] and not e7_checks["fusion_active"]
        assert e7_checks["ground_exact_raw_bare"] and e7_checks["og3d_exact_raw_bare"] and e7_checks["decision_exact_raw_bare"]
        assert e7_checks["baseline_dict_unchanged"] and e7_checks["frozen_versions_unchanged"] and e7_checks["no_gradient_graph"]
        assert e7_checks["point_runtime_shadow"] and not e7_checks["arbitration_enabled"]
        assert last_understanding_pair["executed_equals_raw_bare_logits"]
''' + end)

# 6. v2 policy-side export: every actual observation, then the per-decision support points
text = once(text, '            geometry_update_requested = bool(request.get("update_geometry", True))\n',
            '            from semantic_support_export import record_views\n            record_views(current_episode_identity, images, depths, poses, agent_positions)\n'
            '            geometry_update_requested = bool(request.get("update_geometry", True))\n')
text = once(text, "            target, is_object, details = result\n",
            "            target, is_object, details = result\n"
            "            from semantic_support_export import export_support\n"
            "            details['semantic_support_export'] = export_support(\n"
            "                model.representation_manager, last_understanding_pair,\n"
            "                npz_path, poses, str(request['goal_category']))\n")
text = once(text, '            details["training_cache_capture"] = last_capture_result\n',
            '            details["training_cache_capture"] = last_capture_result\n            details["understanding_pair"] = last_understanding_pair\n')

# e7_support is the only extra name the injected code needs; everything else (os, json, torch, Path,
# sha256_file, capture_tensor_container, ...) already exists in the worker module namespace.
exec(compile(text, str(source), "exec"), dict(__name__="__main__", __file__=str(source), e7_support=e7_support))
