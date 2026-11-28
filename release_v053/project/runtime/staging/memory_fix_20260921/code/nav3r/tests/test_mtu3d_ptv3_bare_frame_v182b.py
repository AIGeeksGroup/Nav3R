from __future__ import annotations

from copy import deepcopy

import pytest

from nav3r.integration.mtu3d_ptv3_active_class_safe_v183 import (
    validate_v183_mechanism_report,
)
from nav3r.integration.mtu3d_ptv3_bare_frame_v182b import (
    V182B_AGGREGATE_SCHEMA,
    V182B_MECHANISM_GATES,
    V182B_MECHANISM_ROLE,
    V182B_MECHANISM_SCHEMA,
    V182B_MECHANISM_SMOKE_WAIVED_GATES,
    V183_DEPLOYED_RULE,
    check_v182b_aggregate,
    v132_markers_present,
    validate_v182b_bare_mechanism_report,
    validate_v182b_bare_training_report,
)
from scripts.mtu3d_objectnav_worker import validate_v182_training_report

CONFIRMATION = [f"c{i}" for i in range(1, 13)]  # 12 confirmation scenes
MECHANISM_SCENES = CONFIRMATION[:11]
LABEL_SHA = "labels-sha"


def _bare_report():
    return {
        "schema": "nav3r-mtu3d-ptv3-layer34-quality-gate-training/v182b",
        "fusion_mode": "objectnav_v182b_gate",
        "status": "phase1_ready",
        "seed": 777,
        "adapter_checkpoint_sha256": "adapter",
        "reference_frame": "bare_mtu3d",
        "teacher_label_sha256": LABEL_SHA,
        "shared_task_adapter_checkpoint_sha256": None,
        "shared_point_free_task_adapter_used": False,
        "official_hm3d_train_only": True,
        "official_train_split_only": True,
        "controls_evaluated_only_after_checkpoint_freeze": True,
        "external_causal_evaluation_deferred": True,
        "formal_hm3d_validation_touched": False,
        "formal_validation_touched": False,
        "controls_used_for_training": False,
        "controls_used_for_checkpoint_selection": False,
        "external_used_for_training_or_checkpoint_selection": False,
        "point_modified_query_read_by_shared_task_adapter": False,
        "training_scenes": ["a", "b"],
        "selection_scenes": ["s1", "s2"],
        "confirmation_scenes": list(CONFIRMATION),
        "v182_onpolicy_label_acceptance": {
            "passed": True,
            "rollout_policy": "frozen_mtu3d_baseline",
            "labels_used_only_after_policy_action": True,
            "collector_point_adapter_sha256": None,
            "collector_shared_task_adapter_sha256": None,
            "checks": {"teacher_computed_after_action_and_never_controls_rollout": True},
        },
        "frozen_integrity": {"mtu3d": True, "ptv3": True, "source": True, "optimized": True},
        "v182_dynamic_layer34_source_audit": {
            "passed": True,
            "single_insertion_after_layer3_before_layer4": True,
            "frozen_source_raw_query_delta_nonzero": True,
            "trained_public_gate_nonzero": True,
            "coordinate_changes_public_query_or_logits": True,
            "ptv3_zero_public_query_delta_exact_zero": True,
            "ptv3_zero_public_ground_exact_cached_baseline": True,
            "ptv3_zero_public_decision_exact_cached_baseline": True,
        },
        "v182_frozen_source_adapter_sha256": "source",
        "v182_frozen_source_load": {
            "schema": "nav3r-mtu3d-ptv3-layer34-source/v182",
            "complete": True,
        },
    }


def _bare_aggregate():
    return {
        "schema": V182B_AGGREGATE_SCHEMA,
        "passed": True,
        "reference_frame": "bare_mtu3d",
        "shared_task_adapter_sha256": None,
        "rollout_policy": "frozen_mtu3d_baseline",
        "teacher_label_sha256": LABEL_SHA,
        "confirmation_scenes": list(CONFIRMATION),
        "checks": {"confirmation_disjoint_from_training_and_selection_all_seeds": True},
        "predeclared_online_seed_selection": {
            "rule": (
                "largest_heldout_train_online_action_gain_then_lower_harm_"
                "then_larger_ground_gain"
            ),
            "formal_hm3d_validation_used": False,
            "selected_seed": 777,
            "selected_adapter_sha256": "adapter",
        },
    }


def _binding():
    return {
        "adapter_sha256": "adapter",
        "source_adapter_sha256": "source",
        "teacher_label_sha256": LABEL_SHA,
        "confirmation_scenes": list(CONFIRMATION),
    }


def _evidence(source="e4_offline_gate_evaluation"):
    return {
        "source": source,
        "report_sha256": "e4-report-sha",
        "records_sha256": "e4-records-sha",
        "reference_frame": "bare_mtu3d",
        "rollout_policy": "frozen_mtu3d_baseline",
        "shared_task_adapter_sha256": None,
        "collector_point_adapter_sha256": None,
        "collector_shared_task_adapter_sha256": None,
        "gate_adapter_sha256": "adapter",
        "source_adapter_sha256": "source",
        "teacher_label_sha256": LABEL_SHA,
        "formal_hm3d_validation_touched": False,
        "label_acceptance_passed": True,
        "pipeline_smoke_only": False,
        "v132_markers": [],
    }


def _bare_mechanism():
    return {
        "schema": V182B_MECHANISM_SCHEMA,
        "role": V182B_MECHANISM_ROLE,
        "reference_frame": "bare_mtu3d",
        "rollout_policy": "frozen_mtu3d_baseline",
        "formal_hm3d_val_touched": False,
        "deployed_rule": V183_DEPLOYED_RULE,
        "rule_fixed_before_bare_frame_evidence": True,
        "rule_selected_from_this_report": False,
        "selected_gate_adapter_sha256": "adapter",
        "selected_source_adapter_sha256": "source",
        "record_count": 1500,
        "scene_count": 11,
        "scenes": list(MECHANISM_SCENES),
        "evidence": _evidence(),
        "integrity": {
            "three_conditions_exactly_present": True,
            "active_candidate_predictions_reproduced": True,
            "ptv3_zero_exact_baseline_every_record": True,
            "v183_rule_replays_force_baseline_on_decision_prediction_change": True,
            "decision_prediction_change_from_raw_decision_logits_argmax": True,
            "deployed_rule_replay_matches_runtime_every_record": True,
        },
        "mechanism_acceptance": {"ptv3_zero_exact_baseline_every_record": True},
        "decision_prediction_change_rate_from_decision_4": 0.001,
        "predeclared_rule_replays": {
            V183_DEPLOYED_RULE: {
                "rescue": 9,
                "harm": 1,
                "net_rescue": 8,
                "gain_over_baseline": 0.005,
                "scene_cluster_bootstrap": {"ci95_low": 0.001, "scene_count": 11},
            }
        },
        "preregistered_gates": dict(V182B_MECHANISM_GATES),
    }


def test_bare_training_report_accepted_and_echoes_bare_frame():
    accepted = validate_v182b_bare_training_report(
        _bare_report(), adapter_sha256="adapter", aggregate=_bare_aggregate()
    )
    assert accepted["schema"] == "nav3r-v182b-bare-layer34-quality-runtime-acceptance/v1"
    assert accepted["reference_frame"] == "bare_mtu3d"
    assert accepted["shared_task_adapter_sha256"] is None
    assert accepted["rollout_policy"] == "frozen_mtu3d_baseline"
    assert accepted["seed"] == 777 and accepted["confirmation_scene_count"] == 12
    assert accepted["selection_scene_count"] == 2 and accepted["training_scene_count"] == 2
    assert accepted["confirmation_scenes"] == sorted(CONFIRMATION)
    assert accepted["teacher_label_sha256"] == LABEL_SHA
    assert accepted["source_adapter_sha256"] == "source"
    assert accepted["pipeline_smoke_only"] is False
    assert accepted["confirmation_disjoint_from_training_and_selection"] is True


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda r: r.pop("reference_frame"), "bare MTU3D reference frame"),
        (lambda r: r.update(shared_task_adapter_sha256="ff"), "null shared task adapter"),
        (lambda r: r.update(shared_point_free_task_adapter_used=True), "no shared task adapter use"),
        (lambda r: r.update(synthetic_fixture=True), "synthetic"),
        (lambda r: r.update(pipeline_smoke_only=True), "synthetic"),
        (lambda r: r["v182_onpolicy_label_acceptance"].update(rollout_policy="frozen_v175_bounded_source_policy"), "v132 provenance markers"),
        (lambda r: r.update(shared_task_report_sha256="ff3964eac22a0ccc0f845512f50c9f5eb2697968876ba7498f4313879ac3fe45"), "v132 provenance markers"),
        (lambda r: r["v182_onpolicy_label_acceptance"].update(collector_point_adapter_sha256="c299"), "on-policy label provenance"),
        (lambda r: r["v182_onpolicy_label_acceptance"].pop("collector_shared_task_adapter_sha256"), "on-policy label provenance"),
        (lambda r: r.update(confirmation_scenes=["a"]), "confirmation scenes"),
        (lambda r: r.update(confirmation_scenes=[]), "confirmation scenes"),
        (lambda r: r.update(confirmation_scenes=["s1", "x"]), "confirmation scenes"),  # overlaps selection
        (lambda r: r.pop("selection_scenes"), "confirmation scenes"),
        (lambda r: r.update(selection_scenes=[]), "confirmation scenes"),
        (lambda r: r.update(selection_scenes=["a"]), "confirmation scenes"),  # selection overlaps training
        (lambda r: r.pop("teacher_label_sha256"), "teacher_label_sha256"),
        (lambda r: r.update(teacher_label_sha256="other"), "teacher_label_sha256 differs"),
        (lambda r: r.update(confirmation_scenes=CONFIRMATION[:11]), "confirmation scenes differ"),
        (lambda r: r.update(formal_hm3d_validation_touched=True), "leakage flag"),
        (lambda r: r.update(seed=42), "preregistered selected seed"),
    ],
)
def test_bare_training_report_fails_closed(mutate, message):
    report = _bare_report()
    mutate(report)
    with pytest.raises(RuntimeError, match=message):
        validate_v182b_bare_training_report(
            report, adapter_sha256="adapter", aggregate=_bare_aggregate()
        )


def test_pipeline_smoke_mode_admits_fixture_but_marks_acceptance():
    report = _bare_report()
    report["synthetic_fixture"] = True
    aggregate = _bare_aggregate()
    aggregate["synthetic_fixture"] = True
    with pytest.raises(RuntimeError, match="synthetic"):
        validate_v182b_bare_training_report(report, adapter_sha256="adapter", aggregate=aggregate)
    accepted = validate_v182b_bare_training_report(
        report, adapter_sha256="adapter", aggregate=aggregate, pipeline_smoke_only=True
    )
    assert accepted["pipeline_smoke_only"] is True
    # Structural drift is still rejected in smoke mode.
    report["confirmation_scenes"] = ["s1"]
    with pytest.raises(RuntimeError, match="confirmation scenes"):
        validate_v182b_bare_training_report(
            report, adapter_sha256="adapter", aggregate=aggregate, pipeline_smoke_only=True
        )


def test_original_v182_report_is_rejected_by_bare_validator_and_vice_versa():
    original = _bare_report()
    original.update(
        reference_frame=None,
        shared_task_adapter_checkpoint_sha256="ff3964eac22a0ccc0f845512f50c9f5eb2697968876ba7498f4313879ac3fe45",
        shared_point_free_task_adapter_used=True,
        same_shared_task_delta_for_baseline_correct_and_controls=True,
        fusion_mode="objectnav_v182_gate",
    )
    original["v182_onpolicy_label_acceptance"]["rollout_policy"] = "frozen_v175_bounded_source_policy"
    with pytest.raises(RuntimeError):
        validate_v182b_bare_training_report(
            original, adapter_sha256="adapter", aggregate=_bare_aggregate()
        )
    # The untouched original admission keeps rejecting a bare report (no task adapter).
    bare_as_v182_mode = _bare_report()
    bare_as_v182_mode["fusion_mode"] = "objectnav_v182_gate"
    bare_as_v182_mode["schema"] = "nav3r-mtu3d-ptv3-layer34-quality-gate-training/v182"
    with pytest.raises(RuntimeError, match="shared_point_free_task_adapter_used"):
        validate_v182_training_report(
            bare_as_v182_mode, adapter_sha256="adapter", aggregate=_bare_aggregate()
        )


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda a: a.update(schema="nav3r-objectnav-v182-layer34-three-seed-aggregate/v1"), "schema"),
        (lambda a: a.update(passed=False), "did not pass"),
        (lambda a: a.update(shared_task_adapter_sha256="ff"), "shared_task_adapter_sha256=null"),
        (lambda a: a.pop("shared_task_adapter_sha256"), "shared_task_adapter_sha256=null"),
        (lambda a: a.update(rollout_policy="frozen_v175_bounded_source_policy"), "rollout policy"),
        (lambda a: a.update(synthetic_fixture=True), "synthetic"),
        (lambda a: a.pop("teacher_label_sha256"), "teacher_label_sha256"),
        (lambda a: a.update(confirmation_scenes=[]), "confirmation scenes"),
        (lambda a: a["checks"].update(confirmation_disjoint_from_training_and_selection_all_seeds=False), "disjointness"),
    ],
)
def test_bare_aggregate_fails_closed(mutate, message):
    aggregate = _bare_aggregate()
    mutate(aggregate)
    with pytest.raises(RuntimeError, match=message):
        check_v182b_aggregate(aggregate)


def test_bare_mechanism_report_accepted_and_gates_echoed():
    accepted = validate_v182b_bare_mechanism_report(_bare_mechanism(), binding=_binding())
    assert accepted["schema"] == "nav3r-v183-active-class-safe-bare-runtime-acceptance/v1"
    assert accepted["rule"] == V183_DEPLOYED_RULE
    assert accepted["rule_selected_in_bare_frame"] is False
    assert accepted["mechanism_replay_rescue"] == 9 and accepted["mechanism_replay_harm"] == 1
    assert accepted["preregistered_gates"] == V182B_MECHANISM_GATES
    assert accepted["bound_adapter_sha256"] == "adapter"
    assert accepted["bound_source_adapter_sha256"] == "source"
    assert accepted["bound_teacher_label_sha256"] == LABEL_SHA
    assert accepted["evidence_source"] == "e4_offline_gate_evaluation"
    assert accepted["evidence_report_sha256"] == "e4-report-sha"
    assert accepted["pipeline_smoke_only"] is False and accepted["gates_waived_for_pipeline_smoke"] == []
    assert all(accepted["preregistered_gate_results"].values())
    # The bare report is not admissible by the ORIGINAL v183 validator (pinned v132-frame numbers).
    with pytest.raises(RuntimeError):
        validate_v183_mechanism_report(_bare_mechanism())


def test_bare_mechanism_report_binding_is_taken_from_the_v182b_acceptance():
    acceptance = validate_v182b_bare_training_report(
        _bare_report(), adapter_sha256="adapter", aggregate=_bare_aggregate()
    )
    accepted = validate_v182b_bare_mechanism_report(_bare_mechanism(), binding=acceptance)
    assert accepted["mechanism_scenes_subset_of_confirmation"] is True


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda m: m.update(schema="nav3r-v182-heldout-active-class-risk-analysis/v1"), "schema"),
        (lambda m: m.update(rule_selected_from_this_report=True), "scope drifted"),
        (lambda m: m.update(record_count=10), "preregistered gates"),
        (lambda m: m["predeclared_rule_replays"][V183_DEPLOYED_RULE].update(net_rescue=0), "preregistered gates"),
        (lambda m: m["predeclared_rule_replays"][V183_DEPLOYED_RULE]["scene_cluster_bootstrap"].update(ci95_low=-0.001), "preregistered gates"),
        (lambda m: m.update(decision_prediction_change_rate_from_decision_4=0.05), "preregistered gates"),
        (lambda m: m["integrity"].update(ptv3_zero_exact_baseline_every_record=False), "integrity"),
        (lambda m: m["integrity"].pop("decision_prediction_change_from_raw_decision_logits_argmax"), "integrity"),
        (lambda m: m["integrity"].update(deployed_rule_replay_matches_runtime_every_record=False), "integrity"),
        (lambda m: m.update(preregistered_gates={}), "echo the preregistered gates"),
        (lambda m: m.update(synthetic_fixture=True), "synthetic"),
        # binding to the deployed adapter / source / scenes
        (lambda m: m.update(selected_gate_adapter_sha256="other-seed-adapter"), "different gate adapter"),
        (lambda m: m.update(selected_source_adapter_sha256="other-source"), "different Phase-A source"),
        (lambda m: m.update(scenes=["c1", "zz"]), "not a subset of the confirmation scenes"),
        (lambda m: m.update(scenes=["s1"]), "not a subset of the confirmation scenes"),  # selection scene
        (lambda m: m.update(scene_count=3), "scene_count does not match"),
        (lambda m: m.update(rows=[{}] * 3), "record_count does not match"),
        (lambda m: m.update(scenes=[]), "lacks its scene list"),
        # evidence provenance
        (lambda m: m.pop("evidence"), "evidence provenance"),
        (lambda m: m["evidence"].update(teacher_label_sha256="other-labels"), "evidence provenance"),
        (lambda m: m["evidence"].update(gate_adapter_sha256="other"), "evidence provenance"),
        (lambda m: m["evidence"].update(shared_task_adapter_sha256="ff"), "evidence provenance"),
        (lambda m: m["evidence"].pop("collector_shared_task_adapter_sha256"), "evidence provenance"),
        (lambda m: m["evidence"].update(rollout_policy="frozen_v175_bounded_source_policy"), "v132 provenance markers"),
        (lambda m: m["evidence"].update(reference_frame=None), "evidence provenance"),
        (lambda m: m["evidence"].update(label_acceptance_passed=False), "evidence provenance"),
        (lambda m: m["evidence"].update(source="hand_written"), "evidence provenance"),
        (lambda m: m["evidence"].update(pipeline_smoke_only=True), "pipeline smoke"),
        (lambda m: m["evidence"].update(v132_markers=["objectnav_v132_goal_prompt"]), "v132 provenance markers"),
    ],
)
def test_bare_mechanism_report_fails_closed(mutate, message):
    mechanism = _bare_mechanism()
    mutate(mechanism)
    with pytest.raises(RuntimeError, match=message):
        validate_v182b_bare_mechanism_report(mechanism, binding=_binding())


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda b: b.update(adapter_sha256="seed-42-adapter"), "different gate adapter"),
        (lambda b: b.update(source_adapter_sha256="x"), "different Phase-A source"),
        (lambda b: b.update(confirmation_scenes=["c1"]), "not a subset"),
        (lambda b: b.update(teacher_label_sha256="other"), "evidence provenance"),
        (lambda b: b.pop("adapter_sha256"), "binding lacks adapter_sha256"),
        (lambda b: b.update(confirmation_scenes=[]), "binding lacks confirmation scenes"),
    ],
)
def test_bare_mechanism_report_rejects_a_mismatched_deployment(mutate, message):
    binding = _binding()
    mutate(binding)
    with pytest.raises(RuntimeError, match=message):
        validate_v182b_bare_mechanism_report(_bare_mechanism(), binding=binding)


def test_probe_evidence_does_not_need_runtime_match_flag_but_e4_does():
    mechanism = _bare_mechanism()
    mechanism["evidence"] = _evidence("frozen_gate_probe")
    mechanism["integrity"].pop("deployed_rule_replay_matches_runtime_every_record")
    validate_v182b_bare_mechanism_report(mechanism, binding=_binding())
    mechanism["evidence"] = _evidence("e4_offline_gate_evaluation")
    with pytest.raises(RuntimeError, match="match the runtime rule"):
        validate_v182b_bare_mechanism_report(mechanism, binding=_binding())


def test_mechanism_pipeline_smoke_mode_waives_only_numeric_gates():
    mechanism = _bare_mechanism()
    mechanism["pipeline_smoke_only"] = True
    mechanism["record_count"] = 13
    mechanism["rows"] = [{}] * 13
    mechanism["predeclared_rule_replays"][V183_DEPLOYED_RULE].update(net_rescue=0, gain_over_baseline=0.0)
    mechanism["predeclared_rule_replays"][V183_DEPLOYED_RULE]["scene_cluster_bootstrap"]["ci95_low"] = 0.0
    with pytest.raises(RuntimeError, match="synthetic"):
        validate_v182b_bare_mechanism_report(mechanism, binding=_binding())
    accepted = validate_v182b_bare_mechanism_report(
        mechanism, binding=_binding(), pipeline_smoke_only=True
    )
    assert accepted["pipeline_smoke_only"] is True
    assert accepted["gates_waived_for_pipeline_smoke"] == list(V182B_MECHANISM_SMOKE_WAIVED_GATES)
    assert accepted["preregistered_gate_results"]["minimum_record_count"] is False
    # Binding, evidence provenance and integrity are never waived.
    mechanism["integrity"]["ptv3_zero_exact_baseline_every_record"] = False
    with pytest.raises(RuntimeError, match="integrity"):
        validate_v182b_bare_mechanism_report(mechanism, binding=_binding(), pipeline_smoke_only=True)
    mechanism["integrity"]["ptv3_zero_exact_baseline_every_record"] = True
    mechanism["evidence"]["teacher_label_sha256"] = "other"
    with pytest.raises(RuntimeError, match="evidence provenance"):
        validate_v182b_bare_mechanism_report(mechanism, binding=_binding(), pipeline_smoke_only=True)
    mechanism["evidence"]["teacher_label_sha256"] = LABEL_SHA
    mechanism["selected_gate_adapter_sha256"] = "other"
    with pytest.raises(RuntimeError, match="different gate adapter"):
        validate_v182b_bare_mechanism_report(mechanism, binding=_binding(), pipeline_smoke_only=True)


def test_v132_marker_scan():
    assert v132_markers_present({"x": {"y": "objectnav_v132_goal_prompt_positive_mass"}}) == [
        "objectnav_v132_goal_prompt"
    ]
    assert v132_markers_present(deepcopy(_bare_report())) == []
