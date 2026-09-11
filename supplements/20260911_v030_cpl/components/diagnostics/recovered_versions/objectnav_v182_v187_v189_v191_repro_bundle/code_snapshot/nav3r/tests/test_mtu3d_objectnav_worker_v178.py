from __future__ import annotations

import copy

import pytest

from scripts.mtu3d_objectnav_worker import validate_v178_training_report


def _valid_inputs():
    report = {
        "schema": "nav3r-mtu3d-ptv3-early-quality-gate-training/v178",
        "status": "pass",
        "fusion_mode": "objectnav_v178",
        "seed": 123,
        "adapter_checkpoint_sha256": "adapter-sha",
        "official_hm3d_train_only": True,
        "official_train_split_only": True,
        "controls_evaluated": True,
        "controls_evaluated_only_after_checkpoint_freeze": True,
        "shared_point_free_task_adapter_used": True,
        "same_shared_task_delta_for_baseline_correct_and_controls": True,
        "formal_hm3d_validation_touched": False,
        "formal_validation_touched": False,
        "controls_used_for_training": False,
        "controls_used_for_checkpoint_selection": False,
        "external_used_for_training_or_checkpoint_selection": False,
        "point_modified_query_read_by_shared_task_adapter": False,
        "v178_onpolicy_label_acceptance": {
            "passed": True,
            "rollout_policy": "frozen_v175_bounded_source_policy",
        },
        "v178_cached_baseline_contract": {
            "schema": "nav3r-v178-cached-shared-baseline-contract/v1",
            "cache_logit_source": (
                "frozen_mtu3d_plus_shared_point_free_task_adapter"
            ),
            "raw_mtu3d_compared_directly_to_cache": False,
            "shared_task_reproduction_exact": True,
            "checked_forward_count": 17,
        },
        "frozen_integrity": {
            "mtu3d_state_unchanged": True,
            "point_ranker_state_unchanged_or_absent": True,
            "shared_point_free_task_adapter_state_unchanged": True,
            "trainable_bridge_state_changed": True,
            "optimizer_steps_positive": True,
            "nonzero_bridge_gradient_steps_positive": True,
        },
        "v178_dynamic_early_quality_audit": {
            "passed": True,
            "all_three_early_layers_executed_with_local_points": True,
            "correct_decision_logits_exact_cached_baseline_or_not_applicable": True,
            "ptv3_zero_query_delta_exact_zero": True,
            "ptv3_zero_all_layer_deltas_exact_zero": True,
            "ptv3_zero_ground_logits_exact_cached_baseline": True,
            "ptv3_zero_decision_logits_exact_cached_baseline": True,
            "post_logit_residual_absent": True,
            "online_reconstruction_quality_snapshot_consumed": True,
            "all_three_quality_gates_audited": True,
            "correct_raw_bypasses_only_quality_gate_all_layers": True,
            "correct_quality_probabilities_finite_and_bounded": True,
            "ptv3_zero_quality_gates_closed_all_layers": True,
        },
    }
    aggregate = {
        "schema": "nav3r-objectnav-v178-early-quality-three-seed-aggregate/v1",
        "passed": True,
        "predeclared_online_seed_selection": {
            "rule": (
                "largest_scene_disjoint_onpolicy_online_action_gain_then_lower_harm"
            ),
            "formal_hm3d_validation_used": False,
            "selected_seed": 123,
            "selected_adapter_sha256": "adapter-sha",
        },
    }
    return report, aggregate


def test_v178_runtime_accepts_only_selected_early_quality_seed():
    report, aggregate = _valid_inputs()
    result = validate_v178_training_report(
        report, adapter_sha256="adapter-sha", aggregate=aggregate
    )
    assert result["bounded_onpolicy_train_only"] is True
    assert result["candidate_relative_early_quality_gate"] is True
    assert result["post_logit_residual_absent"] is True


@pytest.mark.parametrize(
    "mutation",
    ["adapter", "aggregate", "seed", "rollout", "cache", "frozen", "dynamic"],
)
def test_v178_runtime_fails_closed(mutation: str):
    report, aggregate = _valid_inputs()
    adapter = "adapter-sha"
    if mutation == "adapter":
        adapter = "wrong"
    elif mutation == "aggregate":
        aggregate["passed"] = False
    elif mutation == "seed":
        aggregate["predeclared_online_seed_selection"]["selected_seed"] = 777
    elif mutation == "rollout":
        report["v178_onpolicy_label_acceptance"]["rollout_policy"] = "baseline"
    elif mutation == "cache":
        report["v178_cached_baseline_contract"]["checked_forward_count"] = 0
    elif mutation == "frozen":
        report["frozen_integrity"]["mtu3d_state_unchanged"] = False
    elif mutation == "dynamic":
        report["v178_dynamic_early_quality_audit"][
            "ptv3_zero_query_delta_exact_zero"
        ] = False
    with pytest.raises(RuntimeError):
        validate_v178_training_report(
            copy.deepcopy(report),
            adapter_sha256=adapter,
            aggregate=copy.deepcopy(aggregate),
        )
