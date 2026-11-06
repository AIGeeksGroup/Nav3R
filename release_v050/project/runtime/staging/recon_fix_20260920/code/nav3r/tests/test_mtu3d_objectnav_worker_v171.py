from __future__ import annotations

import copy

import pytest

from scripts.mtu3d_objectnav_worker import validate_v171_training_report


def _valid_inputs():
    frozen = {
        "mtu3d_state_unchanged": True,
        "point_ranker_state_unchanged_or_absent": True,
        "shared_point_free_task_adapter_state_unchanged": True,
        "v80_frozen_v77_base_state_unchanged_or_absent": True,
        "v100_frozen_v99_scorer_state_unchanged_or_absent": True,
        "trainable_bridge_state_changed": True,
        "optimizer_steps_positive": True,
        "nonzero_bridge_gradient_steps_positive": True,
    }
    dynamic = {
        "all_three_early_layers_executed_with_local_points": True,
        "correct_decision_logits_exact_cached_baseline_or_not_applicable": True,
        "ptv3_zero_query_delta_exact_zero": True,
        "ptv3_zero_all_layer_deltas_exact_zero": True,
        "ptv3_zero_ground_logits_exact_cached_baseline": True,
        "ptv3_zero_decision_logits_exact_cached_baseline": True,
        "post_logit_residual_absent": True,
        "passed": True,
    }
    report = {
        "schema": "nav3r-mtu3d-ptv3-early-token-ground-training/v171",
        "status": "pass",
        "fusion_mode": "objectnav_v171",
        "seed": 42,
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
        "frozen_integrity": frozen,
        "overall_gates": {
            "cached_baseline_exact_on_selection": True,
            "frozen_integrity_passed": True,
            "causal_bridge_gate_passed": True,
            "controls_not_used_for_training_or_checkpoint_selection": True,
            "selection_and_external_controls_not_used_for_checkpoint_selection": True,
            "control_protocol_passed": True,
            "external_not_used_for_training_or_checkpoint_selection": True,
            "v171_dynamic_early_token_audit_passed_or_not_applicable": True,
        },
        "final_causal_evaluation": {
            "conditions_evaluated": [
                "baseline", "correct", "ptv3_backbone_zero"
            ],
            "conditions": {
                "baseline": {"online_action_accuracy": 0.30},
                "correct": {"online_action_accuracy": 0.31},
                "ptv3_backbone_zero": {},
            },
            "strict_bridge_gate": {"passed": True},
        },
        "v171_dynamic_early_token_audit": dynamic,
    }
    aggregate = {
        "schema": "nav3r-objectnav-v171-fast-three-seed-aggregate/v1",
        "passed": True,
        "predeclared_online_seed_selection": {
            "rule": "largest_official_heldout_train_online_action_gain",
            "selected_seed": 42,
            "formal_hm3d_validation_used": False,
        },
        "seed_results": {
            "42": {
                "baseline_online_action_accuracy": 0.30,
                "correct_online_action_accuracy": 0.31,
                "online_action_gain": 0.31 - 0.30,
                "correct_decision_exact_baseline": True,
            }
        },
        "checks": {
            "mean_online_action_gain_positive": True,
            "at_least_one_seed_positive": True,
            "at_least_two_of_three_seeds_nonnegative": True,
            "no_seed_below_baseline_by_more_than_half_pp": True,
            "correct_decision_exact_baseline_all_seeds": True,
            "ptv3_zero_exact_baseline_all_seeds": True,
            "frozen_base_and_optimization_valid_all_seeds": True,
            "dynamic_early_token_audit_all_seeds": True,
        },
    }
    return report, aggregate


def test_v171_runtime_accepts_only_selected_seed():
    report, aggregate = _valid_inputs()
    result = validate_v171_training_report(
        report, adapter_sha256="adapter-sha", aggregate=aggregate
    )
    assert result["paired_objectnav_baseline_correct_eligible"] is True
    assert result["decision_logits_exact_frozen_baseline"] is True


@pytest.mark.parametrize(
    "mutation",
    ["adapter", "aggregate", "seed", "decision", "metric", "formal"],
)
def test_v171_runtime_fails_closed(mutation: str):
    report, aggregate = _valid_inputs()
    adapter = "adapter-sha"
    if mutation == "adapter":
        adapter = "wrong"
    elif mutation == "aggregate":
        aggregate["passed"] = False
    elif mutation == "seed":
        aggregate["predeclared_online_seed_selection"]["selected_seed"] = 777
    elif mutation == "decision":
        report["v171_dynamic_early_token_audit"][
            "correct_decision_logits_exact_cached_baseline_or_not_applicable"
        ] = False
    elif mutation == "metric":
        aggregate["seed_results"]["42"]["online_action_gain"] += 0.001
    elif mutation == "formal":
        report["formal_hm3d_validation_touched"] = True
    with pytest.raises(RuntimeError):
        validate_v171_training_report(
            copy.deepcopy(report),
            adapter_sha256=adapter,
            aggregate=copy.deepcopy(aggregate),
        )
