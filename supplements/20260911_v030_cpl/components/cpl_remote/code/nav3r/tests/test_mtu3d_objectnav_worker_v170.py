from __future__ import annotations

import copy

import pytest

from scripts.mtu3d_objectnav_worker import validate_v170_training_report


def _valid_inputs():
    frozen = {
        "mtu3d_state_unchanged": True,
        "ptv3_state_unchanged": True,
        "shared_point_free_task_adapter_state_unchanged": True,
    }
    dynamic = {
        "schema": "nav3r-v170-dynamic-early-token-srt-audit/v1",
        "all_three_early_layers_executed_with_local_points": True,
        "ptv3_zero_query_delta_exact_zero": True,
        "ptv3_zero_all_layer_deltas_exact_zero": True,
        "ptv3_zero_ground_logits_exact_cached_baseline": True,
        "ptv3_zero_decision_logits_exact_cached_baseline": True,
        "post_logit_residual_absent": True,
        "passed": True,
    }
    baseline = {
        "online_action_accuracy": 0.30,
        "ground_accuracy": 0.33,
        "joint_accuracy": 0.20,
        "executable_ground_accuracy": 0.35,
    }
    correct = {
        "online_action_accuracy": 0.31,
        "ground_accuracy": 0.34,
        "joint_accuracy": 0.205,
        "executable_ground_accuracy": 0.36,
        "online_action_rescue_count": 9,
        "online_action_harm_count": 6,
    }
    zero = {
        "ground_logits_exact_baseline_every_record": True,
        "decision_logits_exact_baseline_every_record": True,
    }
    report = {
        "schema": "nav3r-mtu3d-ptv3-early-token-srt-training/v170",
        "status": "pass",
        "fusion_mode": "objectnav_v170",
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
            "v170_dynamic_early_token_audit_passed_or_not_applicable": True,
        },
        "final_causal_evaluation": {
            "conditions_evaluated": [
                "baseline",
                "correct",
                "ptv3_backbone_zero",
            ],
            "conditions": {
                "baseline": baseline,
                "correct": correct,
                "ptv3_backbone_zero": zero,
            },
            "strict_bridge_gate": {
                "fold_protocol_only_not_final_efficacy_gate": True,
                "exactly_baseline_correct_and_ptv3_zero_evaluated": True,
                "ptv3_zero_exact_cached_baseline_every_record": True,
                "paired_condition_identities_and_scenes_match": True,
                "wrong_and_shuffle_controls_deferred_until_online_gain": True,
                "passed": True,
            },
        },
        "v170_dynamic_early_token_audit": dynamic,
    }
    aggregate_seed = {
        "baseline_online_action_accuracy": 0.30,
        "correct_online_action_accuracy": 0.31,
        "online_action_gain": 0.01,
        "ground_gain": 0.01,
        "joint_gain": 0.005,
        "executable_ground_gain": 0.01,
        "online_action_rescue": 9,
        "online_action_harm": 6,
        "ptv3_zero_ground_exact": True,
        "ptv3_zero_decision_exact": True,
        "frozen_integrity": frozen,
        "dynamic_early_token_audit": dynamic,
    }
    # Use the exact binary-float arithmetic emitted by the aggregator.
    aggregate_seed["online_action_gain"] = 0.31 - 0.30
    aggregate_seed["ground_gain"] = 0.34 - 0.33
    aggregate_seed["joint_gain"] = 0.205 - 0.20
    aggregate_seed["executable_ground_gain"] = 0.36 - 0.35
    aggregate = {
        "schema": "nav3r-objectnav-v170-fast-three-seed-aggregate/v1",
        "passed": True,
        "seed_results": {"42": aggregate_seed},
        "checks": {
            "mean_online_action_gain_positive": True,
            "at_least_two_of_three_seeds_positive": True,
            "no_seed_below_baseline_by_more_than_half_pp": True,
            "ptv3_zero_exact_baseline_all_seeds": True,
            "frozen_integrity_all_seeds": True,
            "dynamic_early_token_audit_all_seeds": True,
        },
    }
    return report, aggregate


def test_v170_runtime_accepts_report_bound_to_passed_aggregate():
    report, aggregate = _valid_inputs()
    accepted = validate_v170_training_report(
        report,
        adapter_sha256="adapter-sha",
        aggregate=aggregate,
    )
    assert accepted["three_seed_fast_gate_passed"] is True
    assert accepted["paired_objectnav_pilot_eligible"] is True
    assert accepted["full_causal_specificity_claim_eligible"] is False


@pytest.mark.parametrize(
    "mutation",
    [
        "adapter_identity",
        "aggregate_failed",
        "zero_not_exact",
        "metric_binding",
        "formal_validation_touched",
    ],
)
def test_v170_runtime_fails_closed(mutation: str):
    report, aggregate = _valid_inputs()
    adapter_sha = "adapter-sha"
    if mutation == "adapter_identity":
        adapter_sha = "wrong-adapter"
    elif mutation == "aggregate_failed":
        aggregate["passed"] = False
    elif mutation == "zero_not_exact":
        report["v170_dynamic_early_token_audit"][
            "ptv3_zero_query_delta_exact_zero"
        ] = False
    elif mutation == "metric_binding":
        aggregate["seed_results"]["42"]["online_action_gain"] += 0.001
    elif mutation == "formal_validation_touched":
        report["formal_hm3d_validation_touched"] = True
    with pytest.raises(RuntimeError):
        validate_v170_training_report(
            copy.deepcopy(report),
            adapter_sha256=adapter_sha,
            aggregate=copy.deepcopy(aggregate),
        )
